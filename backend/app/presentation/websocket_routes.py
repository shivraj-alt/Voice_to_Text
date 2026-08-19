"""
Presentation layer: WebSocket protocol for live microphone transcription.

Protocol (all JSON control messages are text frames, audio is binary frames):

Client -> Server
  text  {"type": "init", "sample_rate": 48000}      -- required first message
  binary <Int16LE PCM mono audio bytes>               -- ~250ms chunks
  text  {"type": "ping"}
  text  {"type": "stop"}                              -- flush trailing audio, then close

Server -> Client
  text  {"type": "ready", "device": "cuda", ...}
  text  {"type": "partial", "text": "...", "stable_prefix": "...", "unstable_tail": "...", ...}
  text  {"type": "final", "text": "...", "start_ms": ..., "end_ms": ..., ...}
  text  {"type": "vad_status", "speaking": true|false}
  text  {"type": "chunk_ack", "chunk_index": N, "processing_ms": ..., "backlog": ...}
  text  {"type": "error", "message": "..."}
  text  {"type": "pong"}

Architecture note: reading incoming WebSocket frames and running them
through the ML pipeline are two SEPARATE asyncio tasks connected by a
queue, not one sequential loop. If the pipeline falls behind real-time
(processing a chunk takes longer than the audio it represents), a naive
single-loop design stalls reading entirely -- incoming chunks, AND the
client's "stop" message, all get stuck behind whatever is currently being
processed, since WebSocket delivers one ordered stream per connection.
That produces exactly the "nothing happens until I hit stop" symptom.
Splitting reader/processor means the network side never blocks on ML
work: chunks can still queue up under sustained overload, but that
backlog is now visible (via chunk_ack) and Stop is handled the moment it
arrives instead of being trapped behind a processing backlog.
"""
from __future__ import annotations

import asyncio
import json
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.application.session_manager import get_session_manager
from app.application.streaming_service import StreamingSession
from app.config import get_settings
from app.domain.models import PipelineError, WSEventType
from app.infrastructure.noise_suppression import get_denoiser
from app.infrastructure.vad import create_vad_engine
from app.infrastructure.whisper_engine import get_whisper_engine
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.websocket("/ws/transcribe")
async def transcribe_ws(websocket: WebSocket) -> None:
    await websocket.accept()
    settings = get_settings()
    session_id = uuid.uuid4().hex[:12]
    session_manager = get_session_manager()

    # --- Wait for the mandatory init message before doing anything else ---
    try:
        init_raw = await websocket.receive_text()
        init_msg = json.loads(init_raw)
        if init_msg.get("type") != "init":
            raise ValueError("First message must be of type 'init'.")
        source_sample_rate = int(init_msg.get("sample_rate", 16000))
    except Exception as exc:
        logger.warning("[%s] bad init handshake: %s", session_id, exc)
        await _send_json(websocket, {"type": WSEventType.ERROR.value, "message": str(exc)})
        await websocket.close(code=1002)
        return

    try:
        whisper = get_whisper_engine(settings)
        vad = create_vad_engine(settings)  # dedicated per-session instance -- see vad.py docstring
        denoiser = get_denoiser(settings)
    except Exception as exc:
        logger.error("[%s] models not ready: %s", session_id, exc)
        await _send_json(
            websocket,
            {"type": WSEventType.ERROR.value, "message": f"Server model initialization failed: {exc}"},
        )
        await websocket.close(code=1011)
        return

    session = StreamingSession(
        settings=settings,
        whisper=whisper,
        vad=vad,
        denoiser=denoiser,
        source_sample_rate=source_sample_rate,
        session_id=session_id,
    )
    session_manager.register(session_id)

    await _send_json(
        websocket,
        {
            "type": WSEventType.READY.value,
            "session_id": session_id,
            "device": whisper.device,
            "compute_type": whisper.compute_type,
            "denoising_enabled": denoiser.is_enabled,
            "sample_rate": settings.sample_rate,
        },
    )
    logger.info(
        "[%s] session started (source_sr=%d, device=%s)", session_id, source_sample_rate, whisper.device
    )

    stopped_cleanly = False
    chunk_queue: asyncio.Queue[tuple[str, bytes | None]] = asyncio.Queue()

    async def reader() -> None:
        """Reads frames off the WebSocket as fast as they arrive and hands
        them to the queue. NEVER awaits ML processing directly -- that's
        the whole point. Pings are answered immediately here since they
        don't need the pipeline at all.
        """
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if (data := message.get("bytes")) is not None:
                    await chunk_queue.put(("audio", data))
                elif (text := message.get("text")) is not None:
                    try:
                        control = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    msg_type = control.get("type")
                    if msg_type == "ping":
                        await _send_json(websocket, {"type": WSEventType.PONG.value})
                    elif msg_type == "stop":
                        await chunk_queue.put(("stop", None))
                        break
        except WebSocketDisconnect:
            logger.info("[%s] client disconnected (reader)", session_id)
        finally:
            await chunk_queue.put(("__end__", None))

    async def processor() -> None:
        """Drains the queue and runs each chunk through the pipeline. Runs
        independently of `reader` -- if this falls behind, chunks queue up
        (visible via chunk_ack's `backlog` field) but the reader above
        keeps accepting new frames and control messages regardless.
        """
        nonlocal stopped_cleanly
        while True:
            kind, data = await chunk_queue.get()

            if kind == "audio":
                assert data is not None
                try:
                    events = await session.process_chunk(data, queue_backlog=chunk_queue.qsize())
                except PipelineError as exc:
                    await _send_json(websocket, {"type": WSEventType.ERROR.value, "message": str(exc)})
                    continue
                except Exception as exc:
                    logger.exception("[%s] unexpected error processing chunk", session_id)
                    await _send_json(
                        websocket,
                        {"type": WSEventType.ERROR.value, "message": f"Internal processing error: {exc}"},
                    )
                    continue
                for event in events:
                    await _send_json(websocket, {"type": event.type.value, **event.payload})
                await _send_json(
                    websocket,
                    {
                        "type": WSEventType.CHUNK_ACK.value,
                        "chunk_index": session.chunks_processed,
                        "processing_ms": round(session.last_chunk_processing_ms, 1),
                        "backlog": chunk_queue.qsize(),
                    },
                )

            elif kind == "stop":
                trailing_events = await session.flush()
                for event in trailing_events:
                    await _send_json(websocket, {"type": event.type.value, **event.payload})
                await _send_json(websocket, {"type": WSEventType.INFO.value, "message": "stopped"})
                stopped_cleanly = True
                return

            elif kind == "__end__":
                return

    reader_task = asyncio.create_task(reader())
    processor_task = asyncio.create_task(processor())

    try:
        await asyncio.gather(reader_task, processor_task)
    except Exception as exc:
        logger.exception("[%s] fatal session error", session_id)
        try:
            await _send_json(websocket, {"type": WSEventType.ERROR.value, "message": str(exc)})
        except Exception:
            pass
    finally:
        reader_task.cancel()
        processor_task.cancel()
        if not stopped_cleanly:
            # The connection ended without an explicit "stop" -- a network
            # blip, a tab close, a browser reconnect, etc. Whatever speech
            # was buffered but not yet finalized would otherwise be lost
            # silently; flush it and best-effort deliver it before closing.
            try:
                trailing_events = await session.flush()
                for event in trailing_events:
                    await _send_json(websocket, {"type": event.type.value, **event.payload})
                if trailing_events:
                    logger.info(
                        "[%s] flushed %d trailing segment(s) on non-clean disconnect",
                        session_id,
                        len(trailing_events),
                    )
            except Exception:
                logger.exception("[%s] failed to flush trailing audio on disconnect", session_id)
        session_manager.unregister(session_id)
        try:
            await websocket.close()
        except Exception:
            pass
        logger.info("[%s] session closed", session_id)


async def _send_json(websocket: WebSocket, payload: dict) -> None:
    try:
        await websocket.send_text(json.dumps(payload))
    except Exception as exc:
        logger.debug("Failed to send websocket message (client likely gone): %s", exc)
