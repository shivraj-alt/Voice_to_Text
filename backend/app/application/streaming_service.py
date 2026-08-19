"""
Application layer: orchestrates the full per-chunk pipeline for one live
WebSocket session.

    raw PCM chunk
        -> resample to 16kHz
        -> DeepFilterNet2 denoise
        -> Silero VAD gate
        -> rolling overlap buffer
        -> Faster-Whisper (partial: greedy / final: beam search)
        -> TranscriptSegment events

One `StreamingSession` instance is created per WebSocket connection and
holds all per-connection state. Whisper and the denoiser are shared,
process-wide singletons (stateless per call, safe to share); VAD is a
dedicated per-session instance because its recurrent state is NOT safe
to share across concurrent audio streams (see infrastructure/vad.py).
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

import numpy as np

from app.config import Settings
from app.domain.models import TranscriptSegment, WSEventType
from app.infrastructure.noise_suppression import DeepFilterDenoiser
from app.infrastructure.vad import SileroVAD
from app.infrastructure.whisper_engine import WhisperEngine
from app.utils.audio_utils import OverlapBuffer, int16_pcm_bytes_to_float32, normalize_volume, resample_linear
from app.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class StreamEvent:
    type: WSEventType
    payload: dict = field(default_factory=dict)


class StreamingSession:
    def __init__(
        self,
        settings: Settings,
        whisper: WhisperEngine,
        vad: SileroVAD,
        denoiser: DeepFilterDenoiser,
        source_sample_rate: int = 16000,
        session_id: str = "",
    ):
        self._settings = settings
        self._whisper = whisper
        self._vad = vad
        self._denoiser = denoiser
        self._source_sr = source_sample_rate
        self._target_sr = settings.sample_rate
        self.session_id = session_id

        overlap_samples = int(settings.chunk_overlap_ms / 1000 * self._target_sr)
        max_samples = int(settings.max_buffer_seconds * self._target_sr)
        self._buffer = OverlapBuffer(overlap_samples=overlap_samples, max_samples=max_samples)

        # Rolling window of the most recent raw audio, kept regardless of
        # speech/silence state. VAD needs a few frames to become confident
        # speech has started, so the moment it flips is already slightly
        # late relative to the true word onset. This buffer lets us prepend
        # that missed lead-in instead of starting the utterance cold.
        preroll_samples = int(settings.vad_speech_pad_ms / 1000 * self._target_sr)
        self._preroll = OverlapBuffer(overlap_samples=preroll_samples, max_samples=preroll_samples)

        self._in_speech = False
        self._silence_ms = 0.0
        self._speech_ms = 0.0
        self._utterance_offset_ms = 0.0  # elapsed session time at start of current utterance
        self._elapsed_ms = 0.0
        self._last_partial_emit_ms = -1e9
        self._last_partial_text = ""
        # Word-level history of the last partial pass, used to compute a
        # "stable prefix" -- words that stayed identical between this
        # partial and the previous one. The UI renders that prefix as
        # confirmed/solid and only the tail as still-updating, so the text
        # stops visibly rewriting itself on every pass. Real technique
        # ("local agreement"), not cosmetic: it's how production streaming
        # ASR UIs avoid flicker even when the underlying decoder re-scores
        # its hypothesis on every step.
        self._last_partial_words: list[str] = []
        # Tail of the transcript committed so far, fed back into Whisper as
        # an initial prompt for the next utterance -- gives it continuity
        # across VAD-separated segments (names, ongoing sentences split by
        # a pause) without needing to keep old audio around.
        self._context_tail = ""

        # Diagnostics: how many chunks this session has processed and how
        # long the last one took. Surfaced to the client as "chunk_ack"
        # events so the browser DevTools console can show exactly how many
        # chunks were sent vs. actually processed, and whether a backlog is
        # building up (the real symptom of the pipeline falling behind
        # real-time).
        self.chunks_processed = 0
        self._last_chunk_ms: float = 0.0

    @property
    def last_chunk_processing_ms(self) -> float:
        return self._last_chunk_ms

    async def process_chunk(self, raw_pcm: bytes, queue_backlog: int = 0) -> list[StreamEvent]:
        """Feed one binary PCM chunk from the client through the full
        pipeline. Returns zero or more events to send back over the
        WebSocket, in order.

        `queue_backlog` is how many audio chunks are still waiting behind
        this one (see websocket_routes.py's reader/processor queue). It's
        used purely for load-shedding: buffering and VAD always run
        regardless, but the partial-transcript preview pass is skipped
        when the server is already behind, so a slow backend catches up
        instead of digging itself into an ever-growing backlog.
        """
        chunk_start = time.monotonic()
        events: list[StreamEvent] = []

        try:
            audio = int16_pcm_bytes_to_float32(raw_pcm)
            audio = resample_linear(audio, self._source_sr, self._target_sr)
            audio = normalize_volume(audio)  # quiet/loud speakers detected equally well
        except Exception as exc:
            logger.warning("[%s] failed to decode incoming chunk: %s", self.session_id, exc)
            self.chunks_processed += 1
            self._last_chunk_ms = (time.monotonic() - chunk_start) * 1000
            return [StreamEvent(WSEventType.ERROR, {"message": "Failed to decode audio chunk."})]

        if audio.size == 0:
            self.chunks_processed += 1
            self._last_chunk_ms = (time.monotonic() - chunk_start) * 1000
            return events

        chunk_ms = audio.shape[0] / self._target_sr * 1000
        self._elapsed_ms += chunk_ms

        if self._denoiser.is_enabled:
            audio = await asyncio.to_thread(self._denoiser.denoise, audio, self._target_sr)

        vad_result = await asyncio.to_thread(self._vad.analyze, audio, self._in_speech)

        # Snapshot BEFORE this chunk is added to the pre-roll window, so on
        # a silence->speech transition it reflects only audio that precedes
        # the current (already-speech) chunk.
        preroll_snapshot = self._preroll.buffer.copy()

        if vad_result.is_speech:
            if not self._in_speech:
                self._in_speech = True
                self._utterance_offset_ms = self._elapsed_ms - chunk_ms
                if preroll_snapshot.size > 0:
                    # Recover the lead-in VAD missed by starting a few
                    # frames late; keeps the first word from being clipped.
                    self._buffer.push(preroll_snapshot)
                    self._utterance_offset_ms -= preroll_snapshot.shape[0] / self._target_sr * 1000
                events.append(StreamEvent(WSEventType.VAD_STATUS, {"speaking": True}))
            self._silence_ms = 0.0
            self._speech_ms += chunk_ms
            self._buffer.push(audio)

            enough_time_passed = (
                self._elapsed_ms - self._last_partial_emit_ms
            ) >= self._settings.partial_update_interval_ms
            backlog_ok = queue_backlog <= self._settings.max_queue_backlog_for_partial
            buffer_too_long = len(self._buffer) / self._target_sr >= self._settings.max_buffer_seconds

            if enough_time_passed and backlog_ok and len(self._buffer) > 0:
                window_samples = int(self._settings.partial_window_seconds * self._target_sr)
                partial_audio = self._buffer.buffer[-window_samples:].copy()
                partial_text = await self._whisper.transcribe_partial(
                    partial_audio, initial_prompt=self._context_tail
                )
                self._last_partial_emit_ms = self._elapsed_ms
                if partial_text and partial_text != self._last_partial_text:
                    self._last_partial_text = partial_text
                    current_words = partial_text.split()
                    stable_count = 0
                    for prev_w, cur_w in zip(self._last_partial_words, current_words):
                        if prev_w != cur_w:
                            break
                        stable_count += 1
                    self._last_partial_words = current_words
                    events.append(
                        StreamEvent(
                            WSEventType.PARTIAL_TRANSCRIPT,
                            {
                                "text": partial_text,
                                "stable_prefix": " ".join(current_words[:stable_count]),
                                "unstable_tail": " ".join(current_words[stable_count:]),
                                "session_id": self.session_id,
                            },
                        )
                    )

            if buffer_too_long:
                events.extend(await self._finalize_utterance(force=True))

        else:
            if self._in_speech:
                self._silence_ms += chunk_ms
                # Keep buffering briefly through short pauses so we don't
                # chop a word that straddles a micro-silence.
                self._buffer.push(audio)
                if self._silence_ms >= self._settings.vad_min_silence_ms:
                    events.append(StreamEvent(WSEventType.VAD_STATUS, {"speaking": False}))
                    events.extend(await self._finalize_utterance(force=False))

        # Keep the rolling pre-roll window current for the *next* chunk's
        # onset check, regardless of which branch above ran.
        self._preroll.push(audio)

        self.chunks_processed += 1
        self._last_chunk_ms = (time.monotonic() - chunk_start) * 1000
        return events

    async def _finalize_utterance(self, force: bool) -> list[StreamEvent]:
        events: list[StreamEvent] = []
        buffer_audio = self._buffer.buffer.copy()
        min_speech_samples = int(self._settings.vad_min_speech_ms / 1000 * self._target_sr)

        if buffer_audio.size >= min_speech_samples:
            segments = await self._whisper.transcribe_final(
                buffer_audio, offset_ms=self._utterance_offset_ms, initial_prompt=self._context_tail
            )
            for seg in segments:
                events.append(
                    StreamEvent(
                        WSEventType.FINAL_TRANSCRIPT,
                        {
                            "text": seg.text,
                            "start_ms": seg.start_ms,
                            "end_ms": seg.end_ms,
                            "confidence": seg.confidence,
                            "segment_id": seg.segment_id,
                            "session_id": self.session_id,
                        },
                    )
                )
            if segments:
                committed = " ".join(s.text for s in segments)
                combined = f"{self._context_tail} {committed}".strip()
                self._context_tail = combined[-self._settings.context_carryover_chars :]

        self._buffer.reset(keep_overlap=force)  # on forced cutoff, keep overlap for continuity
        self._in_speech = force  # if force-finalized mid-speech, remain "in speech"
        self._silence_ms = 0.0
        self._speech_ms = 0.0
        self._last_partial_text = ""
        self._last_partial_words = []
        self._last_partial_emit_ms = -1e9
        if force:
            self._utterance_offset_ms = self._elapsed_ms
        else:
            # Natural finalize (real silence, not a forced 30s cutoff): give
            # VAD a clean slate for detecting the *next* utterance's onset,
            # rather than carrying recurrent state forward indefinitely
            # across every silence/speech cycle for the whole session.
            self._vad.reset_states()
        return events

    async def flush(self) -> list[StreamEvent]:
        """Called on graceful disconnect/stop to emit any trailing
        buffered speech as a final segment instead of discarding it.
        """
        if len(self._buffer) == 0:
            return []
        return await self._finalize_utterance(force=False)
