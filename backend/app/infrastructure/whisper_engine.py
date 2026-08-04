"""
Infrastructure: Faster-Whisper (CTranslate2) inference engine.

Loads Whisper Small exactly once at process startup, auto-detects CUDA,
falls back to CPU with int8 quantization if no GPU is present or if CUDA
initialization fails for any reason, and exposes thread-safe transcription
methods reused across every WebSocket session and upload request.
"""
from __future__ import annotations

import asyncio
import os
import threading

import numpy as np
from faster_whisper import WhisperModel

from app.config import Settings
from app.domain.models import ModelNotReadyError, TranscriptSegment
from app.utils.logger import get_logger

logger = get_logger(__name__)


def _cuda_is_available() -> bool:
    # CTranslate2 does its own CUDA runtime loading -- ask it directly
    # instead of torch, since a CPU-only torch build would report False
    # even when the GPU is perfectly usable for Whisper inference.
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception as exc:
        logger.warning("ctranslate2 CUDA check failed: %s", exc)
    try:
        import torch

        return torch.cuda.is_available()
    except Exception as exc:  # torch not importable, driver missing, etc.
        logger.warning("CUDA availability check failed, assuming no GPU: %s", exc)
        return False


class WhisperEngine:
    """Process-wide singleton around the loaded Whisper model(s).

    Faster-Whisper's `WhisperModel.transcribe` is not guaranteed
    thread-safe for concurrent calls against the same instance, so all
    inference is serialized through a lock and run in a worker thread to
    avoid blocking the asyncio event loop.

    By default there is exactly one model (Whisper Small, per spec), used
    for both partial and final passes. If `settings.whisper_partial_model_size`
    is set (e.g. "tiny" or "base"), a second, smaller/faster model is
    loaded specifically for partial passes -- finals always use the main
    model regardless, so committed transcript accuracy is unaffected.
    """

    _instance: "WhisperEngine | None" = None
    _init_lock = threading.Lock()

    def __init__(self, settings: Settings):
        self._settings = settings
        self._model: WhisperModel | None = None
        self._device_used: str = "unknown"
        self._compute_type_used: str = "unknown"
        self._infer_lock = threading.Lock()

        self._partial_model: WhisperModel | None = None
        self._partial_infer_lock = threading.Lock()

        self._load()

    # ------------------------------------------------------------------ #
    # Loading
    # ------------------------------------------------------------------ #
    def _load_model(self, model_size: str) -> tuple[WhisperModel, str, str]:
        want_gpu = self._settings.whisper_device in ("auto", "cuda")
        gpu_available = _cuda_is_available() if want_gpu else False

        attempts: list[tuple[str, str]] = []
        if gpu_available:
            attempts.append(("cuda", self._settings.whisper_compute_type_gpu))
        attempts.append(("cpu", self._settings.whisper_compute_type_cpu))

        # CTranslate2's default CPU thread count is conservative and
        # doesn't always use every available core. Explicitly sizing it to
        # the machine gives a real, free speedup on the CPU fallback path
        # without changing anything about accuracy.
        cpu_threads = max(1, (os.cpu_count() or 4) - 1)

        last_error: Exception | None = None
        for device, compute_type in attempts:
            try:
                logger.info(
                    "Loading Whisper %s (device=%s, compute_type=%s, cpu_threads=%s, cache=%s) ...",
                    model_size,
                    device,
                    compute_type,
                    cpu_threads if device == "cpu" else "n/a",
                    self._settings.model_cache_dir,
                )
                model = WhisperModel(
                    model_size,
                    device=device,
                    compute_type=compute_type,
                    download_root=self._settings.model_cache_dir,
                    cpu_threads=cpu_threads if device == "cpu" else 0,
                )
                logger.info("Whisper %s loaded successfully on %s (%s).", model_size, device, compute_type)
                return model, device, compute_type
            except Exception as exc:
                last_error = exc
                logger.warning("Failed to load Whisper %s on device=%s: %s", model_size, device, exc)

        raise RuntimeError(
            f"Could not load Whisper {model_size} on any device (tried "
            f"{[a[0] for a in attempts]}). Last error: {last_error}"
        ) from last_error

    def _load(self) -> None:
        # Main model -- always required, hard startup failure if this fails.
        self._model, self._device_used, self._compute_type_used = self._load_model(
            self._settings.whisper_model_size
        )

        # Optional secondary model for faster partials. This is an
        # enhancement, not a requirement, so a failure here is logged and
        # we fall back to reusing the main model for partials rather than
        # taking the whole server down over it.
        if self._settings.whisper_partial_model_size:
            try:
                self._partial_model, partial_device, partial_compute = self._load_model(
                    self._settings.whisper_partial_model_size
                )
                logger.info(
                    "Dedicated partial-pass model '%s' ready (device=%s, compute=%s) -- "
                    "partial transcripts will use this instead of the main model.",
                    self._settings.whisper_partial_model_size,
                    partial_device,
                    partial_compute,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to load dedicated partial model '%s', falling back to the "
                    "main model for partials: %s",
                    self._settings.whisper_partial_model_size,
                    exc,
                )
                self._partial_model = None

    @property
    def device(self) -> str:
        return self._device_used

    @property
    def compute_type(self) -> str:
        return self._compute_type_used

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def _transcribe_sync(
        self,
        audio: np.ndarray,
        *,
        beam_size: int,
        condition_on_previous_text: bool,
        vad_filter: bool,
        language: str | None,
        word_timestamps: bool,
        initial_prompt: str | None = None,
        use_partial_model: bool = False,
    ):
        model = self._partial_model if (use_partial_model and self._partial_model is not None) else self._model
        lock = self._partial_infer_lock if (use_partial_model and self._partial_model is not None) else self._infer_lock
        if model is None:
            raise ModelNotReadyError("Whisper model is not loaded yet.")
        with lock:
            segments, info = model.transcribe(
                audio,
                beam_size=beam_size,
                condition_on_previous_text=condition_on_previous_text,
                vad_filter=vad_filter,
                language=language,
                word_timestamps=word_timestamps,
                temperature=0.0,
                initial_prompt=initial_prompt or None,
                hotwords=self._settings.resolved_hotwords,
            )
            # faster-whisper returns a lazy generator tied to the model's
            # internal state; materialize it fully while holding the lock.
            return list(segments), info

    async def transcribe_partial(self, audio: np.ndarray, initial_prompt: str | None = None) -> str:
        """Fast, low-latency pass used for live in-progress partial
        transcripts. Greedy decoding, no cross-chunk conditioning (each
        call is independent so partials don't drift or repeat) -- but
        `initial_prompt` (the tail of what was already committed) is
        still passed so partials stay consistent with prior context.

        Uses the dedicated partial-pass model if one was configured
        (`whisper_partial_model_size`), otherwise reuses the main model.
        """
        if audio.size == 0:
            return ""
        segments, _info = await asyncio.to_thread(
            self._transcribe_sync,
            audio,
            beam_size=self._settings.whisper_beam_size_partial,
            condition_on_previous_text=False,
            vad_filter=False,  # VAD already applied upstream
            language=self._settings.whisper_language,
            word_timestamps=False,
            initial_prompt=initial_prompt,
            use_partial_model=True,
        )
        return "".join(seg.text for seg in segments).strip()

    async def transcribe_final(
        self, audio: np.ndarray, offset_ms: float = 0.0, initial_prompt: str | None = None
    ) -> list[TranscriptSegment]:
        """Higher-quality beam-search pass used to stabilize a finished
        utterance once VAD has confirmed a silence boundary. `initial_prompt`
        carries the tail of the previously committed transcript so Whisper
        has continuity across VAD-separated utterances (names, terminology,
        sentences split by a pause).
        """
        if audio.size == 0:
            return []
        segments, _info = await asyncio.to_thread(
            self._transcribe_sync,
            audio,
            beam_size=self._settings.whisper_beam_size,
            condition_on_previous_text=True,
            vad_filter=False,
            language=self._settings.whisper_language,
            word_timestamps=False,  # only segment-level start/end are ever used -- word-level is dead weight
            initial_prompt=initial_prompt,
        )
        result: list[TranscriptSegment] = []
        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            avg_logprob = getattr(seg, "avg_logprob", 0.0)
            confidence = float(np.clip(np.exp(avg_logprob), 0.0, 1.0))
            result.append(
                TranscriptSegment(
                    text=text,
                    start_ms=offset_ms + seg.start * 1000,
                    end_ms=offset_ms + seg.end * 1000,
                    is_final=True,
                    confidence=confidence,
                )
            )
        return result

    async def transcribe_file(self, audio: np.ndarray) -> tuple[list[TranscriptSegment], str]:
        segments, info = await asyncio.to_thread(
            self._transcribe_sync,
            audio,
            beam_size=self._settings.whisper_beam_size,
            condition_on_previous_text=True,
            vad_filter=True,
            language=self._settings.whisper_language,
            word_timestamps=False,  # only segment-level start/end are ever used
        )
        result = [
            TranscriptSegment(
                text=seg.text.strip(),
                start_ms=seg.start * 1000,
                end_ms=seg.end * 1000,
                is_final=True,
                confidence=float(np.clip(np.exp(getattr(seg, "avg_logprob", 0.0)), 0.0, 1.0)),
            )
            for seg in segments
            if seg.text.strip()
        ]
        return result, info.language


_engine_instance: WhisperEngine | None = None
_engine_lock = threading.Lock()


def get_whisper_engine(settings: Settings) -> WhisperEngine:
    """Process-wide singleton accessor. Loads the model on first call and
    reuses it for every subsequent session, as required by the spec.
    """
    global _engine_instance
    if _engine_instance is None:
        with _engine_lock:
            if _engine_instance is None:
                _engine_instance = WhisperEngine(settings)
    return _engine_instance
