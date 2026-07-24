"""
Application layer: transcription of uploaded audio files (wav/mp3/flac/m4a/ogg).

Reuses the exact same denoising + Whisper Small model instances as the
live streaming path -- there is only ever one model loaded per process.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from app.config import Settings
from app.domain.models import TranscriptionResult, UnsupportedAudioFormatError
from app.infrastructure.noise_suppression import DeepFilterDenoiser
from app.infrastructure.whisper_engine import WhisperEngine
from app.utils.audio_utils import decode_uploaded_file
from app.utils.logger import get_logger

logger = get_logger(__name__)


class TranscriptionService:
    def __init__(
        self,
        settings: Settings,
        whisper: WhisperEngine,
        denoiser: DeepFilterDenoiser,
    ):
        self._settings = settings
        self._whisper = whisper
        self._denoiser = denoiser

    def validate_extension(self, filename: str) -> None:
        ext = Path(filename).suffix.lower()
        if ext not in self._settings.allowed_upload_extensions:
            raise UnsupportedAudioFormatError(
                f"Unsupported file extension '{ext}'. Allowed: "
                f"{', '.join(self._settings.allowed_upload_extensions)}"
            )

    async def transcribe_file(self, path: Path) -> TranscriptionResult:
        start = time.time()
        audio = await decode_uploaded_file(path, target_sample_rate=self._settings.sample_rate)

        if self._denoiser.is_enabled and audio.size > 0:
            # For file uploads we can afford to denoise in larger windows
            # (a few seconds at a time) rather than 250ms chunks, which
            # gives DeepFilterNet2 more context and better quality.
            window = self._settings.sample_rate * 5
            cleaned = np.concatenate(
                [
                    self._denoiser.denoise(audio[i : i + window], self._settings.sample_rate)
                    for i in range(0, audio.size, window)
                ]
            ) if audio.size > 0 else audio
            audio = cleaned

        segments, language = await self._whisper.transcribe_file(audio)
        full_text = " ".join(seg.text for seg in segments).strip()

        return TranscriptionResult(
            text=full_text,
            segments=segments,
            language=language,
            duration_seconds=audio.shape[0] / self._settings.sample_rate,
            device_used=self._whisper.device,
        )
