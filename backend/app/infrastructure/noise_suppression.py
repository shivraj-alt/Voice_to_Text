"""
Infrastructure: DeepFilterNet2 background noise suppression.

DeepFilterNet2 internally operates at 48kHz, while the rest of this
pipeline (Silero VAD, Whisper) operates at 16kHz. This wrapper hides that
mismatch: it upsamples to 48kHz, runs the denoiser, then downsamples the
cleaned audio back to 16kHz for downstream VAD/transcription.

Loaded once as a process-wide singleton, like the other models.
"""
from __future__ import annotations

import threading

import numpy as np
import torch

from app.config import Settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DeepFilterDenoiser:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._lock = threading.Lock()
        self._model = None
        self._df_state = None
        self._model_sr = 48000
        self._enabled = settings.enable_denoising
        self._resamplers: dict[tuple[int, int], "torchaudio.transforms.Resample"] = {}
        # DeepFilterNet's public API (init_df/enhance) has no explicit
        # device argument -- it's easy to end up silently running on CPU
        # even with a GPU available. We place the model explicitly instead
        # of relying on that.
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not self._enabled:
            logger.info("Noise suppression disabled via configuration.")
            return

        try:
            self._install_torchaudio_shim()
            from df.enhance import enhance, init_df

            self._enhance_fn = enhance
            self._model, self._df_state, _ = init_df()
            self._model = self._model.to(self._device)
            self._model.eval()
            self._model_sr = self._df_state.sr()
            logger.info(
                "DeepFilterNet2 loaded successfully (internal sr=%d, device=%s).",
                self._model_sr,
                self._device,
            )
        except Exception as exc:
            # Noise suppression is an enhancement, not a hard requirement --
            # if it fails to load we log loudly and degrade gracefully
            # rather than taking down the whole transcription pipeline.
            logger.error(
                "DeepFilterNet2 failed to load, continuing WITHOUT noise "
                "suppression: %s",
                exc,
            )
            self._enabled = False

    @staticmethod
    def _install_torchaudio_shim() -> None:
        """DeepFilterNet 0.5.6 imports `torchaudio.backend.common.AudioMetaData`,
        removed in torchaudio >= 2.9. Provide a minimal stand-in module so the
        import succeeds; df only uses the class as a type/metadata container.
        """
        try:
            from torchaudio.backend.common import AudioMetaData  # noqa: F401

            return  # real module exists, nothing to do
        except ImportError:
            pass

        import sys
        import types
        from dataclasses import dataclass

        @dataclass
        class AudioMetaData:  # matches torchaudio's old public fields
            sample_rate: int = 0
            num_frames: int = 0
            num_channels: int = 0
            bits_per_sample: int = 0
            encoding: str = ""

        backend = types.ModuleType("torchaudio.backend")
        common = types.ModuleType("torchaudio.backend.common")
        common.AudioMetaData = AudioMetaData
        backend.common = common
        sys.modules["torchaudio.backend"] = backend
        sys.modules["torchaudio.backend.common"] = common

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def device(self) -> str:
        return str(self._device)

    def _get_resampler(self, src_sr: int, dst_sr: int):
        """Resample filter kernels are expensive to construct. Building a
        fresh `torchaudio.transforms.Resample` on every 250ms chunk (as a
        naive `functional.resample` call would) was blocking the asyncio
        event loop long enough to trip the WebSocket's keepalive timeout.
        Building each transform once and reusing it (on the same device as
        the model) fixes that.
        """
        key = (src_sr, dst_sr)
        if key not in self._resamplers:
            import torchaudio

            self._resamplers[key] = torchaudio.transforms.Resample(src_sr, dst_sr).to(self._device)
        return self._resamplers[key]

    def _resample_torch(self, audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
        if src_sr == dst_sr or audio.size == 0:
            return audio
        resampler = self._get_resampler(src_sr, dst_sr)
        tensor = torch.from_numpy(audio).float().unsqueeze(0).to(self._device)
        with torch.no_grad():
            resampled = resampler(tensor)
        return resampled.squeeze(0).cpu().numpy()

    def denoise(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Denoise a mono float32 buffer, returning audio at the same
        `sample_rate` it was given at. No-op if the model failed to load
        or denoising is disabled.

        This method does blocking, synchronous CPU/GPU work -- callers on
        the asyncio event loop (e.g. the WebSocket handler) MUST invoke it
        via `asyncio.to_thread`, never directly, or it will stall the
        event loop and can trip WebSocket keepalive timeouts.
        """
        if not self._enabled or audio.size == 0:
            return audio

        try:
            with self._lock:
                upsampled = self._resample_torch(audio, sample_rate, self._model_sr)
                tensor = torch.from_numpy(upsampled).float().unsqueeze(0).to(self._device)
                with torch.no_grad():
                    enhanced = self._enhance_fn(self._model, self._df_state, tensor)
                enhanced_np = enhanced.squeeze(0).cpu().numpy()
                return self._resample_torch(enhanced_np, self._model_sr, sample_rate)
        except Exception as exc:
            logger.warning("Denoising failed for this chunk, passing audio through raw: %s", exc)
            return audio


_denoiser_instance: DeepFilterDenoiser | None = None
_denoiser_lock = threading.Lock()


def get_denoiser(settings: Settings) -> DeepFilterDenoiser:
    global _denoiser_instance
    if _denoiser_instance is None:
        with _denoiser_lock:
            if _denoiser_instance is None:
                _denoiser_instance = DeepFilterDenoiser(settings)
    return _denoiser_instance
