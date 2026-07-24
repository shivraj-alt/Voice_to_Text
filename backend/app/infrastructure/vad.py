"""
Infrastructure: Silero VAD (Voice Activity Detection).

Silero's model operates on fixed-size frames (512 samples = 32ms at
16kHz) and carries recurrent (LSTM) state forward from one frame to the
next -- it is fundamentally a sequential, stateful model, not a
stateless one. That matters for how this class is used:

A single shared SileroVAD instance CANNOT safely serve multiple
concurrent WebSocket sessions: interleaving frames from two different
audio streams through the same recurrent state would corrupt VAD
accuracy for both of them, silently. So unlike WhisperEngine and
DeepFilterDenoiser (which are stateless per-call and safe to share),
`create_vad_engine` below returns a fresh instance per call and is meant
to be invoked once per session, not cached as a process-wide singleton.
The underlying model weights are small and cheap to reload.
"""
from __future__ import annotations

import threading

import numpy as np
import torch

from app.config import Settings
from app.domain.models import VADResult
from app.utils.logger import get_logger

logger = get_logger(__name__)

_SILERO_FRAME_SAMPLES = 512  # required frame size for 16kHz input


class SileroVAD:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._lock = threading.Lock()
        try:
            from silero_vad import load_silero_vad

            self._model = load_silero_vad(onnx=False)
            self._model.eval()
            self._model.reset_states()
            logger.info("Silero VAD loaded successfully (dedicated instance).")
        except Exception as exc:
            logger.error("Failed to load Silero VAD: %s", exc)
            raise RuntimeError(f"Silero VAD failed to load: {exc}") from exc

    def _frame_probabilities(self, audio: np.ndarray) -> np.ndarray:
        """Return per-frame speech probabilities for a chunk.

        Frames MUST be fed to the model in order, one at a time -- its
        recurrent state advances with each call, which is how it tells
        "sustained speech" apart from a single noisy instant. We do
        convert the whole chunk to a tensor once up front (rather than
        once per frame) to cut some Python/conversion overhead, but the
        per-frame forward passes themselves are inherently sequential.
        """
        n_frames = audio.shape[0] // _SILERO_FRAME_SAMPLES
        if n_frames == 0:
            return np.zeros(0, dtype=np.float32)
        usable = n_frames * _SILERO_FRAME_SAMPLES
        frames = torch.from_numpy(audio[:usable].reshape(n_frames, _SILERO_FRAME_SAMPLES)).float()
        probs = np.empty(n_frames, dtype=np.float32)
        with self._lock, torch.no_grad():
            for i in range(n_frames):
                probs[i] = self._model(frames[i], self._settings.sample_rate).item()
        return probs

    def analyze(self, audio: np.ndarray, continuing: bool = False) -> VADResult:
        """Return an aggregated speech decision for a chunk of audio.

        `continuing` should be True if the session is already in a speech
        state -- this applies the lower "continuation" threshold instead
        of the higher "onset" threshold, implementing hysteresis so brief
        natural dips in confidence mid-sentence don't get misread as the
        start of silence.

        Uses the max frame probability rather than the mean so that a
        short burst of speech inside an otherwise-quiet chunk (e.g. the
        very start of a word) is not diluted away and missed.
        """
        if audio.size < _SILERO_FRAME_SAMPLES:
            return VADResult(is_speech=False, probability=0.0)
        probs = self._frame_probabilities(audio)
        if probs.size == 0:
            return VADResult(is_speech=False, probability=0.0)
        max_prob = float(probs.max())
        threshold = (
            self._settings.vad_threshold_continue if continuing else self._settings.vad_threshold_onset
        )
        return VADResult(is_speech=max_prob >= threshold, probability=max_prob)

    def reset_states(self) -> None:
        with self._lock:
            if hasattr(self._model, "reset_states"):
                self._model.reset_states()


def create_vad_engine(settings: Settings) -> SileroVAD:
    """Create a fresh, session-dedicated VAD instance. See module
    docstring for why this is intentionally NOT a cached singleton.
    """
    return SileroVAD(settings)


_startup_check_passed = False


def verify_vad_loadable(settings: Settings) -> bool:
    """Called once at process startup to fail fast if Silero VAD can't be
    loaded at all, without holding a long-lived instance around for reuse
    (each session gets its own -- see module docstring).
    """
    global _startup_check_passed
    SileroVAD(settings)  # raises on failure; discarded immediately after
    _startup_check_passed = True
    return True


def vad_is_available() -> bool:
    return _startup_check_passed
