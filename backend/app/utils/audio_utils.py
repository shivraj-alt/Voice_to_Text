"""
Low-level audio utilities.

Responsibilities:
- Convert raw binary PCM frames (Int16LE, mono, arbitrary sample rate) sent
  from the browser into normalized float32 numpy arrays at the target
  sample rate (16kHz), which is what Silero VAD, DeepFilterNet2 and
  Whisper all expect.
- Decode arbitrary uploaded audio files (wav/mp3/flac/m4a/ogg) into the
  same normalized representation, using ffmpeg as the universal decoder
  so we don't have to hand-roll per-format parsers.
"""
from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from app.utils.logger import get_logger

logger = get_logger(__name__)


def int16_pcm_bytes_to_float32(raw: bytes) -> np.ndarray:
    """Convert little-endian Int16 PCM bytes into a normalized float32 array in [-1, 1]."""
    if len(raw) % 2 != 0:
        # Drop a dangling odd byte rather than crash a whole session over one bad frame.
        raw = raw[:-1]
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return arr


def float32_to_int16_pcm_bytes(arr: np.ndarray) -> bytes:
    clipped = np.clip(arr, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


_TARGET_RMS = 0.05  # ~ comfortable speech level for VAD/Whisper


def normalize_volume(audio: np.ndarray) -> np.ndarray:
    """Auto-gain: brings quiet speech up and prevents loud speech from
    dominating, so detection/accuracy doesn't depend on mic distance or
    speaker volume. Cheap (numpy only), no added latency.
    """
    if audio.size == 0:
        return audio
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    if rms < 1e-6:
        return audio  # silence -- don't amplify noise floor
    gain = _TARGET_RMS / rms
    gain = min(gain, 6.0)  # cap so near-silent noise isn't blown up
    return np.clip(audio * gain, -1.0, 1.0).astype(np.float32)


def resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Fast, dependency-light linear resampler for the microphone hot path.

    Linear interpolation is sufficient here because the browser already
    band-limits the signal and this runs on every incoming chunk; a
    higher-order resampler (librosa/soxr) is used instead for file uploads
    where quality matters more than per-chunk latency.
    """
    if src_rate == dst_rate or audio.size == 0:
        return audio.astype(np.float32, copy=False)
    duration = audio.shape[0] / src_rate
    dst_len = max(1, int(round(duration * dst_rate)))
    src_x = np.linspace(0.0, duration, num=audio.shape[0], endpoint=False)
    dst_x = np.linspace(0.0, duration, num=dst_len, endpoint=False)
    return np.interp(dst_x, src_x, audio).astype(np.float32)


class OverlapBuffer:
    """Maintains a rolling audio buffer with overlap so word boundaries at
    chunk edges are never clipped.

    Backed by a pre-allocated fixed-capacity array rather than repeated
    `np.concatenate`. Concatenating on every push re-copies the ENTIRE
    accumulated buffer each time -- for a long utterance that's quadratic
    total work (a 10-second utterance does several million sample-copies
    just in buffer bookkeeping). Here, appending new audio is O(new chunk
    size) in the common case; the whole existing buffer is only ever
    shifted when genuinely at capacity, which is rare (utterances rarely
    reach the 30s cap).
    """

    def __init__(self, overlap_samples: int, max_samples: int):
        self._overlap_samples = overlap_samples
        self._max_samples = max(max_samples, overlap_samples, 1)
        self._buf = np.zeros(self._max_samples, dtype=np.float32)
        self._length = 0  # self._buf[:self._length] holds the valid audio

    def push(self, samples: np.ndarray) -> None:
        n = samples.shape[0]
        if n == 0:
            return
        if n >= self._max_samples:
            # A single incoming chunk alone exceeds total capacity -- keep
            # only its tail (matches the old truncate-to-max behavior).
            self._buf[:] = samples[-self._max_samples :]
            self._length = self._max_samples
            return
        if self._length + n > self._max_samples:
            # At capacity: slide existing content left to make room. O(n)
            # but rare -- only triggers once a session is already near the
            # 30s cap, not on every ordinary chunk.
            keep = self._max_samples - n
            self._buf[:keep] = self._buf[self._length - keep : self._length]
            self._length = keep
        self._buf[self._length : self._length + n] = samples
        self._length += n

    @property
    def buffer(self) -> np.ndarray:
        return self._buf[: self._length]

    def reset(self, keep_overlap: bool = True) -> None:
        if keep_overlap and self._length > self._overlap_samples:
            keep = self._overlap_samples
            self._buf[:keep] = self._buf[self._length - keep : self._length]
            self._length = keep
        else:
            self._length = 0

    def __len__(self) -> int:
        return self._length


async def decode_uploaded_file(path: Path, target_sample_rate: int = 16000) -> np.ndarray:
    """Decode any supported upload format (wav/mp3/flac/m4a/ogg) into a
    mono float32 array at `target_sample_rate` using ffmpeg as a universal
    decoder, run off the event loop thread.
    """

    def _run() -> np.ndarray:
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(path),
            "-ac",
            "1",
            "-ar",
            str(target_sample_rate),
            "-f",
            "f32le",
            "-loglevel",
            "error",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            stderr = proc.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"ffmpeg failed to decode '{path.name}': {stderr.strip()}")
        return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float32)

    try:
        return await asyncio.to_thread(_run)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ffmpeg binary not found on PATH. Install ffmpeg (e.g. `apt install ffmpeg` "
            "or `brew install ffmpeg`) to enable audio upload transcription."
        ) from exc


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    sf.write(str(path), audio, sample_rate, subtype="PCM_16")
