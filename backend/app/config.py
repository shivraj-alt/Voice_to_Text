"""
Centralized application configuration.

All tunable parameters for the audio pipeline, model selection, and
server behavior live here so they are never hard-coded deep inside
business logic.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STT_", env_file=".env", extra="ignore")

    # --- Server ---
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: list[str] = ["*"]

    # --- Whisper model ---
    # Locked to "small" per project spec. Do not change to medium/large.
    whisper_model_size: str = "small"
    whisper_device: str = "auto"          # "auto" | "cuda" | "cpu"
    # float16 is the accuracy-safe default for GPU. "int8_float16" is a
    # real speed lever worth trying on RTX-class GPUs (Ampere and later,
    # e.g. RTX 30/40 series): noticeably faster inference for a small,
    # usually-imperceptible accuracy cost. Override via STT_WHISPER_COMPUTE_TYPE_GPU.
    whisper_compute_type_gpu: str = "float16"
    whisper_compute_type_cpu: str = "int8"
    whisper_beam_size: int = 5
    whisper_beam_size_partial: int = 1     # greedy for low-latency partials
    # Pin a language (e.g. "en") for consistent results. Auto-detecting language
    # independently on every short partial buffer is unreliable and causes the
    # detected language to visibly flip between calls; leave as None only if
    # you genuinely need multi-language support and accept that trade-off.
    whisper_language: str | None = "en"
    # Domain-specific terms Whisper should be biased toward recognizing --
    # brand names, jargon, acronyms, anything it wouldn't otherwise know.
    # Without this, ambiguous-sounding words get resolved toward whatever
    # is statistically common in general English instead (e.g. a spoken
    # product name getting misheard as a dollar amount). Comma-separated,
    # e.g. STT_WHISPER_HOTWORDS="Dolo 650, Paracetamol, Anthropic, Claude"
    whisper_hotwords: str | None = None
    # Preset medical vocabulary auto-merged with whisper_hotwords above.
    # Set to False to disable (STT_ENABLE_MEDICAL_HOTWORDS=false).
    enable_medical_hotwords: bool = True
    medical_hotwords_path: str = str(Path(__file__).parent / "data" / "medical_hotwords.txt")
    model_cache_dir: str = str(Path.home() / ".cache" / "stt-app" / "models")

    # --- Audio pipeline ---
    sample_rate: int = 16000               # Whisper/Silero/DeepFilterNet all expect 16kHz mono PCM
    chunk_ms: int = 250                    # spec: 250ms client-side chunking
    chunk_overlap_ms: int = 100            # overlap retained between successive chunk reads for context

    # --- VAD (Silero) ---
    # Hysteresis: a HIGHER bar to decide speech has *started* (avoids
    # false triggers on breath noise, clicks, etc.) and a LOWER bar to
    # decide speech is *still going* once we're in it (avoids natural
    # mid-sentence dips -- consonants, quiet syllables -- from being
    # misread as silence and fragmenting the utterance).
    vad_threshold_onset: float = 0.5
    vad_threshold_continue: float = 0.30
    vad_min_silence_ms: int = 600          # silence duration required to finalize a segment
    # Segments shorter than this are treated as noise and skipped. Kept
    # tiny (not the old 150ms) so short real words are never silently
    # discarded -- almost anything intentional clears this bar.
    vad_min_speech_ms: int = 60
    vad_speech_pad_ms: int = 200           # padding added around detected speech to avoid clipping

    # --- Cross-utterance context ---
    # Feed the tail of the previously committed transcript back into
    # Whisper as an initial prompt for the next utterance. Improves
    # consistency (names, terminology, mid-thought continuations split
    # by a pause) without needing to keep old audio around.
    context_carryover_chars: int = 200

    # --- Streaming aggregation ---
    partial_update_interval_ms: int = 250  # how often we re-run whisper on the buffer (was 400)
    # Partial passes only look at the most recent N seconds of the buffer,
    # not the whole utterance so far -- keeps each partial call's latency
    # bounded instead of growing forever the longer you keep talking
    # without a pause. Set generously (20s, vs. the 30s hard cap) so the
    # live preview shows a complete realistic spoken paragraph in full;
    # only pathologically long uninterrupted speech (20s+ with zero
    # pauses) would ever have its earliest words drop out of the LIVE
    # preview -- the eventual final transcript is never windowed like
    # this and always covers the complete buffered audio regardless.
    partial_window_seconds: float = 20.0
    max_buffer_seconds: float = 30.0       # hard cap; force-finalize if a single utterance runs this long

    # --- Load shedding ---
    # Partial passes are a "nice to have" preview -- if the server is
    # already behind (more than this many raw audio chunks queued and not
    # yet processed), skip generating a new partial this round rather than
    # pile more expensive work onto an already-overloaded pipeline. Audio
    # is still buffered and VAD-checked either way -- nothing is lost,
    # only the optional preview transcription is deferred. This is what
    # keeps a slow (e.g. CPU-only) backend from digging itself into a
    # multi-minute backlog: it self-throttles to only the essential work
    # (buffering + the final accurate transcription) under sustained load.
    max_queue_backlog_for_partial: int = 3

    # --- Optional: separate, smaller/faster model for partial passes ---
    # Defaults to "tiny" now that live-preview speed is the top priority --
    # this ONLY affects the ephemeral in-progress preview text. Final,
    # committed transcripts always go through the main model (Whisper
    # Small) regardless of this setting, so accuracy of what's actually
    # kept is completely unaffected. Set to None to disable and reuse the
    # main model for partials too (matches the original "Whisper Small
    # only" spec exactly, at the cost of slower partial updates).
    whisper_partial_model_size: str | None = "tiny"

    # --- Noise suppression (DeepFilterNet2) ---
    enable_denoising: bool = True

    # --- Uploads ---
    max_upload_mb: int = 200
    allowed_upload_extensions: tuple[str, ...] = (".wav", ".mp3", ".flac", ".m4a", ".ogg")
    upload_tmp_dir: str = "/tmp/stt-app-uploads"

    @property
    def resolved_hotwords(self) -> str | None:
        """whisper_hotwords merged with the medical preset file, if enabled."""
        terms: list[str] = []
        if self.enable_medical_hotwords:
            try:
                with open(self.medical_hotwords_path, encoding="utf-8") as f:
                    terms += [
                        line.strip() for line in f if line.strip() and not line.strip().startswith("#")
                    ]
            except OSError:
                pass
        if self.whisper_hotwords:
            terms += [t.strip() for t in self.whisper_hotwords.split(",") if t.strip()]
        return ", ".join(terms) if terms else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
