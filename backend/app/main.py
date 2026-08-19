"""
FastAPI application entrypoint.

Models (Whisper Small, Silero VAD, DeepFilterNet2) are loaded eagerly at
startup, not lazily on first request, so that:
  1. Startup fails fast and loudly if a model can't load (clear errors,
     per the spec), rather than the first user's connection failing.
  2. The first real transcription isn't penalized with cold-start latency.
"""
from __future__ import annotations

import os

# Must run before torch/ctranslate2 are imported anywhere below (directly or
# transitively) -- works around "OMP: Error #15" on Windows, where PyTorch
# and CTranslate2 each bundle their own copy of Intel's OpenMP runtime.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# On Windows, CTranslate2 (Whisper's inference engine) looks for the
# cuBLAS/cuDNN shared libraries via the OS DLL search path, and Windows
# does not honor LD_LIBRARY_PATH the way Linux does. If those libraries
# were installed via pip (nvidia-cublas-cu12 / nvidia-cudnn-cu12, see
# requirements.txt) rather than a full system CUDA Toolkit, we need to
# explicitly tell Windows where to find them before CTranslate2 tries to
# load. This is a no-op (and safe to skip) on Linux/macOS, and safe to
# skip entirely if those packages aren't installed -- GPU just won't be
# available and everything falls back to CPU as usual.
if os.name == "nt":
    try:
        import nvidia

        # The nvidia-* wheels are namespace packages; on Windows the DLLs
        # live under <pkg>/bin (not <pkg>/lib, and there is no importable
        # nvidia.<pkg>.lib module). CTranslate2 loads cuBLAS/cuDNN via the
        # OS loader, which also consults PATH -- set both to be safe.
        for _root in nvidia.__path__:
            for _pkg in ("cublas", "cudnn"):
                for _sub in ("bin", "lib"):
                    _p = os.path.join(_root, _pkg, _sub)
                    if os.path.isdir(_p):
                        os.add_dll_directory(_p)
                        os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass  # packages not installed -- CPU fallback still works fine

import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.infrastructure.noise_suppression import get_denoiser
from app.infrastructure.vad import verify_vad_loadable
from app.infrastructure.whisper_engine import get_whisper_engine
from app.medical_extraction.model import load_model as load_extraction_model
from app.medical_extraction.routes import router as extract_router
from app.presentation.rest_routes import router as rest_router
from app.presentation.websocket_routes import router as ws_router
from app.utils.logger import configure_logging, get_logger

configure_logging()
logger = get_logger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title="Real-Time Speech-to-Text API",
        description="FastAPI backend: Faster-Whisper (Small) + DeepFilterNet2 + Silero VAD",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(rest_router)
    app.include_router(ws_router)
    app.include_router(extract_router)

    @app.on_event("startup")
    async def _load_models() -> None:
        logger.info("=" * 70)
        logger.info("Starting up: loading models (this may take a while on first run,")
        logger.info("Whisper Small will be downloaded and cached if not present) ...")
        logger.info("=" * 70)
        try:
            whisper = get_whisper_engine(settings)
            logger.info("✓ Faster-Whisper Small ready (device=%s, compute=%s)", whisper.device, whisper.compute_type)
        except Exception as exc:
            logger.critical("FATAL: Whisper model failed to load. The server cannot function without it.")
            logger.critical("Reason: %s", exc)
            sys.exit(1)

        try:
            verify_vad_loadable(settings)
            logger.info("✓ Silero VAD ready")
        except Exception as exc:
            logger.critical("FATAL: Silero VAD failed to load: %s", exc)
            sys.exit(1)

        denoiser = get_denoiser(settings)
        if denoiser.is_enabled:
            logger.info("✓ DeepFilterNet2 ready (device=%s)", denoiser.device)
        else:
            logger.warning(
                "⚠ DeepFilterNet2 is NOT active -- transcription will run without "
                "noise suppression. Check the startup log above for the load error."
            )

        try:
            load_extraction_model()
            logger.info("✓ Medical extraction model (Qwen2.5-3B-Instruct) ready")
        except Exception as exc:
            logger.warning(
                "⚠ Medical extraction model failed to load -- /extract will return "
                "a 500 until this is fixed. Reason: %s", exc,
            )

        logger.info("=" * 70)
        logger.info("Server ready at http://%s:%d", settings.host, settings.port)
        logger.info("=" * 70)

    return app


app = create_app()
