"""Presentation layer: REST endpoints (health check + file upload transcription)."""
from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from app.application.session_manager import get_session_manager
from app.application.transcription_service import TranscriptionService
from app.config import get_settings
from app.domain.models import PipelineError
from app.infrastructure.noise_suppression import get_denoiser
from app.infrastructure.vad import vad_is_available
from app.infrastructure.whisper_engine import get_whisper_engine
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.get("/health")
async def health() -> JSONResponse:
    settings = get_settings()
    try:
        whisper = get_whisper_engine(settings)
        denoiser = get_denoiser(settings)
        model_ready = whisper.is_ready
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy", "error": str(exc)},
        )

    return JSONResponse(
        content={
            "status": "ok",
            "model": f"whisper-{settings.whisper_model_size}",
            "device": whisper.device,
            "compute_type": whisper.compute_type,
            "denoising_enabled": denoiser.is_enabled,
            "vad_loaded": vad_is_available(),
            "active_sessions": get_session_manager().active_count,
        }
    )


@router.post("/api/transcribe/upload")
async def transcribe_upload(file: UploadFile = File(...)) -> JSONResponse:
    settings = get_settings()

    if file.filename is None:
        raise HTTPException(status_code=400, detail="No filename provided.")

    tmp_dir = Path(settings.upload_tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}_{Path(file.filename).name}"

    try:
        whisper = get_whisper_engine(settings)
        denoiser = get_denoiser(settings)
        service = TranscriptionService(settings, whisper, denoiser)
        service.validate_extension(file.filename)

        size = 0
        max_bytes = settings.max_upload_mb * 1024 * 1024
        with open(tmp_path, "wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    raise PipelineError(
                        f"File exceeds maximum upload size of {settings.max_upload_mb}MB."
                    )
                f.write(chunk)

        result = await service.transcribe_file(tmp_path)

        return JSONResponse(
            content={
                "text": result.text,
                "language": result.language,
                "duration_seconds": result.duration_seconds,
                "device_used": result.device_used,
                "segments": [
                    {
                        "text": seg.text,
                        "start_ms": seg.start_ms,
                        "end_ms": seg.end_ms,
                        "confidence": seg.confidence,
                    }
                    for seg in result.segments
                ],
            }
        )
    except PipelineError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Upload transcription failed")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
