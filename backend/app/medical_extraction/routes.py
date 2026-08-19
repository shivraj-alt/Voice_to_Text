"""
Medical text extraction routes -- merged from the medical-text-extractor
project. Logic in extractor.py/model.py/schemas.py is unchanged; this file
only wires it into the shared FastAPI app as a router.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from app.medical_extraction.extractor import extract_medical_json
from app.medical_extraction.schemas import ExtractRequest, ExtractResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/extract-health")
async def extract_health_check():
    return {"status": "ok", "model": "Qwen2.5-3B-Instruct"}


@router.post("/extract", response_model=ExtractResponse)
async def extract(request: ExtractRequest):
    if not request.paragraph or not request.paragraph.strip():
        raise HTTPException(status_code=400, detail="Paragraph cannot be empty.")

    logger.info("Extract request received -- paragraph length: %d chars.", len(request.paragraph))

    try:
        success, data, raw_output = extract_medical_json(request.paragraph)
    except Exception as exc:
        logger.error("Pipeline error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}")

    return ExtractResponse(
        success=success,
        data=data,
        error=None if success else "Partial extraction — some fields may be null.",
        raw_output=raw_output if not success else None,
    )
