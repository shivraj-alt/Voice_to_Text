# backend/extractor.py

import json
import re
import logging
from typing import Any, Dict, Tuple

from app.medical_extraction.model import run_inference

logger = logging.getLogger(__name__)

# ── Master extraction prompt ───────────────────────────────────────────────────
EXTRACTION_PROMPT = """
You are a medical data extraction expert.

Extract ALL medical information from the paragraph below and return it
as a single valid JSON object that strictly follows the schema provided.

STRICT RULES:
1. Return ONLY the JSON object — no markdown fences (no ```), no explanation.
2. Use null  for every field that is NOT found in the paragraph.
3. Use []    for every array field that has no data.
4. Use {{}}   for extra_fields when there is nothing extra.
5. Place any information that does not fit the fixed fields inside "extra_fields".
6. Never invent or assume data that is not explicitly stated.
7. All arrays must contain proper JSON objects, not plain strings, where shown.

REQUIRED JSON SCHEMA:
{{
  "patient_info": {{
    "name": null,
    "age": null,
    "gender": null,
    "date_of_birth": null,
    "contact_number": null,
    "address": null,
    "patient_id": null,
    "blood_group": null
  }},
  "vitals": {{
    "blood_pressure": null,
    "heart_rate": null,
    "temperature": null,
    "respiratory_rate": null,
    "oxygen_saturation": null,
    "weight": null,
    "height": null,
    "bmi": null,
    "pulse": null,
    "blood_glucose": null
  }},
  "chief_complaint": null,
  "history_of_present_illness": null,
  "past_medical_history": [],
  "family_history": null,
  "social_history": null,
  "allergies": [],
  "symptoms": [],
  "diagnosis": [],
  "differential_diagnosis": [],
  "drugs": [
    {{
      "name": null,
      "dosage": null,
      "frequency": null,
      "route": null,
      "duration": null,
      "instructions": null
    }}
  ],
  "investigations": [
    {{
      "test_name": null,
      "result": null,
      "normal_range": null,
      "unit": null,
      "status": null
    }}
  ],
  "prescription": [
    {{
      "medicine_name": null,
      "dosage": null,
      "frequency": null,
      "duration": null,
      "instructions": null
    }}
  ],
  "doctor_info": {{
    "name": null,
    "specialization": null,
    "registration_number": null,
    "hospital": null,
    "contact": null
  }},
  "follow_up": null,
  "advice": [],
  "date_of_visit": null,
  "extra_fields": {{}}
}}

MEDICAL PARAGRAPH:
{paragraph}

JSON OUTPUT:
"""


# ── Helpers ────────────────────────────────────────────────────────────────────

def _clean_raw_output(raw: str) -> str:
    """Strip markdown fences and surrounding whitespace."""
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    raw = re.sub(r"\s*```$",           "", raw.strip())
    return raw.strip()


def _extract_json_block(text: str) -> str:
    """
    Locate and return the first complete {...} block.
    Handles cases where the model emits a short sentence before the JSON.
    """
    start = text.find("{")
    if start == -1:
        return text          # let json.loads raise the error

    depth = 0
    for idx, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start: idx + 1]

    return text[start:]      # malformed — return what we have


def _fill_missing_keys(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Guarantee every required top-level key exists.
    Nested dict keys are also back-filled so downstream code
    never hits a KeyError.
    """
    defaults: Dict[str, Any] = {
        "patient_info": {
            "name": None, "age": None, "gender": None,
            "date_of_birth": None, "contact_number": None,
            "address": None, "patient_id": None, "blood_group": None,
        },
        "vitals": {
            "blood_pressure": None, "heart_rate": None,
            "temperature": None, "respiratory_rate": None,
            "oxygen_saturation": None, "weight": None,
            "height": None, "bmi": None,
            "pulse": None, "blood_glucose": None,
        },
        "chief_complaint":             None,
        "history_of_present_illness":  None,
        "past_medical_history":        [],
        "family_history":              None,
        "social_history":              None,
        "allergies":                   [],
        "symptoms":                    [],
        "diagnosis":                   [],
        "differential_diagnosis":      [],
        "drugs":                       [],
        "investigations":              [],
        "prescription":                [],
        "doctor_info": {
            "name": None, "specialization": None,
            "registration_number": None,
            "hospital": None, "contact": None,
        },
        "follow_up":     None,
        "advice":        [],
        "date_of_visit": None,
        "extra_fields":  {},
    }

    for key, default_val in defaults.items():
        if key not in data:
            data[key] = default_val
        elif isinstance(default_val, dict) and isinstance(data[key], dict):
            for sub_key, sub_default in default_val.items():
                if sub_key not in data[key]:
                    data[key][sub_key] = sub_default

    return data


# ── Main extraction pipeline ───────────────────────────────────────────────────

def extract_medical_json(
    paragraph: str,
) -> Tuple[bool, Dict[str, Any], str]:
    """
    Convert a raw medical paragraph into a structured dict.

    Returns
    -------
    (success, data, raw_output)
        success    — True if valid JSON was produced
        data       — fully-populated dict (nulls for missing fields)
        raw_output — the model's raw text (useful for debugging failures)
    """
    paragraph = paragraph.strip()
    if not paragraph:
        return False, _fill_missing_keys({}), "Empty paragraph."

    prompt = EXTRACTION_PROMPT.format(paragraph=paragraph)

    # ── Attempt 1 ─────────────────────────────────────────────────────────────
    try:
        raw      = run_inference(prompt, max_new_tokens=1500)
        cleaned  = _clean_raw_output(raw)
        block    = _extract_json_block(cleaned)
        data     = json.loads(block)
        data     = _fill_missing_keys(data)
        logger.info("✅ Extraction succeeded on attempt 1.")
        return True, data, raw

    except (json.JSONDecodeError, ValueError) as err1:
        logger.warning(
            "Attempt 1 produced invalid JSON (%s). Retrying …", err1
        )

    # ── Attempt 2 — stricter re-prompt ────────────────────────────────────────
    retry_prompt = (
        "Your previous response was not valid JSON.\n"
        "You MUST return ONLY the raw JSON object — "
        "no markdown, no explanation, nothing else.\n\n"
        + prompt
    )

    try:
        raw2     = run_inference(retry_prompt, max_new_tokens=1500)
        cleaned2 = _clean_raw_output(raw2)
        block2   = _extract_json_block(cleaned2)
        data2    = json.loads(block2)
        data2    = _fill_missing_keys(data2)
        logger.info("✅ Extraction succeeded on attempt 2.")
        return True, data2, raw2

    except (json.JSONDecodeError, ValueError) as err2:
        logger.error(
            "Both extraction attempts failed. Last error: %s", err2
        )
        # Return a fully-null scaffold — frontend never gets an empty response
        return False, _fill_missing_keys({}), str(err2)