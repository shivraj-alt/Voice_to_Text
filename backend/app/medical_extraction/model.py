# backend/model.py

import torch
import logging

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)

# ── Global singletons (loaded once, reused forever) ───────────────────────────
_tokenizer = None
_model     = None

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def get_bnb_config() -> BitsAndBytesConfig:
    """
    4-bit NF4 quantisation config.
    Keeps VRAM usage well under 4 GB on the RTX 3050 Laptop GPU.
    float16 compute is the fastest dtype on Nvidia Ampere cards.
    """
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_model():
    """
    Download (first run only) and load Qwen2.5-3B-Instruct.

    - No HuggingFace token required  — the model is public.
    - Uses 4-bit quantisation        — safe for 4 GB VRAM + 8 GB RAM.
    - Subsequent calls return the    cached singleton immediately.
    """
    global _tokenizer, _model

    # Return cached objects on every call after the first
    if _tokenizer is not None and _model is not None:
        logger.info("Model already in memory — skipping reload.")
        return _tokenizer, _model

    # ── Tokenizer ──────────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Downloading / loading tokenizer for: %s", MODEL_ID)
    logger.info("No HuggingFace token required (public model).")
    logger.info("=" * 60)

    try:
        _tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
        )
        logger.info("✅ Tokenizer ready.")
    except Exception as exc:
        logger.critical("❌ Tokenizer failed: %s", exc, exc_info=True)
        raise RuntimeError(f"Tokenizer load error: {exc}") from exc

    # ── Model ──────────────────────────────────────────────────────────────────
    logger.info("Loading model weights with 4-bit quantisation …")
    logger.info("First run will download ~6 GB — please wait …")

    has_cuda = torch.cuda.is_available()
    if not has_cuda:
        logger.warning(
            "No CUDA GPU detected -- bitsandbytes 4-bit quantisation requires CUDA. "
            "Falling back to full-precision CPU load (slower, more RAM, but works)."
        )

    load_kwargs = dict(trust_remote_code=True, low_cpu_mem_usage=True)
    if has_cuda:
        load_kwargs["quantization_config"] = get_bnb_config()
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["torch_dtype"] = torch.float32

    try:
        _model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
        if not has_cuda:
            _model.to("cpu")
        _model.eval()
        device = next(_model.parameters()).device
        logger.info("✅ Model loaded on device: %s", device)
    except Exception as exc:
        logger.critical("❌ Model load failed: %s", exc, exc_info=True)
        raise RuntimeError(f"Model load error: {exc}") from exc

    return _tokenizer, _model


def run_inference(prompt: str, max_new_tokens: int = 1500) -> str:
    """
    Run one forward pass through the model and return the generated text.

    Strategy
    --------
    - Greedy decoding  (do_sample=False)  → fastest + most consistent output.
    - repetition_penalty=1.1              → prevents looping JSON output.
    - CUDA OOM is caught and re-raised    with a clear human-readable message.
    """
    tokenizer, model = load_model()

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise medical data extraction assistant. "
                "You extract structured information from medical paragraphs "
                "and return ONLY valid JSON — no markdown fences, "
                "no explanation, no extra text whatsoever."
            ),
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]

    # ── Build prompt string ────────────────────────────────────────────────────
    try:
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception as tmpl_err:
        logger.warning(
            "Chat template unavailable (%s) — using plain prompt.", tmpl_err
        )
        text = (
            "System: You are a precise medical data extraction assistant. "
            "Return ONLY valid JSON, no markdown, no commentary.\n\n"
            f"User: {prompt}\n\nAssistant:"
        )

    # ── Tokenise ───────────────────────────────────────────────────────────────
    try:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=3072,
        ).to(model.device)
    except Exception as tok_err:
        raise RuntimeError(f"Tokenisation error: {tok_err}") from tok_err

    # ── Generate ───────────────────────────────────────────────────────────────
    try:
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        logger.error("CUDA OOM — cache cleared.")
        raise RuntimeError(
            "GPU ran out of memory. "
            "Please shorten the paragraph and try again."
        )
    except Exception as gen_err:
        raise RuntimeError(f"Generation error: {gen_err}") from gen_err

    # ── Decode (new tokens only) ───────────────────────────────────────────────
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    result     = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return result.strip()