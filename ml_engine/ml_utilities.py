import logging
import sys
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

# Defer torch import to runtime so environments without GPU still run
try:
    import torch
except Exception:
    torch = None

from transformers import AutoTokenizer, BartForConditionalGeneration

# ---------- Logging / small utilities ----------
logger = logging.getLogger("summarizer")
if not logger.handlers:
    handler = logging.StreamHandler(stream=sys.stderr)
    formatter = logging.Formatter("[%(levelname)s] %(asctime)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


@dataclass(frozen=True)
class SummarizerConfig:
    checkpoint: str = "facebook/bart-large-cnn"
    device: str = "cpu"  # will attempt to use 'cuda' if available (see "_load_model_and_tokenizer")
    num_beams: int = 1


# keep config centralized so future changes are obvious
DEFAULT_CONFIG = SummarizerConfig()


# ---------- Model / Tokenizer loader (cached) ----------
@lru_cache(maxsize=2)
def _load_model_and_tokenizer(checkpoint: str, device: str) -> Tuple[AutoTokenizer, BartForConditionalGeneration, str]:
    """
    Load tokenizer and model. Cached to avoid repeated loads.
    Returns (tokenizer, model, device_used).
    """
    logger.info("Loading tokenizer and model from checkpoint: %s", checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = BartForConditionalGeneration.from_pretrained(checkpoint)

    device_used = "cpu"
    # If torch is available and cuda is requested, try to move model to GPU.
    if torch is not None:
        try:
            if device == "cuda" and torch.cuda.is_available():
                model.to("cuda")
                device_used = "cuda"
                logger.info("Model moved to CUDA device.")
            else:
                # keep on cpu
                model.to("cpu")
                device_used = "cpu"
                logger.info("Model on CPU.")
        except Exception as e:
            logger.warning("Could not move model to requested device (%s). Falling back to CPU. Error: %s", device, e)
            model.to("cpu")
            device_used = "cpu"
    else:
        logger.info("Torch not available; running on CPU.")
        device_used = "cpu"

    return tokenizer, model, device_used


def _is_blank_text(text: str) -> bool:
    """Return True if text is empty or only whitespace/newlines."""
    return len(text.strip()) == 0


def _validate_lengths(min_length: int, max_length: int) -> None:
    """Validate generation length arguments; raises ValueError on clearly invalid inputs."""
    if min_length < 0:
        raise ValueError("min_length must be >= 0")
    if max_length < 1:
        raise ValueError("max_length must be >= 1")
    if min_length > max_length:
        # keep behavior explicit: we raise so the caller can see misuse
        raise ValueError("min_length cannot be greater than max_length")


# ---------- Public API ----------
def summarize_text(ARTICLE: str, max_length: int = 130, min_length: int = 0) -> str:
    if _is_blank_text(ARTICLE):
        logger.debug("Received blank ARTICLE; returning empty string.")
        return ""

    _validate_lengths(min_length, max_length)

    tokenizer, model, device_used = _load_model_and_tokenizer(DEFAULT_CONFIG.checkpoint, DEFAULT_CONFIG.device)

    try:
        inputs = tokenizer([ARTICLE], padding=True, return_tensors="pt")
    except Exception as e:
        logger.exception("Tokenization failed: %s", e)
        raise

    # log some lightweight stats (doesn't mutate inputs)
    try:
        input_ids = inputs["input_ids"]
        seq_len = input_ids.shape[-1] if hasattr(input_ids, "shape") else None
        logger.info("Tokenized ARTICLE: batch_size=1, seq_len=%s, device=%s", seq_len, device_used)
    except Exception:
        logger.debug("Could not determine token length for logging.")

    # prepare generation kwargs exactly as original
    gen_kwargs = {
        "num_beams": DEFAULT_CONFIG.num_beams,  
        "min_length": min_length,
        "max_length": max_length,
    }

    # include attention_mask if available (harmless and common)
    if "attention_mask" in inputs:
        inputs_for_generate = {"input_ids": inputs["input_ids"], "attention_mask": inputs["attention_mask"]}
    else:
        inputs_for_generate = {"input_ids": inputs["input_ids"]}

    # move tensors to the same device as model if torch is available
    if torch is not None:
        try:
            model_device = next(model.parameters()).device
            if inputs_for_generate["input_ids"].device != model_device:
                inputs_for_generate = {k: v.to(model_device) for k, v in inputs_for_generate.items()}
                logger.debug("Moved input tensors to model device: %s", model_device)
        except Exception:
            logger.debug("Could not move input tensors to model device; continuing on default device.")

    # Call generate
    try:
        summary_ids = model.generate(**inputs_for_generate, **gen_kwargs)
    except Exception as e:
        logger.exception("Model generation failed: %s", e)
        raise

    try:
        summary_text = tokenizer.decode(summary_ids[0], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    except Exception as e:
        logger.exception("Decoding summary failed: %s", e)
        raise

    logger.info("Generated summary length=%d", len(summary_text))
    return summary_text
