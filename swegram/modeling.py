"""Model loading and batched scoring, shared by train.py, predict.py and evaluate_dalaj.py."""
from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 256


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name_or_path: str, device: str | None = None):
    """Load tokenizer and a single-output classifier; the logit is turned into a score by a sigmoid."""
    device = device or pick_device()
    tok = AutoTokenizer.from_pretrained(name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(name_or_path, num_labels=1)
    return tok, model.to(device).eval()


@torch.inference_mode()
def score_texts(texts: list[str], tok, model, batch_size: int = 32, max_length: int = MAX_LENGTH) -> np.ndarray:
    """Score texts in [0, 1]. Texts are batched by length so that little padding is computed."""
    order = np.argsort([len(t) for t in texts])
    scores = np.empty(len(texts), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start:start + batch_size]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt").to(model.device)
        logits = model(**enc).logits.squeeze(-1).float()
        scores[idx] = torch.sigmoid(logits).cpu().numpy()
    return scores
