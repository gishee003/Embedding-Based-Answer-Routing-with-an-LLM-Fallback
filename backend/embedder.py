"""
embedder.py — Lightweight embedding utility using HuggingFace transformers directly.

Avoids sentence-transformers v6 which pulls in datasets/aiohttp causing MemoryErrors
on Python 3.13. We implement mean-pooling + L2 normalisation manually — this produces
identical embeddings to SentenceTransformer('all-MiniLM-L6-v2').
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _tokenizer is None:
        print(f"[embedder] Loading tokenizer from {MODEL_NAME} ...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        print(f"[embedder] Loading model ...")
        _model = AutoModel.from_pretrained(MODEL_NAME)
        _model.eval()
        print(f"[embedder] Model ready. Dim={EMBEDDING_DIM}")


def _mean_pool(model_output, attention_mask) -> torch.Tensor:
    """Mean pooling across token dimension, weighted by attention mask."""
    token_emb = model_output.last_hidden_state          # (B, T, D)
    mask_exp = attention_mask.unsqueeze(-1).float()     # (B, T, 1)
    summed = (token_emb * mask_exp).sum(dim=1)          # (B, D)
    count = mask_exp.sum(dim=1).clamp(min=1e-9)        # (B, 1)
    return summed / count                               # (B, D)


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """
    Embed a list of texts.
    Returns a list of L2-normalised float vectors of dimension EMBEDDING_DIM.
    """
    _load()
    all_vecs: list[np.ndarray] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        encoded = _tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with torch.no_grad():
            output = _model(**encoded)

        pooled = _mean_pool(output, encoded["attention_mask"])   # (B, D)
        normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
        all_vecs.append(normed.cpu().numpy())

    result = np.concatenate(all_vecs, axis=0)   # (N, D)
    return result.tolist()


def embed_one(text: str) -> list[float]:
    """Embed a single string."""
    return embed_texts([text])[0]
