"""
reranker.py — Local cross-encoder for entailment/contradiction scoring.

Cosine similarity (embedder.py) measures whether a student's answer sits near a
cluster's representative answer in embedding space — but two sentences that share
almost all their vocabulary can still assert opposite things ("the array must be
sorted" vs. "the array must be unordered"), and cosine similarity cannot tell them
apart. A cross-encoder jointly encodes both sentences together (instead of
embedding each one independently), so it can be asked directly: does the student's
answer entail, contradict, or sit neutrally against this cluster's representative
answer?

Loaded the same way embedder.py loads its model: once, lazily, via plain
`transformers` (no sentence-transformers CrossEncoder wrapper, for the same
Python 3.13 / memory reasons documented in embedder.py).
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Lighter sibling of cross-encoder/nli-deberta-v3-base — same MiniLM family as the
# embedder, so it stays cheap enough to run on every plausible answer, not just ties.
MODEL_NAME = os.getenv("RERANKER_MODEL", "cross-encoder/nli-MiniLM2-L6-H768")

_tokenizer = None
_model = None
_id2label = None


def _load():
    global _tokenizer, _model, _id2label
    if _model is None:
        print(f"[reranker] Loading tokenizer from {MODEL_NAME} ...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        print(f"[reranker] Loading cross-encoder model ...")
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        _model.eval()
        # Normalise labels to lowercase so callers don't need to know this
        # model's exact label casing/order (it varies between NLI checkpoints).
        _id2label = {i: label.lower() for i, label in _model.config.id2label.items()}
        missing = {"entailment", "neutral", "contradiction"} - set(_id2label.values())
        if missing:
            raise RuntimeError(
                f"[reranker] Unexpected label set from {MODEL_NAME}: {_id2label} "
                f"(missing {missing}). RERANKER_MODEL must be a 3-way NLI checkpoint."
            )
        print(f"[reranker] Model ready. Labels={_id2label}")


def warm_up():
    """Load the model eagerly (call at app startup to avoid a slow first request)."""
    _load()


def score_pairs(pairs: list[tuple[str, str]]) -> list[dict]:
    """
    Score a batch of (student_answer, cluster_representative_answer) pairs.

    Returns one {"entailment": float, "neutral": float, "contradiction": float}
    dict per pair, softmax-normalised so the three values sum to 1.0. Batching
    the candidate set into a single forward pass (instead of one call per
    candidate) is what keeps a 3-candidate tie cheap.
    """
    if not pairs:
        return []
    _load()

    premises = [p[0] for p in pairs]
    hypotheses = [p[1] for p in pairs]

    encoded = _tokenizer(
        premises,
        hypotheses,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = _model(**encoded).logits  # (N, 3)

    probs = torch.nn.functional.softmax(logits, dim=1).tolist()

    results = []
    for row in probs:
        scores = {_id2label[i]: round(v, 6) for i, v in enumerate(row)}
        results.append(scores)
    return results


def score_pair(answer: str, cluster_representative_answer: str) -> dict:
    """Convenience wrapper around score_pairs() for a single comparison."""
    return score_pairs([(answer, cluster_representative_answer)])[0]


def best_of_phrasings(answer: str, phrasings: list[str]) -> dict:
    """
    Score `answer` against every known phrasing of one cluster and return the single
    best result (highest entailment).

    A cluster's embedding is built from exactly one representative_answer, but its
    meaning can be restated in more than one sentence structure (a hedge — "X, or Y,
    or Z" — vs. a confident single claim). A real answer that matches the cluster's
    *content* in a *different register* than the one embedded example was scoring
    near-zero entailment against that one example alone; checking every known
    phrasing and keeping the best match is what closes that gap.
    """
    if not phrasings:
        raise ValueError("phrasings must be non-empty")
    scores = score_pairs([(answer, p) for p in phrasings])
    return max(scores, key=lambda s: s["entailment"])
