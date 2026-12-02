"""
main.py — Adaptive Viva System FastAPI backend.

Endpoints
---------
GET  /                          → health check
GET  /tables                    → list available tables
GET  /tables/questions          → view all question nodes (tree overview)
GET  /tables/questions/{id}     → view a single question + its clusters
GET  /tables/answer_clusters    → view all answer clusters (with scores)
GET  /tables/tree               → visualise the full tree structure

GET  /viva/start                → returns the root question to begin the viva
POST /viva/answer               → submit an answer, get similarity scores + next question

GET  /viva/test-answers         → returns 6 sample answers (1 correct, 2 partial, 3 wrong)
                                   for testing the traversal logic
"""

import os
import re
import uuid
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

load_dotenv()

from database import get_db, engine, Base, run_lightweight_migrations
from models import Question, AnswerCluster, ClusterPhrasing, EMBEDDING_DIM
from embedder import embed_one as embed_text, MODEL_NAME as EMBEDDING_MODEL_NAME
import reranker
from cluster_texts import representative_answer_for, representative_answers_for
import llm_classifier
import tree_writer
from cluster_categories import effective_category

SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.65"))

# ── Cross-encoder reranking config (see reranker.py) ────────────────────────
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
RERANKER_FLOOR = float(os.getenv("RERANKER_FLOOR", "0.45"))
# Widened from the original 0.05 to 0.15 so a cluster's alt_phrasings stay
# reachable even when its ONE embedded original phrasing doesn't rank in the
# top few by cosine — see the candidate-set comment in submit_answer() for the
# full reasoning and the swept evidence for why 0.15 (not "no margin at all").
RERANKER_MARGIN = float(os.getenv("RERANKER_MARGIN", "0.15"))
RERANKER_ENTAILMENT_THRESHOLD = float(os.getenv("RERANKER_ENTAILMENT_THRESHOLD", "0.25"))
# Safety cap on the candidate set, not active pruning — every node has 5
# clusters today. Set well above that so a future node with more clusters
# (Phase B) doesn't silently reintroduce the same reachability gap.
RERANKER_MAX_CANDIDATES = int(os.getenv("RERANKER_MAX_CANDIDATES", "10"))

# ── LLM fallback config (Phase A — see llm_classifier.py) ───────────────────
# Opt-in and off by default: unlike the reranker, this calls a hosted API and
# needs a real ANTHROPIC_API_KEY (or `ant auth login`) to work at all.
USE_LLM_FALLBACK = os.getenv("USE_LLM_FALLBACK", "false").lower() == "true"

# ── LLM write-back config (Phase B — see tree_writer.py) ────────────────────
# Only matters when USE_LLM_FALLBACK is also true. Kept as its own flag,
# separate from USE_LLM_FALLBACK, because writing to the tree is a more
# consequential action than just classifying one answer — this makes it
# possible to get the LLM's classification and feedback without yet letting
# it change what future students see.
USE_LLM_WRITEBACK = os.getenv("USE_LLM_WRITEBACK", "true").lower() == "true"

# Phase B added a new table (cluster_phrasings) and a new column
# (answer_clusters.category). create_all() only creates tables that don't
# exist yet; the ALTER TABLE for the new column on the existing
# answer_clusters table is handled separately, since create_all() can't do that.
Base.metadata.create_all(bind=engine)
run_lightweight_migrations()

# Warm up the models at startup
print(f"[startup] Pre-loading embedding model '{EMBEDDING_MODEL_NAME}' ...")
embed_text("warm up")   # triggers model download + load once
print(f"[startup] Model ready. Dim={EMBEDDING_DIM}, Threshold={SIMILARITY_THRESHOLD}")

if USE_RERANKER:
    print(f"[startup] Pre-loading reranker model '{reranker.MODEL_NAME}' ...")
    reranker.warm_up()
    print(
        f"[startup] Reranker ready. floor={RERANKER_FLOOR}, margin={RERANKER_MARGIN}, "
        f"entailment_threshold={RERANKER_ENTAILMENT_THRESHOLD}"
    )
else:
    print("[startup] Reranker disabled (USE_RERANKER=false) — using legacy cosine-only matching.")

if USE_LLM_FALLBACK:
    print(f"[startup] LLM fallback enabled — model={llm_classifier.MODEL_NAME}, effort={llm_classifier.EFFORT}")
else:
    print("[startup] LLM fallback disabled (USE_LLM_FALLBACK=false) — cache misses show the stub response.")


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Adaptive Viva System",
    description=(
        "Tree-structured adaptive viva for Binary Search. "
        "Embedding-based answer routing with pgvector."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Helper serialisers
# ─────────────────────────────────────────────────────────────────────────────

def serialise_question(q: Question, include_clusters: bool = False) -> dict:
    data = {
        "node_id": str(q.node_id),
        "question_text": q.question_text,
        "topic": q.topic,
        "depth": q.depth,
        "difficulty": q.difficulty,
        "is_root": q.is_root,
        "source": q.source,
        "status": q.status,
        "hit_count": q.hit_count,
        "created_by": q.created_by,
        "created_at": q.created_at.isoformat() if q.created_at else None,
        "last_used_at": q.last_used_at.isoformat() if q.last_used_at else None,
    }
    if include_clusters:
        data["clusters"] = [serialise_cluster(c) for c in q.clusters]
    return data


def serialise_cluster(c: AnswerCluster, include_embedding: bool = False) -> dict:
    data = {
        "cluster_id": str(c.cluster_id),
        "node_id": str(c.node_id),
        "label": c.label,
        "category": effective_category(c),
        "next_node_id": str(c.next_node_id) if c.next_node_id else None,
        "hit_count": c.hit_count,
        "source": c.source,
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "embedding_dimension": EMBEDDING_DIM,
        "embedding_preview": (
            [round(x, 4) for x in c.embedding[:8]] if c.embedding is not None else None
        ),
    }
    if include_embedding:
        data["embedding_full"] = list(c.embedding) if c.embedding is not None else None
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {
        "service": "Adaptive Viva System",
        "status": "running",
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_dim": EMBEDDING_DIM,
        "similarity_threshold": SIMILARITY_THRESHOLD,
        # Surfaced so a stale server process (e.g. .env edited but uvicorn never
        # restarted) is obvious at a glance instead of showing up as a confusing
        # routing mismatch on a live test.
        "reranker": {
            "enabled": USE_RERANKER,
            "model": reranker.MODEL_NAME,
            "floor": RERANKER_FLOOR,
            "margin": RERANKER_MARGIN,
            "entailment_threshold": RERANKER_ENTAILMENT_THRESHOLD,
        },
        "llm_fallback": {
            "enabled": USE_LLM_FALLBACK,
            "model": llm_classifier.MODEL_NAME if USE_LLM_FALLBACK else None,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Table Inspection Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/tables", tags=["Inspect"])
def list_tables():
    """List the tables available for inspection."""
    return {
        "available_tables": [
            {
                "name": "questions",
                "endpoint": "/tables/questions",
                "description": "One row per node in the question tree",
            },
            {
                "name": "answer_clusters",
                "endpoint": "/tables/answer_clusters",
                "description": "Up to 5 semantic routing clusters per question node",
            },
            {
                "name": "categories",
                "endpoint": "/tables/categories",
                "description": "Correct/partial/wrong classification for every cluster (backend/cluster_categories.py)",
            },
            {
                "name": "phrasings",
                "endpoint": "/tables/phrasings",
                "description": "All known phrasings per cluster — the primary representative_answer plus any alt_phrasings (backend/cluster_texts.py)",
            },
        ],
        "tree_view": "/tables/tree",
    }


@app.get("/tables/questions", tags=["Inspect"])
def get_all_questions(
    depth: Optional[int] = None,
    db: Session = Depends(get_db),
):
    """
    View all question nodes.
    Optional ?depth= filter to show only a specific tree level.
    """
    q_query = db.query(Question).order_by(Question.depth, Question.created_at)
    if depth is not None:
        q_query = q_query.filter(Question.depth == depth)
    questions = q_query.all()
    return {
        "total": len(questions),
        "questions": [serialise_question(q, include_clusters=False) for q in questions],
    }


@app.get("/tables/questions/{node_id}", tags=["Inspect"])
def get_question_detail(node_id: str, db: Session = Depends(get_db)):
    """View a single question with all its answer clusters (without full embeddings)."""
    try:
        uid = uuid.UUID(node_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid UUID format")

    q = db.query(Question).filter(Question.node_id == uid).first()
    if not q:
        raise HTTPException(status_code=404, detail="Question not found")

    result = serialise_question(q, include_clusters=True)

    # Enrich clusters with the next question text for readability
    for cluster_dict, cluster_obj in zip(result["clusters"], q.clusters):
        if cluster_obj.next_node_id:
            next_q = db.query(Question).filter(
                Question.node_id == cluster_obj.next_node_id
            ).first()
            if next_q:
                cluster_dict["next_question_preview"] = next_q.question_text[:120] + "..."
        else:
            cluster_dict["next_question_preview"] = "⛔ Leaf node — viva ends here"

    return result


@app.get("/tables/answer_clusters", tags=["Inspect"])
def get_all_clusters(
    node_id: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """
    View all answer clusters.
    Optional ?node_id= filter to show clusters for a specific question.
    Embeddings are shown as 8-element previews to keep the response readable.
    """
    query = db.query(AnswerCluster).order_by(AnswerCluster.node_id, AnswerCluster.created_at)
    if node_id:
        try:
            uid = uuid.UUID(node_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid UUID format")
        query = query.filter(AnswerCluster.node_id == uid)

    clusters = query.all()
    return {
        "total": len(clusters),
        "note": (
            "embedding_preview shows first 8 of 384 dimensions. "
            "Use /tables/questions/{id} for full cluster details per node."
        ),
        "clusters": [serialise_cluster(c) for c in clusters],
    }


@app.get("/tables/categories", tags=["Inspect"])
def get_all_categories(
    node_id: Optional[str] = None,
    category: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """
    View the correct/partial/wrong classification for every cluster
    (backend/cluster_categories.py — hand-assigned, not database-backed).
    Optional ?node_id= filter to one question, ?category= filter to one bucket.
    """
    query = db.query(AnswerCluster).order_by(AnswerCluster.node_id, AnswerCluster.created_at)
    if node_id:
        try:
            uid = uuid.UUID(node_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid UUID format")
        query = query.filter(AnswerCluster.node_id == uid)

    clusters = query.all()
    rows = [
        {
            "cluster_id": str(c.cluster_id),
            "node_id": str(c.node_id),
            "label": c.label,
            "category": effective_category(c),
        }
        for c in clusters
    ]
    if category:
        rows = [r for r in rows if r["category"] == category]

    summary = {"correct": 0, "partial": 0, "wrong": 0, "unknown": 0}
    for r in rows:
        summary[r["category"]] = summary.get(r["category"], 0) + 1

    return {
        "total": len(rows),
        "summary": summary,
        "note": (
            "Assigned by hand in backend/cluster_categories.py, keyed by cluster "
            "label — no database column. A cluster with no seed.py entry (e.g. a "
            "future LLM-generated one) falls back to category 'unknown'."
        ),
        "categories": rows,
    }


@app.get("/tables/phrasings", tags=["Inspect"])
def get_all_phrasings(
    node_id: Optional[str] = None,
    multi_only: bool = False,
    db: Session = Depends(get_db),
):
    """
    View every known phrasing per cluster — the primary representative_answer
    plus any alt_phrasings (backend/cluster_texts.py — not database-backed).
    Optional ?node_id= filter to one question, ?multi_only=true to show only
    clusters that actually have more than one phrasing on record.
    """
    query = db.query(AnswerCluster).order_by(AnswerCluster.node_id, AnswerCluster.created_at)
    if node_id:
        try:
            uid = uuid.UUID(node_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid UUID format")
        query = query.filter(AnswerCluster.node_id == uid)

    clusters = query.all()
    rows = []
    for c in clusters:
        phrasings = representative_answers_for(c.label, cluster_id=c.cluster_id, db=db)
        rows.append({
            "cluster_id": str(c.cluster_id),
            "node_id": str(c.node_id),
            "label": c.label,
            "phrasing_count": len(phrasings),
            "phrasings": phrasings,
        })
    if multi_only:
        rows = [r for r in rows if r["phrasing_count"] > 1]

    return {
        "total": len(rows),
        "clusters_with_extra_phrasings": sum(
            1 for c in clusters if len(representative_answers_for(c.label, cluster_id=c.cluster_id, db=db)) > 1
        ),
        "note": (
            "Phrasing 0 is always the seeded (or, for an llm_generated cluster, "
            "first-written) representative answer used to compute the cluster's "
            "embedding. Any additional entries are extra phrasings the cross-encoder "
            "also checks (see reranker.py's best_of_phrasings) — either hand-written "
            "alt_phrasings in seed.py, or ones learned at runtime and stored in the "
            "cluster_phrasings table by tree_writer.py (Phase B)."
        ),
        "phrasings": rows,
    }


@app.get("/tables/tree", tags=["Inspect"])
def get_tree_structure(db: Session = Depends(get_db)):
    """
    Returns the full tree as a nested structure for easy visualisation.
    Shows every node with its clusters and the question each cluster leads to.
    """
    all_questions = db.query(Question).order_by(Question.depth).all()
    all_clusters = db.query(AnswerCluster).all()

    # Build node lookup
    q_map = {str(q.node_id): q for q in all_questions}

    # Build cluster lookup by node_id
    cluster_map: dict[str, list[AnswerCluster]] = {}
    for c in all_clusters:
        key = str(c.node_id)
        cluster_map.setdefault(key, []).append(c)

    def build_node(q: Question) -> dict:
        clusters_out = []
        for c in cluster_map.get(str(q.node_id), []):
            next_text = None
            if c.next_node_id and str(c.next_node_id) in q_map:
                nq = q_map[str(c.next_node_id)]
                next_text = f"[depth {nq.depth}] {nq.question_text[:80]}..."
            clusters_out.append({
                "cluster_id": str(c.cluster_id),
                "label": c.label,
                "category": effective_category(c),
                "next_node_id": str(c.next_node_id) if c.next_node_id else None,
                "next_question_preview": next_text or "⛔ Leaf (end of viva)",
                "hit_count": c.hit_count,
            })
        return {
            "node_id": str(q.node_id),
            "depth": q.depth,
            "is_root": q.is_root,
            "difficulty": q.difficulty,
            "question_text": q.question_text,
            "clusters": clusters_out,
        }

    tree_by_depth: dict[int, list] = {}
    for q in all_questions:
        tree_by_depth.setdefault(q.depth, []).append(build_node(q))

    return {
        "topic": "binary_search",
        "total_nodes": len(all_questions),
        "total_clusters": len(all_clusters),
        "depth_summary": {
            str(depth): len(nodes) for depth, nodes in sorted(tree_by_depth.items())
        },
        "tree": {
            f"depth_{depth}": nodes
            for depth, nodes in sorted(tree_by_depth.items())
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Viva Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/viva/start", tags=["Viva"])
def start_viva(db: Session = Depends(get_db)):
    """
    Begin the viva. Returns the root question.
    Save the node_id — you will need it in /viva/answer.
    """
    root = db.query(Question).filter(Question.is_root == True).first()
    if not root:
        raise HTTPException(
            status_code=404,
            detail="No root question found. Run seed.py first."
        )
    return {
        "message": "🎓 Welcome to the Adaptive Viva on Binary Search!",
        "instructions": (
            "Answer the question below, then POST to /viva/answer with "
            "{'node_id': '<id>', 'answer': '<your answer text>'}"
        ),
        "current_node_id": str(root.node_id),
        "depth": root.depth,
        "difficulty": root.difficulty,
        "question": root.question_text,
        "num_clusters": len(root.clusters),
        "similarity_threshold": SIMILARITY_THRESHOLD,
    }


class AnswerRequest(BaseModel):
    node_id: str
    answer: str


@app.post("/viva/answer", tags=["Viva"])
def submit_answer(payload: AnswerRequest, db: Session = Depends(get_db)):
    """
    Submit a student answer for the current question node.

    Process:
    1. Embed the student's answer text.
    2. Compute cosine similarity with all cluster embeddings for this node.
    3. If the top score is below RERANKER_FLOOR, it's a cache miss — nothing is
       topically close enough to verify further.
    4. Otherwise, build a candidate set (top cosine match + any cluster within
       RERANKER_MARGIN of it, capped at 3) and score each against the student's
       answer with a local cross-encoder for entailment vs. contradiction — this
       is what catches an answer that wins on cosine similarity but internally
       contradicts the cluster it's closest to.
    5. Cache hit only if exactly one candidate shows confident entailment → route
       to next_node_id. Otherwise cache miss → LLM would be called (stubbed here).

    Set USE_RERANKER=false to skip steps 3-4 and fall back to the original
    single cosine-similarity-vs-threshold check.

    Returns full scoring details (including the reranker's reasoning) so you can
    inspect the matching decision.
    """
    # ── Validate node_id ────────────────────────────────────────────────────
    try:
        uid = uuid.UUID(payload.node_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid node_id UUID format")

    current_q = db.query(Question).filter(Question.node_id == uid).first()
    if not current_q:
        raise HTTPException(status_code=404, detail="Question node not found")

    clusters = current_q.clusters
    if not clusters:
        raise HTTPException(status_code=500, detail="No clusters found for this node")

    # ── Embed student answer ─────────────────────────────────────────────────
    # Collapse whitespace/newlines (e.g. from pasting word-wrapped text) before
    # embedding or scoring — a genuinely borderline answer can flip across the
    # reranker's decision boundary purely from line breaks that carry no meaning.
    # "your_answer" in the response below stays as the student actually typed it;
    # only the text fed to the models is normalised.
    answer_text = re.sub(r"\s+", " ", payload.answer).strip()
    answer_embedding = embed_text(answer_text)

    # ── Compute cosine similarities ──────────────────────────────────────────
    import numpy as np

    answer_vec = np.array(answer_embedding)

    scored_clusters = []
    for cluster in clusters:
        cluster_vec = np.array(list(cluster.embedding))
        # Both vectors are L2-normalised → dot product = cosine similarity
        cosine_sim = float(np.dot(answer_vec, cluster_vec))
        cosine_dist = 1.0 - cosine_sim
        scored_clusters.append({
            "cluster_id": str(cluster.cluster_id),
            "label": cluster.label,
            "category": effective_category(cluster),
            "cosine_similarity": round(cosine_sim, 6),
            "cosine_distance": round(cosine_dist, 6),
            "next_node_id": str(cluster.next_node_id) if cluster.next_node_id else None,
            "_cluster_obj": cluster,  # temporary, removed before JSON
        })

    # Sort by similarity descending
    scored_clusters.sort(key=lambda x: x["cosine_similarity"], reverse=True)

    # ── Two-stage match: cosine narrows candidates, cross-encoder decides ───────
    # Cosine similarity alone can't tell "the array must be sorted" apart from
    # "the array must be unordered" — they share almost all their vocabulary. The
    # cross-encoder is asked that question directly, on whichever candidate(s)
    # cosine can't already rule out.
    top_cosine_match = scored_clusters[0]
    top_score = top_cosine_match["cosine_similarity"]

    reranker_result = {
        "used": False,
        "reason": None,
        "candidate_cluster_ids": [],
        "config": {
            "floor": RERANKER_FLOOR,
            "margin": RERANKER_MARGIN,
            "entailment_threshold": RERANKER_ENTAILMENT_THRESHOLD,
            "model": reranker.MODEL_NAME,
        },
    }

    matched_cluster = None  # cluster actually used for routing, if any

    if not USE_RERANKER:
        reranker_result["reason"] = "disabled (USE_RERANKER=false) — using legacy cosine-only threshold"
        if top_score >= SIMILARITY_THRESHOLD:
            matched_cluster = top_cosine_match

    elif top_score < RERANKER_FLOOR:
        # Nothing is even topically close — no local model can rescue this, so
        # skip the cross-encoder call entirely and go straight to cache-miss.
        reranker_result["reason"] = (
            f"top cosine score {top_score:.3f} is below the relevance floor "
            f"{RERANKER_FLOOR} — nothing is topically close enough to verify"
        )

    else:
        # Candidate set: top-1 always, plus any cluster within RERANKER_MARGIN
        # of it, capped at RERANKER_MAX_CANDIDATES.
        #
        # This margin used to be 0.05 — safe when a cluster's only embedded
        # text was its single representative_answer. It stopped being safe
        # once clusters could carry multiple phrasings: the candidate set is
        # still built from cosine similarity against the ONE embedded
        # original text (alt_phrasings are never embedded — see the
        # conversation log), so a cluster whose original phrasing ranked just
        # outside a tight margin — but whose newly-learned alt_phrasing would
        # be a perfect match — could never reach the cross-encoder at all.
        #
        # The fix is NOT "check every cluster regardless of margin" — that was
        # tried and measured: leave-one-out accuracy dropped from 90.7% to
        # 72.0%, because letting cosine-distant clusters into the candidate
        # set lets unrelated clusters also clear the entailment bar, and the
        # decision rule below rejects any tie as ambiguous. A swept margin
        # sweep (see calibrate_reranker.py) showed 0.05-0.15 are all exactly
        # tied at 68/75 correct, zero wrong matches — so 0.15 (3x the
        # original headroom) is free reachability with no measured cost, while
        # 0.20+ starts trading accuracy away. RERANKER_MAX_CANDIDATES stays a
        # generous safety cap, not active pruning at this margin.
        candidates = [top_cosine_match]
        for sc in scored_clusters[1:]:
            if len(candidates) >= RERANKER_MAX_CANDIDATES:
                break
            if top_score - sc["cosine_similarity"] <= RERANKER_MARGIN:
                candidates.append(sc)

        confident = []
        for c in candidates:
            # Score against every known phrasing of this cluster (a hedge-style
            # example plus any confident-restatement alternates) and keep the
            # best match — a real answer only needs to agree with the cluster's
            # meaning in some register, not specifically the one that got embedded.
            phrasings = representative_answers_for(c["label"], cluster_id=c["cluster_id"], db=db)
            nli = reranker.best_of_phrasings(answer_text, phrasings)
            c["reranker_scores"] = nli
            # Deliberately not requiring entailment to outrank *neutral* too: a
            # genuinely partial-credit answer often reads as more "neutral" than
            # "entailment" to the model (it's compatible but doesn't fully restate
            # the cluster), while still clearly not contradicting it. Requiring
            # entailment > contradiction is what actually needs to hold.
            if nli["entailment"] >= RERANKER_ENTAILMENT_THRESHOLD and nli["entailment"] > nli["contradiction"]:
                confident.append(c)

        reranker_result["used"] = True
        reranker_result["candidate_cluster_ids"] = [c["cluster_id"] for c in candidates]

        if len(confident) == 1:
            matched_cluster = confident[0]
            reranker_result["reason"] = "exactly one candidate showed confident entailment"
        elif len(confident) > 1:
            reranker_result["reason"] = (
                f"ambiguous — {len(confident)} candidates all showed confident entailment"
            )
        else:
            reranker_result["reason"] = "no candidate showed confident entailment"

    cache_hit = matched_cluster is not None
    best = matched_cluster or top_cosine_match

    # ── Build response ───────────────────────────────────────────────────────
    response: dict = {
        "current_question": {
            "node_id": str(current_q.node_id),
            "depth": current_q.depth,
            "difficulty": current_q.difficulty,
            "question_text": current_q.question_text,
        },
        "your_answer": payload.answer,
        "embedding_info": {
            "model": EMBEDDING_MODEL_NAME,
            "dimension": EMBEDDING_DIM,
            "normalised": True,
            "note": "Cosine similarity = dot product of two normalised vectors",
        },
        "threshold_used": SIMILARITY_THRESHOLD,
        "all_cluster_scores": [
            {k: v for k, v in sc.items() if k != "_cluster_obj"}
            for sc in scored_clusters
        ],
        "best_match": {
            "cluster_id": best["cluster_id"],
            "label": best["label"],
            "category": best["category"],
            "cosine_similarity": best["cosine_similarity"],
            "cosine_distance": best["cosine_distance"],
        },
        "cache_hit": cache_hit,
        # Only set when the system actually committed to a cluster (cache_hit).
        # On a miss, "best_match.category" above is still the closest guess, but
        # not a confident classification — that's the whole point of a miss.
        "answer_category": best["category"] if cache_hit else None,
        "reranker": reranker_result,
    }

    if cache_hit:
        next_node_id = best["next_node_id"]
        if next_node_id:
            next_q = db.query(Question).filter(
                Question.node_id == uuid.UUID(next_node_id)
            ).first()
            if next_q:
                response["routing"] = "✅ CACHE HIT — routed via cluster match"
                response["next_question"] = {
                    "node_id": str(next_q.node_id),
                    "depth": next_q.depth,
                    "difficulty": next_q.difficulty,
                    "question_text": next_q.question_text,
                    "instruction": (
                        "Answer this question and POST to /viva/answer "
                        "with this new node_id"
                    ),
                }
            else:
                response["routing"] = "✅ CACHE HIT — next node ID found but not in DB"
                response["next_question"] = None
        else:
            response["routing"] = "🏁 LEAF NODE — viva complete for this branch"
            response["next_question"] = None
            response["viva_complete"] = True
    elif USE_LLM_FALLBACK:
        # Number the distinct next questions this node's clusters already lead
        # to. If the LLM decides the answer is genuinely new, it picks one of
        # these by number (or none, to end the viva) — a new cluster reuses an
        # existing follow-up rather than needing a newly-written question.
        option_by_node: dict[str, str] = {}
        next_options: list[dict] = []
        for sc in scored_clusters:
            nid = sc["next_node_id"]
            if not nid or nid in option_by_node:
                continue
            nq = db.query(Question).filter(Question.node_id == uuid.UUID(nid)).first()
            if not nq:
                continue
            option_by_node[nid] = str(len(next_options) + 1)
            next_options.append({"option": option_by_node[nid], "node_id": nid, "question_text": nq.question_text})

        try:
            classification = llm_classifier.classify_answer(
                topic=current_q.topic,
                question_text=current_q.question_text,
                clusters=[
                    {
                        "label": sc["label"],
                        "category": sc["category"],
                        "representative_answer": representative_answer_for(sc["label"]),
                        "next_option": option_by_node.get(sc["next_node_id"]),
                    }
                    for sc in scored_clusters
                ],
                student_answer=answer_text,
                next_options=next_options,
            )
        except Exception as e:
            # Never let a real API failure (missing key, rate limit, network) take
            # the whole request down — fall back to the stub behaviour and surface
            # the failure for debugging instead of crashing the viva.
            response["routing"] = (
                f"❌ CACHE MISS — {reranker_result['reason']}. "
                "LLM classification was attempted but failed — see llm_error."
            )
            response["llm_error"] = f"{type(e).__name__}: {e}"
            response["next_question"] = None
        else:
            response["answer_category"] = classification.category
            response["llm_classification"] = {
                "model": llm_classifier.MODEL_NAME,
                "category": classification.category,
                "matches_existing_cluster": classification.matches_existing_cluster,
                "matched_cluster_label": classification.matched_cluster_label or None,
                "canonical_phrasing": classification.canonical_phrasing or None,
                "new_cluster_label": classification.new_cluster_label or None,
                "new_cluster_representative_answer": classification.new_cluster_representative_answer or None,
                "feedback_to_student": classification.feedback_to_student,
                "reasoning": classification.reasoning,
            }

            matched_cluster = None
            chosen_next = None  # only for a genuinely new answer
            if classification.matches_existing_cluster:
                matched_cluster = next(
                    (sc for sc in scored_clusters if sc["label"] == classification.matched_cluster_label),
                    None,
                )
            else:
                chosen_next = next(
                    (o for o in next_options if o["option"] == classification.next_question_option.strip()),
                    None,
                )
                response["llm_classification"]["next_question_choice"] = {
                    "option": classification.next_question_option or None,
                    "node_id": chosen_next["node_id"] if chosen_next else None,
                    "question_text": chosen_next["question_text"] if chosen_next else None,
                    "reason": classification.next_question_reason,
                    "options_offered": next_options,
                }

            # Phase B: write the decision back so the next student who phrases
            # this the same way is recognised without another LLM call. Wrapped
            # separately from the classification try/except above — a write
            # failure shouldn't hide a classification that already succeeded.
            write_result = {"action": "skipped_writeback_disabled"}
            if USE_LLM_WRITEBACK:
                try:
                    write_result = tree_writer.apply_classification(
                        db=db,
                        node_id=str(current_q.node_id),
                        classification=classification,
                        matched_cluster_id=matched_cluster["cluster_id"] if matched_cluster else None,
                        next_node_id=chosen_next["node_id"] if chosen_next else None,
                    )
                except Exception as e:
                    write_result = {"action": "write_failed", "error": f"{type(e).__name__}: {e}"}
            response["llm_classification"]["write_back"] = write_result

            if matched_cluster is not None:
                response["cache_hit"] = True
                next_node_id = matched_cluster["next_node_id"]
                if next_node_id:
                    next_q = db.query(Question).filter(
                        Question.node_id == uuid.UUID(next_node_id)
                    ).first()
                    if next_q:
                        response["routing"] = "✅ LLM CONFIRMED MATCH — routed via existing cluster, new phrasing"
                        response["next_question"] = {
                            "node_id": str(next_q.node_id),
                            "depth": next_q.depth,
                            "difficulty": next_q.difficulty,
                            "question_text": next_q.question_text,
                            "instruction": (
                                "Answer this question and POST to /viva/answer "
                                "with this new node_id"
                            ),
                        }
                    else:
                        response["routing"] = "✅ LLM CONFIRMED MATCH — next node ID found but not in DB"
                        response["next_question"] = None
                else:
                    response["routing"] = "🏁 LLM CONFIRMED MATCH — leaf node, viva complete for this branch"
                    response["next_question"] = None
                    response["viva_complete"] = True
            elif not classification.matches_existing_cluster and chosen_next:
                # Genuinely new answer, routed to the existing next question the
                # LLM picked. Routed even if the write-back was off or failed —
                # the student can still continue; only the learning is lost.
                saved = write_result.get("action") == "created_cluster"
                response["routing"] = (
                    "➡️ NEW UNDERSTANDING "
                    + ("RECORDED — a new saved answer was created" if saved else f"(not saved: {write_result['action']})")
                    + f"; routed to existing next question, option {chosen_next['option']}"
                )
                next_q = db.query(Question).filter(Question.node_id == uuid.UUID(chosen_next["node_id"])).first()
                response["next_question"] = {
                    "node_id": str(next_q.node_id),
                    "depth": next_q.depth,
                    "difficulty": next_q.difficulty,
                    "question_text": next_q.question_text,
                    "instruction": (
                        "Answer this question and POST to /viva/answer "
                        "with this new node_id"
                    ),
                }
            elif write_result.get("action") == "created_cluster":
                # A brand-new cluster now exists, but the LLM picked no next
                # question for it (or there were none to pick from) — an
                # ending point, the same as any other leaf.
                response["routing"] = (
                    "🏁 NEW UNDERSTANDING RECORDED — a new saved answer was created; "
                    "no suitable next question, viva complete for this branch"
                )
                response["next_question"] = None
                response["viva_complete"] = True
            else:
                # Either write-back is off, the write failed, or the LLM named a
                # cluster label that doesn't actually exist here — classified,
                # but nothing to route to.
                if classification.matches_existing_cluster:
                    response["llm_classification"]["reasoning"] += (
                        " [Note: matched_cluster_label did not match any cluster at "
                        "this node — treated as unresolved.]"
                    )
                response["routing"] = (
                    "🆕 LLM: NEW UNDERSTANDING-STATE — no existing cluster fits "
                    f"({write_result['action']})"
                )
                response["next_question"] = None
    else:
        response["routing"] = (
            f"❌ CACHE MISS — {reranker_result['reason']}. "
            "In the full system, an LLM call would be made here to classify "
            "the answer and generate a targeted follow-up question."
        )
        response["llm_stub"] = {
            "would_send_to_llm": True,
            "prompt_preview": (
                f"Question: \"{current_q.question_text}\" | "
                f"Existing cluster labels: {[c['label'] for c in scored_clusters]} | "
                f"Student answer: \"{payload.answer}\""
            ),
            "expected_llm_output": {
                "matches_existing_cluster": False,
                "new_cluster_label": "<LLM would generate this>",
                "next_question_text": "<LLM would generate this>",
                "confidence": "<LLM would generate this>",
            },
        }
        response["next_question"] = None

    # Remove internal objects before returning
    return response


# ─────────────────────────────────────────────────────────────────────────────
# Test Answers Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/viva/test-answers", tags=["Viva"])
def get_test_answers(db: Session = Depends(get_db)):
    """
    Returns 6 sample answers for the ROOT question to test traversal:
      - 1 fully correct answer     → expect match with cluster 1 (high similarity)
      - 2 partially correct answers → expect match with clusters 2–3 (medium similarity)
      - 3 wrong answers             → expect match with clusters 4–5 (low similarity)

    Use the answer text with POST /viva/answer to verify embeddings work.
    """
    root = db.query(Question).filter(Question.is_root == True).first()
    if not root:
        raise HTTPException(status_code=404, detail="Run seed.py first")

    return {
        "instructions": (
            "Copy any answer below and POST it to /viva/answer with the root node_id. "
            "Watch the cosine_similarity scores and routing to verify the tree traversal."
        ),
        "root_node_id": str(root.node_id),
        "root_question": root.question_text,
        "test_answers": [
            # ── 1 Fully Correct ─────────────────────────────────────────────
            {
                "category": "✅ CORRECT (Expected: Cluster 1 — high similarity ~0.85+)",
                "expected_cluster": "Correctly explains sorted prerequisite + halving mechanism",
                "expected_next_depth": 1,
                "answer": (
                    "Binary search is an efficient algorithm that works on sorted arrays. "
                    "The core idea is to compare the target value with the middle element of the array. "
                    "If they match, we found it. If the target is smaller, we discard the right half "
                    "and search the left half only. If larger, we search the right half. "
                    "We keep halving the search space until the element is found or the space is empty. "
                    "The critical prerequisite is that the data must be sorted — "
                    "without that, we cannot safely discard half the array after each comparison."
                ),
            },

            # ── 2 Partially Correct ─────────────────────────────────────────
            {
                "category": "🟡 PARTIAL 1 (Expected: Cluster 2 — medium similarity, missing sorted precondition)",
                "expected_cluster": "Explains halving correctly but omits the sorted precondition",
                "expected_next_depth": 1,
                "answer": (
                    "Binary search works by splitting the array in half each time. "
                    "You compare the target with the middle element. "
                    "If smaller, look at the left half. If larger, look at the right half. "
                    "Keep repeating until you find the element. It is much faster than checking every element."
                ),
            },
            {
                "category": "🟡 PARTIAL 2 (Expected: Cluster 3 — medium similarity, procedural only, no efficiency insight)",
                "expected_cluster": "Describes steps mechanically with no insight into efficiency",
                "expected_next_depth": 1,
                "answer": (
                    "Binary search starts at the middle index of the array. "
                    "You check if that element is the one you need. "
                    "If not, you go either left or right based on whether the element is smaller or bigger. "
                    "Then you repeat with the new middle position until you find it."
                ),
            },

            # ── 3 Completely Wrong ──────────────────────────────────────────
            {
                "category": "❌ WRONG 1 (Expected: Cluster 4 — low similarity, misconception: hash table)",
                "expected_cluster": "Confuses binary search with linear search, hash table, or binary tree",
                "expected_next_depth": 1,
                "answer": (
                    "Binary search is basically the same as a hash lookup. "
                    "You compute a hash of the element to find out which bucket it is in, "
                    "then you go directly to that bucket. "
                    "It is O(1) because you compute the position mathematically without scanning."
                ),
            },
            {
                "category": "❌ WRONG 2 (Expected: Cluster 5 — low similarity, vague/no knowledge)",
                "expected_cluster": "Vague or no knowledge — no understanding demonstrated",
                "expected_next_depth": 1,
                "answer": (
                    "Binary search is a way to find things. I think it checks some elements "
                    "and returns the answer. I am not sure how it works exactly "
                    "but it is used in programming to search."
                ),
            },
            {
                "category": "❌ WRONG 3 (Expected: Cache miss — below threshold, LLM would be called)",
                "expected_cluster": "None — this answer is semantically distant from all clusters",
                "expected_next_depth": "N/A — LLM fallback",
                "answer": (
                    "I think binary search is related to binary numbers and base-2 arithmetic. "
                    "You convert the target to binary and then use bit operations to find its position "
                    "in the array by matching binary representations."
                ),
            },
        ],
    }
