"""
tree_writer.py — Phase B: persisting what the LLM fallback (llm_classifier.py)
decides, so the tree actually learns from real answers instead of re-deriving
the same conclusion every time a similar answer comes in.

llm_classifier.py only classifies and answers the current student — nothing it
returns is saved anywhere on its own. This module is what turns that decision
into something future students benefit from:

  - "matches an existing cluster, just worded differently" -> a clean, reusable
    restatement is stored in the cluster_phrasings table, so the next student
    who phrases it the same way is recognised by the ordinary two-stage match,
    with no LLM call needed at all.

  - "genuinely new understanding" -> a brand-new cluster is created (embedded
    the normal way, same as every seeded cluster). Its next_node_id is the
    existing next question the LLM picked for it from the ones this node's
    clusters already lead to, or NULL — an ending point, same as any other
    leaf — if it picked none. No new question is ever written here.

Adding a phrasing is skipped if the new text is a near-duplicate of something
already on file for that cluster, so a string of similarly-worded misses
doesn't just pile up redundant phrasings. (Creating a cluster has no such
check yet.)
"""

import uuid

from sqlalchemy.orm import Session

from models import AnswerCluster, ClusterPhrasing
from embedder import embed_one as embed_text
from cluster_texts import representative_answers_for
from llm_classifier import AnswerClassification
import reranker

# Two phrasings are treated as "the same wording, don't bother storing it
# again" when they entail each other above this bar. High on purpose — this
# is a duplicate check, not the confidence-match check in main.py, so it
# should only skip genuinely near-identical text, not merely related text.
DUPLICATE_ENTAILMENT_THRESHOLD = 0.85


def _is_duplicate_phrasing(new_text: str, existing_phrasings: list[str]) -> bool:
    if not existing_phrasings:
        return False
    scores = reranker.score_pairs([(new_text, p) for p in existing_phrasings])
    return any(s["entailment"] >= DUPLICATE_ENTAILMENT_THRESHOLD for s in scores)


def add_phrasing(db: Session, cluster_id: str, phrasing_text: str) -> dict:
    """Store a new wording for an existing cluster, unless it's a near-duplicate
    of one already on file (seed.py's phrasings or an earlier learned one)."""
    existing = representative_answers_for(
        _label_for(db, cluster_id), cluster_id=cluster_id, db=db
    )
    if _is_duplicate_phrasing(phrasing_text, existing):
        return {"action": "skipped_duplicate_phrasing", "cluster_id": str(cluster_id)}

    row = ClusterPhrasing(
        cluster_id=uuid.UUID(str(cluster_id)),
        phrasing_text=phrasing_text,
        source="llm_generated",
    )
    db.add(row)
    db.commit()
    return {"action": "added_phrasing", "cluster_id": str(cluster_id), "phrasing_id": str(row.phrasing_id)}


def create_new_cluster(
    db: Session,
    node_id: str,
    label: str,
    representative_answer: str,
    category: str,
    next_node_id: str | None = None,
) -> dict:
    """
    Create a brand-new cluster at this question node. next_node_id is the
    existing question the LLM routed it to (already resolved and validated by
    main.py), or None to make it an ending point so the viva finishes cleanly.
    """
    embedding = embed_text(representative_answer)
    cluster = AnswerCluster(
        node_id=uuid.UUID(str(node_id)),
        label=label,
        embedding=embedding,
        next_node_id=uuid.UUID(str(next_node_id)) if next_node_id else None,
        category=category,
        source="llm_generated",
    )
    db.add(cluster)
    db.commit()
    db.refresh(cluster)
    return {"action": "created_cluster", "cluster_id": str(cluster.cluster_id)}


def apply_classification(
    db: Session,
    node_id: str,
    classification: AnswerClassification,
    matched_cluster_id: str | None,
    next_node_id: str | None = None,
) -> dict:
    """
    The single entry point main.py calls after getting a classification back
    from llm_classifier.py. Returns a small dict describing what was written
    (or why nothing was), safe to put straight into the API response.
    """
    if classification.matches_existing_cluster:
        if not matched_cluster_id:
            # The LLM named a cluster label that doesn't actually exist at this
            # node — nothing safe to attach a phrasing to.
            return {"action": "skipped_unresolved_label"}
        return add_phrasing(db, matched_cluster_id, classification.canonical_phrasing)

    return create_new_cluster(
        db,
        node_id,
        classification.new_cluster_label,
        classification.new_cluster_representative_answer,
        classification.category,
        next_node_id=next_node_id,
    )


def _label_for(db: Session, cluster_id: str) -> str:
    cluster = db.query(AnswerCluster).filter(AnswerCluster.cluster_id == uuid.UUID(str(cluster_id))).first()
    return cluster.label if cluster else ""
