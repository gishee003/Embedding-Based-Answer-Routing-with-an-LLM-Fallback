"""
cluster_texts.py — Maps an answer-cluster's label to its representative-answer text(s).

The `answer_clusters` table stores a short descriptive `label` (e.g. "Explains halving
correctly but omits or misunderstands the sorted precondition") plus that cluster's
embedding, but not the longer first-person representative_answer text that embedding
was computed from — that text only exists as data inside seed.py's TREE dict. The
cross-encoder needs the actual representative-answer text (not the label) to score
entailment against a student's answer, so this module builds a lookup from seed.py's
existing data instead of adding a database column.

Some clusters also carry `alt_phrasings` in seed.py: the SAME misconception or
understanding, restated in a different sentence structure (e.g. a hedgy "X, or Y, or
Z" list vs. a confident single-claim restatement). Cosine similarity only ever
compares against the one embedded representative_answer (changing that would need a
re-embed + DB write), but the cross-encoder can cheaply check a student's answer
against every known phrasing and keep the best result — that's what closes the gap
where a real answer restates a cluster correctly but in a different register than its
one canonical example.

Importing seed.py only reads its module-level TREE dict here — it does not touch the
database (seed_database() only runs when seed.py is executed directly).
"""

from seed import TREE

LABEL_TO_PHRASINGS: dict[str, list[str]] = {
    cluster["label"]: [cluster["representative_answer"], *cluster.get("alt_phrasings", [])]
    for node in TREE.values()
    for cluster in node["clusters"]
}

LABEL_TO_REPRESENTATIVE_ANSWER: dict[str, str] = {
    label: phrasings[0] for label, phrasings in LABEL_TO_PHRASINGS.items()
}


def representative_answer_for(label: str) -> str:
    """
    Look up the primary representative-answer text a cluster's embedding was built
    from (used for anything that only wants one canonical text, e.g. display).

    Falls back to the label itself for clusters that didn't come from seed.py (e.g. a
    future LLM-generated cluster written to answer_clusters at viva time) so callers
    degrade gracefully instead of raising a KeyError.
    """
    return LABEL_TO_REPRESENTATIVE_ANSWER.get(label, label)


def representative_answers_for(label: str, cluster_id=None, db=None) -> list[str]:
    """
    Look up ALL known phrasings for a cluster (its primary representative_answer,
    any seed.py alt_phrasings, and — Phase B — any phrasings learned at runtime and
    stored in the cluster_phrasings table) — this is what the reranker should score
    against, since a student's answer only needs to match the cluster's meaning in
    *some* register, not specifically the one register that happened to get embedded.

    Pass cluster_id and db to also include Phase B's learned phrasings; omit both to
    get seed.py's phrasings only (e.g. calibrate_reranker.py, which runs offline with
    no database). Falls back to [label] for a cluster with no seed.py entry, same
    reasoning as representative_answer_for().
    """
    phrasings = list(LABEL_TO_PHRASINGS.get(label, [label]))
    if cluster_id is not None and db is not None:
        from models import ClusterPhrasing  # imported lazily to avoid a DB import
        import uuid                          # for every caller of this module

        learned = (
            db.query(ClusterPhrasing)
            .filter(ClusterPhrasing.cluster_id == uuid.UUID(str(cluster_id)))
            .all()
        )
        phrasings.extend(p.phrasing_text for p in learned)
    return phrasings
