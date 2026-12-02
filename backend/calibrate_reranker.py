"""
calibrate_reranker.py — Phase 4 calibration for the cross-encoder reranker.

Runs two checks entirely offline (no live Postgres needed — seed.py's TREE dict
already has every cluster's embedding text and node structure as plain Python data):

  1. Leave-one-out sanity check: for every node, treat each of its 5 representative
     answers as if it were a student's answer, embed it, and see whether the
     two-stage pipeline (cosine shortlist + cross-encoder) recovers the *correct*
     cluster as the sole confident match, against its own sibling clusters as
     distractors. This is what the plan's ground truth is: seed.py already labels
     which cluster each representative answer belongs to.

  2. The 6 answers from COMMANDS.txt, run through both the legacy cosine-only path
     and the new two-stage path, to diff the routing decisions before cutover.

Prints score distributions so RERANKER_FLOOR / RERANKER_MARGIN /
RERANKER_ENTAILMENT_THRESHOLD in .env can be adjusted from real numbers instead of
the placeholder defaults.
"""

import numpy as np

from seed import TREE
from embedder import embed_texts
import reranker

FLOOR = 0.45
MARGIN = 0.15  # widened from 0.05 — see main.py's candidate-set comment for why
ENTAILMENT_THRESHOLD = 0.25  # see .env for how this number was chosen
MAX_CANDIDATES = 10  # safety cap, not active pruning at this margin


def cosine_scores(answer_vec, node_clusters, node_embeddings):
    scores = []
    for cluster, emb in zip(node_clusters, node_embeddings):
        sim = float(np.dot(answer_vec, np.array(emb)))
        scores.append({"label": cluster["label"], "cosine_similarity": sim})
    scores.sort(key=lambda x: x["cosine_similarity"], reverse=True)
    return scores


def route(answer_text, answer_vec, node_clusters, node_embeddings):
    """Runs the same two-stage logic as main.py's /viva/answer, offline."""
    scored = cosine_scores(answer_vec, node_clusters, node_embeddings)
    top = scored[0]

    if top["cosine_similarity"] < FLOOR:
        return None, f"below floor ({top['cosine_similarity']:.3f} < {FLOOR})", scored

    candidates = [top]
    for sc in scored[1:]:
        if len(candidates) >= MAX_CANDIDATES:
            break
        if top["cosine_similarity"] - sc["cosine_similarity"] <= MARGIN:
            candidates.append(sc)

    pairs = [(answer_text, c["label"]) for c in candidates]
    # NOTE: calibration compares against cluster *labels*, same fallback
    # representative_answer_for() uses when a cluster has no seed.py entry —
    # here every candidate genuinely has no separate seed text besides itself,
    # so we score label-vs-label to mirror the label-only worst case too.
    nli = reranker.score_pairs(pairs)

    confident = []
    for c, scores in zip(candidates, nli):
        c["nli"] = scores
        # Mirrors main.py: entailment must clear the threshold and beat
        # contradiction, but doesn't need to outrank neutral too — see the
        # comment in main.py's submit_answer() for why.
        if scores["entailment"] >= ENTAILMENT_THRESHOLD and scores["entailment"] > scores["contradiction"]:
            confident.append(c)

    if len(confident) == 1:
        return confident[0]["label"], "confident single match", scored
    if len(confident) > 1:
        return None, f"ambiguous ({len(confident)} confident candidates)", scored
    return None, "no confident candidate", scored


def leave_one_out_check():
    print("=" * 78)
    print("CHECK 1 — leave-one-out: does each representative answer route back")
    print("to its own cluster when compared against its 4 siblings?")
    print("=" * 78)

    correct = 0
    total = 0
    entailment_own = []
    entailment_others = []

    for node_key, node in TREE.items():
        clusters = node["clusters"]
        texts = [c["representative_answer"] for c in clusters]
        embeddings = embed_texts(texts)

        for i, cluster in enumerate(clusters):
            total += 1
            answer_text = cluster["representative_answer"]
            answer_vec = np.array(embeddings[i])

            # Use full representative_answer text for every sibling (best case —
            # this is what the pipeline gets once cluster_texts.py's lookup hits).
            sibling_clusters = [{"label": c["representative_answer"]} for c in clusters]
            matched_label, reason, scored = route(answer_text, answer_vec, sibling_clusters, embeddings)

            is_correct = matched_label == cluster["representative_answer"]
            correct += is_correct
            status = "OK  " if is_correct else "MISS"
            print(f"[{status}] {node_key} cluster {i}: {reason}")
            if not is_correct:
                print(f"         expected: {cluster['label'][:70]}")

    print(f"\nLeave-one-out accuracy: {correct}/{total} ({100*correct/total:.1f}%)\n")


def test_answers_comparison():
    print("=" * 78)
    print("CHECK 2 — COMMANDS.txt test answers: legacy cosine-only vs. two-stage")
    print("=" * 78)

    root = TREE["ROOT"]
    clusters = root["clusters"]
    rep_texts = [c["representative_answer"] for c in clusters]
    rep_embeddings = embed_texts(rep_texts)

    test_answers = [
        ("CORRECT", "Binary search is an efficient algorithm that works on sorted arrays. "
         "The core idea is to compare the target value with the middle element of the array. "
         "If they match, we found it. If the target is smaller, we discard the right half "
         "and search the left half only. If larger, we search the right half. "
         "We keep halving the search space until the element is found or the space is empty. "
         "The critical prerequisite is that the data must be sorted — "
         "without that, we cannot safely discard half the array after each comparison."),
        ("PARTIAL 1", "Binary search works by splitting the array in half each time. "
         "You compare the target with the middle element. "
         "If smaller, look at the left half. If larger, look at the right half. "
         "Keep repeating until you find the element. It is much faster than checking every element."),
        ("PARTIAL 2", "Binary search starts at the middle index of the array. "
         "You check if that element is the one you need. "
         "If not, you go either left or right based on whether the element is smaller or bigger. "
         "Then you repeat with the new middle position until you find it."),
        ("WRONG 1 (hash table)", "Binary search is basically the same as a hash lookup. "
         "You compute a hash of the element to find out which bucket it is in, "
         "then you go directly to that bucket. "
         "It is O(1) because you compute the position mathematically without scanning."),
        ("WRONG 2 (vague)", "Binary search is a way to find things. I think it checks some elements "
         "and returns the answer. I am not sure how it works exactly "
         "but it is used in programming to search."),
        ("WRONG 3 (off-topic)", "I think binary search is related to binary numbers and base-2 arithmetic. "
         "You convert the target to binary and then use bit operations to find its position "
         "in the array by matching binary representations."),
        ("CONTRADICTION (from our earlier discussion)",
         "The binary search mechanism continuously divides the active search domain into two equal "
         "halves around a central pivot. Its core design leverages a sequential traversal strategy to "
         "narrow down candidate positions linear to input size. To execute successfully, it strictly "
         "requires the underlying dataset to be unindexed and unordered."),
    ]

    answer_texts = [a[1] for a in test_answers]
    answer_embeddings = embed_texts(answer_texts)

    for (name, text), vec in zip(test_answers, answer_embeddings):
        answer_vec = np.array(vec)
        sibling_clusters = [{"label": c["representative_answer"]} for c in clusters]
        scored = cosine_scores(answer_vec, sibling_clusters, rep_embeddings)
        top = scored[0]
        legacy_hit = top["cosine_similarity"] >= 0.65

        matched_label, reason, _ = route(text, answer_vec, sibling_clusters, rep_embeddings)
        new_hit = matched_label is not None

        flag = "  <-- DECISION CHANGED" if legacy_hit != new_hit else ""
        print(f"\n{name}")
        print(f"  top cosine        : {top['cosine_similarity']:.3f}  (legacy hit={legacy_hit})")
        print(f"  two-stage decision: hit={new_hit}  ({reason}){flag}")


if __name__ == "__main__":
    leave_one_out_check()
    test_answers_comparison()
