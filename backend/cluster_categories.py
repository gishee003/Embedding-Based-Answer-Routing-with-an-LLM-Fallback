"""
cluster_categories.py — Classifies each answer-cluster label as correct/partial/wrong.

seed.py's own docstring describes the intended design for every node's 5 clusters:
  Cluster 1 -> Full correct understanding
  Cluster 2 -> Correct mechanism, missing a key prerequisite/insight
  Cluster 3 -> Procedural/superficial (knows HOW, not WHY)
  Cluster 4 -> Specific misconception (wrong mental model)
  Cluster 5 -> No knowledge / completely off-track

That template maps directly to three grading buckets: cluster 1 is "correct", clusters
2-3 are "partial" (on the right track but incomplete), clusters 4-5 are "wrong" (a
genuine misconception or no understanding). In practice the clusters within a node
aren't always authored in that exact 1-2-3-4-5 order (e.g. NODE_B's cluster 4 is a
misconception but its cluster 5 is a solid partial answer), so this file classifies
each of the 75 clusters individually by what its representative_answer actually says,
rather than assuming position tells you the category.

This is a separate lookup (keyed by label, same pattern as cluster_texts.py) instead
of a new column on answer_clusters, so no database migration is needed.

One node, NODE_G, only has 1 correct + 1 partial + 3 wrong instead of the usual
1 correct + 2 partial + 2 wrong split — spotting the mid=(low+high)/2 overflow bug is
close to a yes/no question, so it has less room for partial-credit answers than the
more open-ended conceptual questions elsewhere in the tree.
"""

LABEL_TO_CATEGORY: dict[str, str] = {
    # ── ROOT ─────────────────────────────────────────────────────────────────
    "Correctly explains sorted prerequisite + halving mechanism": "correct",
    "Explains halving correctly but omits or misunderstands the sorted precondition": "partial",
    "Describes steps mechanically with no insight into efficiency": "partial",
    "Confuses binary search with linear search, hash table, or binary tree": "wrong",
    "Vague or no knowledge — no understanding demonstrated": "wrong",

    # ── NODE_B ───────────────────────────────────────────────────────────────
    "Correctly derives O(log n) with mathematical reasoning": "correct",
    "States O(log n) correctly but cannot formally derive it": "partial",
    "States wrong time complexity (O(n), O(n²), O(1), etc.)": "wrong",
    "Confuses best-case O(1) with average or worst-case complexity": "wrong",
    "Understands halving intuitively but does not connect to logarithms": "partial",

    # ── NODE_C ───────────────────────────────────────────────────────────────
    "Correctly explains why sorting is needed with a concrete example": "correct",
    "Correctly explains why sorting is needed but without a concrete example": "partial",
    "Knows it breaks but cannot explain the mechanism": "partial",
    "Incorrectly believes binary search still works on unsorted arrays": "wrong",
    "Cannot explain the precondition at all": "wrong",

    # ── NODE_D ───────────────────────────────────────────────────────────────
    "Correctly arrives at 10 comparisons with clear logarithmic reasoning": "correct",
    "States 10 comparisons correctly but without explaining the logarithmic logic": "partial",
    "Applies correct halving approach but miscounts the steps": "partial",
    "Confuses with linear search and says 1024 comparisons worst case": "wrong",
    "Random guess with no logical approach": "wrong",

    # ── NODE_E ───────────────────────────────────────────────────────────────
    "Identifies range queries and sorted-order operations as key advantages": "correct",
    "Identifies memory efficiency as the main advantage": "partial",
    "Gives one valid reason but misses the primary use case of range queries": "partial",
    "Still cannot distinguish binary search from hash table": "wrong",
    "Cannot identify any scenario that would prefer binary search": "wrong",

    # ── NODE_F ───────────────────────────────────────────────────────────────
    "Discovers binary search strategy independently on a concrete example": "correct",
    "Intuitively halves the array but does not formalize the comparison logic": "partial",
    "Describes linear search despite being asked for a smarter approach": "wrong",
    "Attempts to estimate position but cannot formalise the approach": "partial",
    "Cannot suggest any approach even with a concrete sorted example": "wrong",

    # ── NODE_G (only 1 partial / 3 wrong — see module docstring) ──────────────
    "Correctly identifies integer overflow bug and provides the fix": "correct",
    "Mentions integer truncation / rounding but misses overflow": "partial",
    "Does not see any bug, thinks the formula is perfectly correct": "wrong",
    "Identifies an incorrect or unrelated issue": "wrong",
    "Cannot identify any issue with the formula": "wrong",

    # ── NODE_H ───────────────────────────────────────────────────────────────
    "Correctly states O(1) iterative and O(log n) recursive with call-stack explanation": "correct",
    "Knows iterative is O(1) but wrong about recursive space complexity": "partial",
    "Believes both implementations have identical space complexity": "wrong",
    "Understands recursive stack overhead but wrong about iterative": "partial",
    "Cannot explain space complexity for either implementation": "wrong",

    # ── NODE_I ───────────────────────────────────────────────────────────────
    "Discovers the logarithmic pattern and names it correctly": "correct",
    "Sees the doubling pattern clearly but does not connect it to logarithm notation": "partial",
    "Counts steps correctly for given examples but cannot generalise the pattern": "partial",
    "Miscounts the steps even in the concrete example": "wrong",
    "Does not understand why the problem size halves each step": "wrong",

    # ── NODE_J ───────────────────────────────────────────────────────────────
    "Correctly handles both empty array and element-not-found termination": "correct",
    "Handles one edge case correctly but misses or fumbles the other": "partial",
    "Vaguely aware of edge cases but cannot describe the implementation": "partial",
    "Ignores edge cases, assumes element is always present": "wrong",
    "Unaware of edge cases entirely": "wrong",

    # ── NODE_K ───────────────────────────────────────────────────────────────
    "Correctly identifies worst-case scenario and step count": "correct",
    "Identifies a correct worst-case scenario but miscounts the steps": "partial",
    "Understands the trace but cannot generalise to worst case": "partial",
    "Still thinks linearly — says all 8 elements in worst case": "wrong",
    "Cannot determine worst case even after seeing the worked trace": "wrong",

    # ── NODE_P ───────────────────────────────────────────────────────────────
    "Names two correct D&C algorithms with accurate explanations": "correct",
    "Names one correct D&C algorithm but not a valid second": "partial",
    "Names only non-D&C algorithms as examples": "wrong",
    "Names correct algorithms but misexplains how divide-and-conquer applies": "partial",
    "Cannot name any divide-and-conquer algorithms": "wrong",

    # ── NODE_Q ───────────────────────────────────────────────────────────────
    "Writes correct iterative pseudocode with proper termination and not-found return": "correct",
    "Correct logic but off-by-one errors in the boundary conditions": "partial",
    "Implementation could cause an infinite loop for certain inputs": "wrong",
    "Describes the logic in words without writing actual pseudocode": "partial",
    "Cannot write pseudocode or describe the implementation": "wrong",

    # ── NODE_R ───────────────────────────────────────────────────────────────
    "Clear and intuitive explanation connecting logarithmic growth to halving": "correct",
    "Correct but explanation uses too much technical jargon": "partial",
    "Gets the efficiency part right but does not explain what logarithm means": "partial",
    "Incorrect interpretation of O(log n)": "wrong",
    "Cannot explain O(log n) in plain English": "wrong",

    # ── NODE_S ───────────────────────────────────────────────────────────────
    "Performs a fully correct trace of all steps": "correct",
    "Correct approach and direction but minor arithmetic errors": "partial",
    "Makes a directional error partway through the trace": "wrong",
    "Describes binary search generally but does not perform the step-by-step trace": "partial",
    "Cannot perform the trace at all": "wrong",
}


def category_for(label: str) -> str:
    """Falls back to "unknown" for a cluster with no entry here (e.g. a future
    LLM-generated cluster created after seeding)."""
    return LABEL_TO_CATEGORY.get(label, "unknown")


def effective_category(cluster) -> str:
    """
    The category to actually show for a cluster ORM object.

    Phase B (tree_writer.py) writes a category directly onto a newly-created
    cluster's `category` column, since this file — a hand-written lookup keyed
    by the 75 seeded labels — has no way to know about a cluster created after
    seeding. Prefer that column when it's set; fall back to the label lookup
    above for the 75 seeded clusters, which never have it set.
    """
    return getattr(cluster, "category", None) or category_for(cluster.label)
