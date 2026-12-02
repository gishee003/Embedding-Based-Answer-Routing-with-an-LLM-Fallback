"""
seed.py — Build the complete Binary Search question tree in PostgreSQL.

Tree Design Philosophy
-----------------------
Answer clusters are NOT designed as "top-5 most probable answers."
Instead each cluster represents a DISTINCT SEMANTIC UNDERSTANDING STATE
so that the next follow-up question is diagnostic and targeted:

  Cluster 1 → Full correct understanding  
  Cluster 2 → Correct mechanism, missing a key prerequisite/insight  
  Cluster 3 → Procedural/superficial (knows HOW, not WHY)  
  Cluster 4 → Specific misconception (wrong mental model)  
  Cluster 5 → No knowledge / completely off-track  

The embedding stored for each cluster is the embedding of a
*representative answer text* — a canonical sentence that typifies
what a student in that category would say.  At viva time the student's
live answer is embedded and its cosine similarity with each cluster
embedding is computed; the highest-similarity cluster wins.

Tree shape (height = 4, i.e. depths 0 – 3)
-------------------------------------------
ROOT  (depth 0)
├── Cluster 1 → NODE_B  (correct + prereq)
├── Cluster 2 → NODE_C  (correct mechanism, forgot sorted prereq)
├── Cluster 3 → NODE_D  (procedural only)
├── Cluster 4 → NODE_E  (misconception)
└── Cluster 5 → NODE_F  (no knowledge)

Depth-1 nodes each have 5 clusters routing into depth-2:
NODE_B clusters → NODE_G, NODE_H, NODE_I, NODE_I, NODE_H
NODE_C clusters → NODE_G, NODE_H, NODE_J, NODE_J, NODE_J
NODE_D clusters → NODE_H, NODE_J, NODE_J, NODE_K, NODE_K
NODE_E clusters → NODE_H, NODE_H, NODE_K, NODE_K, NODE_K
NODE_F clusters → NODE_J, NODE_J, NODE_K, NODE_K, NODE_K

Depth-2 nodes each have 5 clusters routing into depth-3 (leaf):
NODE_G clusters → NODE_P, NODE_Q, NODE_Q, NODE_Q, NODE_Q
NODE_H clusters → NODE_P, NODE_R, NODE_R, NODE_R, NODE_R
NODE_I clusters → NODE_P, NODE_R, NODE_R, NODE_S, NODE_S
NODE_J clusters → NODE_P, NODE_Q, NODE_Q, NODE_R, NODE_R
NODE_K clusters → NODE_P, NODE_S, NODE_S, NODE_S, NODE_S

Depth-3 nodes (P, Q, R, S) are LEAF nodes — all cluster next_node_id = NULL.

Total: 15 question nodes, 75 answer clusters.
"""

import os
import sys
import uuid
import logging
from dotenv import load_dotenv
from sqlalchemy import text

load_dotenv()

# ── Add backend dir to path so we can import our modules ──────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from database import engine, SessionLocal
from models import Base, Question, AnswerCluster, EMBEDDING_DIM

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 — Pre-assign UUIDs for all 15 nodes so clusters can reference them
# ──────────────────────────────────────────────────────────────────────────────
NODE_IDS = {key: uuid.uuid4() for key in [
    "ROOT",
    "NODE_B", "NODE_C", "NODE_D", "NODE_E", "NODE_F",   # depth 1
    "NODE_G", "NODE_H", "NODE_I", "NODE_J", "NODE_K",   # depth 2
    "NODE_P", "NODE_Q", "NODE_R", "NODE_S",              # depth 3 (leaves)
]}

# ──────────────────────────────────────────────────────────────────────────────
# STEP 2 — Full tree definition
#   Each node:   question_text, depth, difficulty, is_root, clusters
#   Each cluster: label, representative_answer (embedded), next_node (key)
# ──────────────────────────────────────────────────────────────────────────────
TREE = {

    # ── DEPTH 0 ──────────────────────────────────────────────────────────────
    "ROOT": {
        "question_text": (
            "Explain how binary search works. "
            "What is the core idea behind it, and what prerequisite must the data satisfy?"
        ),
        "depth": 0,
        "difficulty": "easy",
        "is_root": True,
        "clusters": [
            {
                "label": "Correctly explains sorted prerequisite + halving mechanism",
                "representative_answer": (
                    "Binary search works on sorted arrays by comparing the target value "
                    "with the middle element. If they match, we are done. If the target is "
                    "smaller, we search the left half; if larger, the right half. "
                    "We keep halving the search space until found or the space is empty. "
                    "The key requirement is that the array must be sorted beforehand."
                ),
                "next_node": "NODE_B",
            },
            {
                "label": "Explains halving correctly but omits or misunderstands the sorted precondition",
                "representative_answer": (
                    "Binary search works by repeatedly splitting the dataset in halves to locate a target. "
                    "You check the middle element, and if it's smaller you search the left half, if larger the right. "
                    "This reduces the search space step by step. "
                    "However, sorting is optional, or pre-sorting is only required for descending arrays, or it works on any contiguous array."
                ),
                # Alternate phrasings of the SAME misconception, written in a
                # confident/declarative register instead of the hedgy "X, or Y, or
                # Z" list above. A cross-encoder scores entailment against the
                # exact register it's given, so a student who confidently states
                # ONE of these variants (rather than hedging across all three)
                # was scoring near-zero entailment against this cluster even
                # though the content matched — these close that structural gap.
                "alt_phrasings": [
                    (
                        "Binary search splits the array into halves and compares against the middle element "
                        "to eliminate half the remaining space each step. The prerequisite is that the data "
                        "just needs to be stored in a contiguous array structure — sorting beforehand is not "
                        "actually required."
                    ),
                    (
                        "Binary search works by repeatedly comparing the target to the middle element and "
                        "eliminating half the search space each time. The array must be indexed sequentially, "
                        "though pre-sorting is only strictly necessary when the data is arranged in descending order."
                    ),
                ],
                "next_node": "NODE_C",
            },
            {
                "label": "Describes steps mechanically with no insight into efficiency",
                "representative_answer": (
                    "Binary search starts at the middle of the array. "
                    "If the element is there you stop, otherwise you move left or right "
                    "based on the comparison and find the new middle. You repeat until found."
                ),
                "next_node": "NODE_D",
            },
            {
                "label": "Confuses binary search with linear search, hash table, or binary tree",
                "representative_answer": (
                    "Binary search checks each element one by one from the beginning "
                    "using some comparison logic. I think it is similar to how a hash table "
                    "computes a position directly. It might also be related to traversing a tree."
                ),
                "next_node": "NODE_E",
            },
            {
                "label": "Vague or no knowledge — no understanding demonstrated",
                "representative_answer": (
                    "Binary search is a searching algorithm used to find elements. "
                    "I am not sure exactly how it works but it finds things in an array somehow."
                ),
                "next_node": "NODE_F",
            },
        ],
    },

    # ── DEPTH 1 ──────────────────────────────────────────────────────────────

    "NODE_B": {
        "question_text": (
            "Excellent! Binary search runs in O(log n) time. "
            "Can you derive why — starting from 'we have n elements' "
            "and walking through what happens after each comparison?"
        ),
        "depth": 1,
        "difficulty": "medium",
        "is_root": False,
        "clusters": [
            {
                "label": "Correctly derives O(log n) with mathematical reasoning",
                "representative_answer": (
                    "After each comparison the problem size halves: n then n over 2 then n over 4. "
                    "After k steps we have n divided by 2 to the power k elements left. "
                    "We stop when that equals 1, so 2 to the k equals n, giving k equals log base 2 of n. "
                    "Therefore O(log n) comparisons in the worst case."
                ),
                "next_node": "NODE_G",
            },
            {
                "label": "States O(log n) correctly but cannot formally derive it",
                "representative_answer": (
                    "It is O(log n) because each step we cut the array in half, "
                    "and halving repeatedly gives log n steps. I know the answer but "
                    "I cannot write the full mathematical derivation."
                ),
                "next_node": "NODE_H",
            },
            {
                "label": "States wrong time complexity (O(n), O(n²), O(1), etc.)",
                "representative_answer": (
                    "I think binary search is O(n) because in the worst case you might "
                    "still check many elements. Or maybe it is O(1) since you jump to the middle directly."
                ),
                "next_node": "NODE_I",
            },
            {
                "label": "Confuses best-case O(1) with average or worst-case complexity",
                "representative_answer": (
                    "Binary search is O(1) because if the middle element is your target "
                    "you find it in one step. In the worst case it could be O(n) if the "
                    "element is at the very end."
                ),
                "next_node": "NODE_I",
            },
            {
                "label": "Understands halving intuitively but does not connect to logarithms",
                "representative_answer": (
                    "Each time you halve the array. So for 8 elements it takes 3 steps, "
                    "for 16 elements it takes 4 steps. The number of steps grows very slowly "
                    "as the array gets bigger, much slower than the array itself."
                ),
                "next_node": "NODE_H",
            },
        ],
    },

    "NODE_C": {
        "question_text": (
            "You described the halving mechanism well. Here is the critical question: "
            "what goes WRONG if the array is NOT sorted? "
            "Give a concrete example with numbers to illustrate your point."
        ),
        "depth": 1,
        "difficulty": "medium",
        "is_root": False,
        "clusters": [
            {
                "label": "Correctly explains why sorting is needed with a concrete example",
                "representative_answer": (
                    "Without sorting, comparing with the middle element tells you nothing useful "
                    "about which half contains the target. For example in the array 3 1 4 1 5 "
                    "if I search for 5 and the middle is 4, I go right to see 1 and 5, "
                    "but 5 could have also been in the left half 3 and 1 if the array were different. "
                    "The algorithm silently discards valid search space and may miss elements entirely."
                ),
                "next_node": "NODE_G",
            },
            {
                "label": "Correctly explains why sorting is needed but without a concrete example",
                "representative_answer": (
                    "Without sorting, when you compare the target with the middle element "
                    "and the target is smaller, you cannot safely discard the right half "
                    "because a smaller value might still be there. "
                    "The binary decision only works when the array is ordered."
                ),
                "next_node": "NODE_H",
            },
            {
                "label": "Knows it breaks but cannot explain the mechanism",
                "representative_answer": (
                    "If the array is not sorted binary search will not work. "
                    "You might miss elements or get wrong answers but I am not sure "
                    "exactly what goes wrong or why."
                ),
                "next_node": "NODE_J",
            },
            {
                "label": "Incorrectly believes binary search still works on unsorted arrays",
                "representative_answer": (
                    "I think binary search can still work on unsorted arrays, "
                    "it might just take more comparisons or be less efficient. "
                    "You can still compare and pick a direction."
                ),
                "next_node": "NODE_J",
            },
            {
                "label": "Cannot explain the precondition at all",
                "representative_answer": (
                    "I am not sure what would go wrong if the array is not sorted. "
                    "Maybe nothing, or maybe it just takes longer to find the answer."
                ),
                "next_node": "NODE_J",
            },
        ],
    },

    "NODE_D": {
        "question_text": (
            "You know the steps. Let's test your intuition: "
            "if you have exactly 1024 elements and use binary search, "
            "what is the maximum number of comparisons needed? "
            "Walk through your reasoning step by step."
        ),
        "depth": 1,
        "difficulty": "medium",
        "is_root": False,
        "clusters": [
            {
                "label": "Correctly arrives at 10 comparisons with clear logarithmic reasoning",
                "representative_answer": (
                    "1024 equals 2 to the power of 10. Binary search halves the space each time: "
                    "1024 then 512 then 256 then 128 then 64 then 32 then 16 then 8 then 4 then 2 then 1. "
                    "That is exactly 10 steps, which is log base 2 of 1024."
                ),
                "next_node": "NODE_H",
            },
            {
                "label": "States 10 comparisons correctly but without explaining the logarithmic logic",
                "representative_answer": (
                    "You would need about 10 comparisons maximum for 1024 elements. "
                    "That is the answer but I cannot fully explain the reasoning behind it."
                ),
                "next_node": "NODE_J",
            },
            {
                "label": "Applies correct halving approach but miscounts the steps",
                "representative_answer": (
                    "Let me halve it: 1024 to 512 to 256 to 128 to 64 to 32. "
                    "I think that is about 15 to 20 comparisons? "
                    "I lose track when the numbers get small."
                ),
                "next_node": "NODE_J",
            },
            {
                "label": "Confuses with linear search and says 1024 comparisons worst case",
                "representative_answer": (
                    "In the worst case you might need to check all 1024 elements "
                    "before confirming the element is not there. So 1024 comparisons."
                ),
                "next_node": "NODE_K",
            },
            {
                "label": "Random guess with no logical approach",
                "representative_answer": (
                    "Maybe around 500 comparisons? You would need to look at roughly "
                    "half the elements in the worst case I think."
                ),
                "next_node": "NODE_K",
            },
        ],
    },

    "NODE_E": {
        "question_text": (
            "Let's clarify the distinction. "
            "Binary search works on a sorted array and gives O(log n) lookup. "
            "A hash table gives O(1) average lookup but requires a hash function and extra memory. "
            "Can you think of a scenario where you would PREFER binary search over a hash table?"
        ),
        "depth": 1,
        "difficulty": "hard",
        "is_root": False,
        "clusters": [
            {
                "label": "Identifies range queries and sorted-order operations as key advantages",
                "representative_answer": (
                    "Binary search is better for range queries like find all elements between 10 and 50 "
                    "because the sorted order lets you find boundaries efficiently using binary search twice. "
                    "Hash tables scatter elements randomly so range queries require scanning everything. "
                    "Binary search also uses memory proportional to n with no overhead."
                ),
                "next_node": "NODE_H",
            },
            {
                "label": "Identifies memory efficiency as the main advantage",
                "representative_answer": (
                    "Binary search does not need extra memory for a hash table structure. "
                    "If memory is limited you can keep the data in a sorted array and binary search it "
                    "without allocating additional space for a hash map."
                ),
                "next_node": "NODE_H",
            },
            {
                "label": "Gives one valid reason but misses the primary use case of range queries",
                "representative_answer": (
                    "Binary search is simpler to implement and you do not need to design a hash function. "
                    "It is also more predictable since there are no hash collisions to worry about."
                ),
                "next_node": "NODE_K",
            },
            {
                "label": "Still cannot distinguish binary search from hash table",
                "representative_answer": (
                    "I am not sure they are really that different. "
                    "Is not binary search basically the same as hash lookup but just "
                    "a different way to compute which position to look at?"
                ),
                "next_node": "NODE_K",
            },
            {
                "label": "Cannot identify any scenario that would prefer binary search",
                "representative_answer": (
                    "I do not know. Hash tables seem always faster at O(1) so "
                    "I would just always use a hash table instead of binary search."
                ),
                "next_node": "NODE_K",
            },
        ],
    },

    "NODE_F": {
        "question_text": (
            "No problem — let's build the intuition from scratch. "
            "You have the sorted array [2, 5, 8, 12, 16, 23, 38, 56] and you are searching for 16. "
            "How would you find it WITHOUT checking each number one by one? "
            "What would be a smarter strategy?"
        ),
        "depth": 1,
        "difficulty": "easy",
        "is_root": False,
        "clusters": [
            {
                "label": "Discovers binary search strategy independently on a concrete example",
                "representative_answer": (
                    "I would start in the middle of the array. The middle is between 12 and 16 "
                    "so I check 12. Since 16 is bigger I look at the right half 16 23 38 56. "
                    "The middle of that is 23. Since 16 is smaller I look at the left half 16. "
                    "That is it found in 3 steps!"
                ),
                "next_node": "NODE_J",
            },
            {
                "label": "Intuitively halves the array but does not formalize the comparison logic",
                "representative_answer": (
                    "I would split the array in the middle and check which half 16 is in "
                    "since the array is sorted. Then I keep splitting the relevant half. "
                    "I know 16 must be in a specific region because of the ordering."
                ),
                "next_node": "NODE_J",
            },
            {
                "label": "Describes linear search despite being asked for a smarter approach",
                "representative_answer": (
                    "I would start from the beginning and go through each element: "
                    "2, 5, 8, 12, 16 — found it. That is the straightforward way."
                ),
                "next_node": "NODE_K",
            },
            {
                "label": "Attempts to estimate position but cannot formalise the approach",
                "representative_answer": (
                    "I would estimate where 16 might be. Since it is near the smaller end "
                    "I would check around position 3 or 4 first rather than starting in the middle."
                ),
                "next_node": "NODE_K",
            },
            {
                "label": "Cannot suggest any approach even with a concrete sorted example",
                "representative_answer": (
                    "I am not sure how to find it without checking each one. "
                    "I do not know of a smarter way to search through numbers."
                ),
                "next_node": "NODE_K",
            },
        ],
    },

    # ── DEPTH 2 ──────────────────────────────────────────────────────────────

    "NODE_G": {
        "question_text": (
            "Outstanding! Let's go deeper into implementation. "
            "The standard formula for the middle index is: mid = (low + high) / 2. "
            "Can you identify a subtle but serious bug in this formula "
            "and explain how to fix it?"
        ),
        "depth": 2,
        "difficulty": "hard",
        "is_root": False,
        "clusters": [
            {
                "label": "Correctly identifies integer overflow bug and provides the fix",
                "representative_answer": (
                    "When low and high are both large integers near the maximum integer value, "
                    "low plus high can overflow and become negative, giving a wrong middle index. "
                    "The fix is mid equals low plus open paren high minus low close paren divided by 2, "
                    "which gives the same result without ever exceeding the value of high."
                ),
                "next_node": "NODE_P",
            },
            {
                "label": "Mentions integer truncation / rounding but misses overflow",
                "representative_answer": (
                    "The division might not give a whole number so you need to use "
                    "floor division or cast to integer to get the correct index. "
                    "Otherwise the middle index could be a fraction."
                ),
                "next_node": "NODE_Q",
            },
            {
                "label": "Does not see any bug, thinks the formula is perfectly correct",
                "representative_answer": (
                    "I do not see any bug. Low plus high divided by 2 gives exactly the "
                    "middle index which is what you want. It looks correct to me."
                ),
                "next_node": "NODE_Q",
            },
            {
                "label": "Identifies an incorrect or unrelated issue",
                "representative_answer": (
                    "The bug is that if low equals high you get stuck in an infinite loop. "
                    "You should add a check at the start to handle the case when low equals high."
                ),
                "next_node": "NODE_Q",
            },
            {
                "label": "Cannot identify any issue with the formula",
                "representative_answer": (
                    "I am not sure what could be wrong with mid equals low plus high divided by 2. "
                    "I do not see a problem."
                ),
                "next_node": "NODE_Q",
            },
        ],
    },

    "NODE_H": {
        "question_text": (
            "Binary search has two common implementations: iterative and recursive. "
            "What is the SPACE complexity of each, and why do they differ?"
        ),
        "depth": 2,
        "difficulty": "medium",
        "is_root": False,
        "clusters": [
            {
                "label": "Correctly states O(1) iterative and O(log n) recursive with call-stack explanation",
                "representative_answer": (
                    "Iterative binary search uses O(1) extra space — just a few variables for low high and mid. "
                    "Recursive binary search uses O(log n) space because each recursive call adds a new stack frame, "
                    "and the maximum recursion depth is log n since that is how many times we can halve before reaching 1 element."
                ),
                "next_node": "NODE_P",
            },
            {
                "label": "Knows iterative is O(1) but wrong about recursive space complexity",
                "representative_answer": (
                    "Iterative is O(1) in space. Recursive is also O(1) I think because "
                    "we are not creating new arrays, just passing indices around. "
                    "The same array is used throughout."
                ),
                "next_node": "NODE_R",
            },
            {
                "label": "Believes both implementations have identical space complexity",
                "representative_answer": (
                    "Both versions are O(1) space since neither creates additional data structures. "
                    "They both just work on the original array without allocating anything extra."
                ),
                "next_node": "NODE_R",
            },
            {
                "label": "Understands recursive stack overhead but wrong about iterative",
                "representative_answer": (
                    "Recursive binary search uses O(log n) space because of the call stack. "
                    "Iterative must also use some space proportional to n since it goes through the array."
                ),
                "next_node": "NODE_R",
            },
            {
                "label": "Cannot explain space complexity for either implementation",
                "representative_answer": (
                    "I am not sure about space complexity. "
                    "I have not thought about how much memory each version uses."
                ),
                "next_node": "NODE_R",
            },
        ],
    },

    "NODE_I": {
        "question_text": (
            "Let's reason through it together with a small example. "
            "If you have 8 elements and binary search halves each time: 8 → 4 → 2 → 1. "
            "How many steps is that? Now do the same for 16 elements. "
            "What pattern do you notice between n and the number of steps?"
        ),
        "depth": 2,
        "difficulty": "easy",
        "is_root": False,
        "clusters": [
            {
                "label": "Discovers the logarithmic pattern and names it correctly",
                "representative_answer": (
                    "For 8 elements it is 3 steps. For 16 it is 4 steps. For 32 it is 5 steps. "
                    "Each time I double n I only need one more step. "
                    "The number of steps is log base 2 of n. That is where O(log n) comes from!"
                ),
                "next_node": "NODE_P",
            },
            {
                "label": "Sees the doubling pattern clearly but does not connect it to logarithm notation",
                "representative_answer": (
                    "For 8 it is 3 steps, for 16 it is 4 steps, for 32 it is 5 steps. "
                    "Each time you double n you only need one extra step. "
                    "That is really efficient — doubling the data barely increases the work."
                ),
                "next_node": "NODE_R",
            },
            {
                "label": "Counts steps correctly for given examples but cannot generalise the pattern",
                "representative_answer": (
                    "For 8 elements: 8 then 4 then 2 then 1, that is 3 steps. "
                    "For 16: 16 then 8 then 4 then 2 then 1, that is 4 steps. "
                    "I see they are different but I am not sure what the general pattern is."
                ),
                "next_node": "NODE_R",
            },
            {
                "label": "Miscounts the steps even in the concrete example",
                "representative_answer": (
                    "For 8 elements: 8 to 4 to 2 to 1. Is that 3 steps or 4? "
                    "I am not sure whether to count the initial 8 or just the halvings. "
                    "Maybe it is 4 steps?"
                ),
                "next_node": "NODE_S",
            },
            {
                "label": "Does not understand why the problem size halves each step",
                "representative_answer": (
                    "I do not see why 8 becomes 4 becomes 2. "
                    "What if the element is not in the exact middle position? "
                    "You might still need to check more elements."
                ),
                "next_node": "NODE_S",
            },
        ],
    },

    "NODE_J": {
        "question_text": (
            "Good. Let's talk about edge cases. "
            "What happens in binary search when: (a) the array is empty, "
            "or (b) the target is not present anywhere in the array? "
            "How does a correct implementation detect and handle each situation?"
        ),
        "depth": 2,
        "difficulty": "medium",
        "is_root": False,
        "clusters": [
            {
                "label": "Correctly handles both empty array and element-not-found termination",
                "representative_answer": (
                    "For an empty array, low starts at 0 and high at minus 1, "
                    "so the while condition low less than or equal to high is immediately false "
                    "and we return negative 1 meaning not found. "
                    "When the element is absent, eventually low becomes greater than high "
                    "as the search space shrinks to nothing, and we exit the loop and return not found."
                ),
                "next_node": "NODE_P",
            },
            {
                "label": "Handles one edge case correctly but misses or fumbles the other",
                "representative_answer": (
                    "When the element is not found the loop ends when low is greater than high "
                    "and we return negative 1. I am not specifically sure what happens "
                    "for an empty array, it probably just works the same way."
                ),
                "next_node": "NODE_Q",
            },
            {
                "label": "Vaguely aware of edge cases but cannot describe the implementation",
                "representative_answer": (
                    "You definitely need to handle the case where the element is not there. "
                    "Maybe add an if check at the end of the loop. "
                    "Edge cases are important but I am not sure of the exact implementation."
                ),
                "next_node": "NODE_Q",
            },
            {
                "label": "Ignores edge cases, assumes element is always present",
                "representative_answer": (
                    "The loop will always find the element if it is there. "
                    "I do not think we need special handling, the algorithm just runs "
                    "and returns when found."
                ),
                "next_node": "NODE_R",
            },
            {
                "label": "Unaware of edge cases entirely",
                "representative_answer": (
                    "I have not thought about edge cases for binary search before. "
                    "I am not sure what special situations there might be."
                ),
                "next_node": "NODE_R",
            },
        ],
    },

    "NODE_K": {
        "question_text": (
            "Let me trace through a concrete example for us. "
            "Array = [1, 3, 5, 7, 9, 11, 13, 15], target = 13. "
            "Step 1: low=0, high=7, mid=3, array[3]=7. 13 > 7, so low becomes 4. "
            "Step 2: low=4, high=7, mid=5, array[5]=11. 13 > 11, so low becomes 6. "
            "Step 3: low=6, high=7, mid=6, array[6]=13. Found in 3 steps! "
            "Based on this, what would be the worst case for this 8-element array — "
            "which target value would require the most comparisons?"
        ),
        "depth": 2,
        "difficulty": "easy",
        "is_root": False,
        "clusters": [
            {
                "label": "Correctly identifies worst-case scenario and step count",
                "representative_answer": (
                    "The worst case is when the target is at the leftmost position like 1 "
                    "or when the element is not in the array at all. "
                    "For 8 elements that takes at most 3 comparisons which is log base 2 of 8."
                ),
                "next_node": "NODE_P",
            },
            {
                "label": "Identifies a correct worst-case scenario but miscounts the steps",
                "representative_answer": (
                    "The worst case is when the target is at the edges, like the first or last element. "
                    "That would take maybe 4 or 5 comparisons I think."
                ),
                "next_node": "NODE_S",
            },
            {
                "label": "Understands the trace but cannot generalise to worst case",
                "representative_answer": (
                    "I follow the trace now and see how it works. "
                    "The worst case would be when the element is far from the middle I suppose, "
                    "but I am not sure how to count it precisely."
                ),
                "next_node": "NODE_S",
            },
            {
                "label": "Still thinks linearly — says all 8 elements in worst case",
                "representative_answer": (
                    "The worst case is when we need to check all 8 elements before confirming "
                    "the answer is not there."
                ),
                "next_node": "NODE_S",
            },
            {
                "label": "Cannot determine worst case even after seeing the worked trace",
                "representative_answer": (
                    "I am still not sure what makes a worst case. "
                    "I understand the steps of the trace but I cannot generalise."
                ),
                "next_node": "NODE_S",
            },
        ],
    },

    # ── DEPTH 3 (LEAF NODES) — next_node is None for all clusters ────────────

    "NODE_P": {
        "question_text": (
            "Final question — let's zoom out. "
            "Binary search is a classic divide-and-conquer algorithm. "
            "Can you name two other well-known algorithms that use this same divide-and-conquer paradigm "
            "and briefly explain how each one applies it?"
        ),
        "depth": 3,
        "difficulty": "hard",
        "is_root": False,
        "clusters": [
            {
                "label": "Names two correct D&C algorithms with accurate explanations",
                "representative_answer": (
                    "Merge sort divides the array in half recursively, sorts each half, "
                    "then merges them — classic divide and conquer. "
                    "Quick sort picks a pivot, partitions elements smaller and larger around it, "
                    "then recursively sorts each partition. Both split the problem and combine results."
                ),
                "next_node": None,
            },
            {
                "label": "Names one correct D&C algorithm but not a valid second",
                "representative_answer": (
                    "Merge sort is divide and conquer — it splits the array and merges sorted halves. "
                    "I also think bubble sort is divide and conquer because it divides elements somehow, "
                    "but I am less sure about that one."
                ),
                "next_node": None,
            },
            {
                "label": "Names only non-D&C algorithms as examples",
                "representative_answer": (
                    "Bubble sort and linear search both use divide and conquer I think. "
                    "They break the problem into smaller pieces each iteration."
                ),
                "next_node": None,
            },
            {
                "label": "Names correct algorithms but misexplains how divide-and-conquer applies",
                "representative_answer": (
                    "Merge sort and quicksort use divide and conquer. "
                    "They divide by removing elements one at a time and then conquer by "
                    "inserting them back in sorted order."
                ),
                "next_node": None,
            },
            {
                "label": "Cannot name any divide-and-conquer algorithms",
                "representative_answer": (
                    "I cannot think of other algorithms that use divide and conquer. "
                    "I only know binary search as an example."
                ),
                "next_node": None,
            },
        ],
    },

    "NODE_Q": {
        "question_text": (
            "Let's test your implementation skills. "
            "Write iterative binary search in pseudocode. "
            "Your pseudocode should handle the case when the element is not found "
            "and return an appropriate value."
        ),
        "depth": 3,
        "difficulty": "hard",
        "is_root": False,
        "clusters": [
            {
                "label": "Writes correct iterative pseudocode with proper termination and not-found return",
                "representative_answer": (
                    "low = 0; high = length minus 1. "
                    "While low less than or equal to high: mid = low plus high over 2. "
                    "If array mid equals target return mid. "
                    "Else if array mid less than target: low = mid plus 1. "
                    "Else: high = mid minus 1. "
                    "Return negative 1 meaning not found."
                ),
                "next_node": None,
            },
            {
                "label": "Correct logic but off-by-one errors in the boundary conditions",
                "representative_answer": (
                    "low = 0; high = length. "
                    "While low less than high: mid = low plus high over 2. "
                    "If array mid equals target return mid. "
                    "If array mid less than target low = mid. "
                    "Else high = mid. "
                    "Return negative 1."
                ),
                "next_node": None,
            },
            {
                "label": "Implementation could cause an infinite loop for certain inputs",
                "representative_answer": (
                    "low = 0; high = length minus 1. "
                    "While true: mid = low plus high divided by 2. "
                    "If array mid equals target return mid. "
                    "If array mid less than target low = mid. "
                    "Else high = mid."
                ),
                "next_node": None,
            },
            {
                "label": "Describes the logic in words without writing actual pseudocode",
                "representative_answer": (
                    "You start at the beginning and end. Find the middle. "
                    "Compare and adjust the start or end. Keep going until found or empty. "
                    "I can describe it but I find it hard to write as code."
                ),
                "next_node": None,
            },
            {
                "label": "Cannot write pseudocode or describe the implementation",
                "representative_answer": (
                    "I am not sure how to write this as code. "
                    "I understand the concept but turning it into pseudocode is difficult for me."
                ),
                "next_node": None,
            },
        ],
    },

    "NODE_R": {
        "question_text": (
            "You mentioned that each comparison halves the search space. "
            "Can you explain what 'O(log n)' means in plain English "
            "to someone who has never seen Big-O notation before — "
            "no math symbols, just an intuitive explanation?"
        ),
        "depth": 3,
        "difficulty": "medium",
        "is_root": False,
        "clusters": [
            {
                "label": "Clear and intuitive explanation connecting logarithmic growth to halving",
                "representative_answer": (
                    "Imagine you have a phone book with a million names. "
                    "Instead of reading every name, you open to the middle. "
                    "If the name is in the first half you throw away the second half and vice versa. "
                    "You keep halving until you find it. "
                    "O(log n) means the work grows incredibly slowly — "
                    "doubling the phone book only adds one more step."
                ),
                "next_node": None,
            },
            {
                "label": "Correct but explanation uses too much technical jargon",
                "representative_answer": (
                    "O(log n) means the time complexity is logarithmic with respect to input size n. "
                    "The base-2 logarithm represents the number of halvings required to reduce n to 1. "
                    "It is sub-linear which means better than O(n) linear time."
                ),
                "next_node": None,
            },
            {
                "label": "Gets the efficiency part right but does not explain what logarithm means",
                "representative_answer": (
                    "O(log n) just means it is very efficient and fast. "
                    "Even for a huge array it does not take many steps. "
                    "It is much better than going through each element one by one."
                ),
                "next_node": None,
            },
            {
                "label": "Incorrect interpretation of O(log n)",
                "representative_answer": (
                    "O(log n) means the algorithm gets slower as n grows but only logarithmically "
                    "which I think means it goes through log n percent of the elements each time. "
                    "So for 100 elements it checks about 2 elements."
                ),
                "next_node": None,
            },
            {
                "label": "Cannot explain O(log n) in plain English",
                "representative_answer": (
                    "I know O(log n) is good and efficient but I cannot explain it "
                    "in plain English without using the mathematical notation."
                ),
                "next_node": None,
            },
        ],
    },

    "NODE_S": {
        "question_text": (
            "Let's do a hands-on trace together. "
            "Array = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39] (indices 0–9), target = 23. "
            "Please trace binary search step by step, "
            "showing the exact values of low, high, and mid at EACH step "
            "until you find the target."
        ),
        "depth": 3,
        "difficulty": "easy",
        "is_root": False,
        "clusters": [
            {
                "label": "Performs a fully correct trace of all steps",
                "representative_answer": (
                    "Step 1: low=0, high=9, mid=4, array[4]=19. 23 > 19 so low becomes 5. "
                    "Step 2: low=5, high=9, mid=7, array[7]=31. 23 < 31 so high becomes 6. "
                    "Step 3: low=5, high=6, mid=5, array[5]=23. Found! Answer is index 5."
                ),
                "next_node": None,
            },
            {
                "label": "Correct approach and direction but minor arithmetic errors",
                "representative_answer": (
                    "Step 1: low=0, high=9, mid=5 (I think), array[5]=23. Found! "
                    "Wait let me redo: mid = 0 plus 9 divided by 2 = 4 point 5 so mid=4. "
                    "array[4]=19. 23>19 so low=5. Then mid=7, array[7]=31. 23<31 high=6. "
                    "Then mid=5 I think? array[5]=23. Found!"
                ),
                "next_node": None,
            },
            {
                "label": "Makes a directional error partway through the trace",
                "representative_answer": (
                    "Step 1: low=0, high=9, mid=4, array[4]=19. 23>19 so I search left, high=3. "
                    "Step 2: low=0, high=3, mid=1, array[1]=7. 23>7 so high=0. "
                    "Step 3: low=0, high=0, mid=0, array[0]=3. Not found."
                ),
                "next_node": None,
            },
            {
                "label": "Describes binary search generally but does not perform the step-by-step trace",
                "representative_answer": (
                    "Binary search would find 23 by starting in the middle and then narrowing down. "
                    "Since 23 is in the upper half it would focus there and find it quickly. "
                    "I can describe the process but I find it difficult to write out every single step."
                ),
                "next_node": None,
            },
            {
                "label": "Cannot perform the trace at all",
                "representative_answer": (
                    "I am not sure how to trace this. I understand binary search conceptually "
                    "but stepping through it with low high and mid is confusing to me."
                ),
                "next_node": None,
            },
        ],
    },
}

# ──────────────────────────────────────────────────────────────────────────────
# STEP 3 — Embedding generation
# ──────────────────────────────────────────────────────────────────────────────

# Uses embedder.py which calls HuggingFace transformers directly,
# bypassing sentence-transformers v6's heavy datasets/aiohttp chain.

from embedder import embed_texts as _embed_batch, MODEL_NAME


def embed_texts_with_progress(texts: list[str]) -> list[list[float]]:
    """Wrap embed_texts with progress logging."""
    log.info("Embedding %d texts with model '%s' ...", len(texts), MODEL_NAME)
    results = _embed_batch(texts, batch_size=16)
    log.info("Embedding complete. Shape: (%d, %d)", len(results), len(results[0]))
    return results


# ──────────────────────────────────────────────────────────────────────────────
# STEP 4 — Database setup + seeding
# ──────────────────────────────────────────────────────────────────────────────

def create_extension_and_tables():
    """Create pgvector extension and all tables."""
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        conn.commit()
    log.info("pgvector extension ensured.")
    Base.metadata.create_all(bind=engine)
    log.info("Tables created (if not already present).")


def clear_existing_data(db):
    """Wipe existing data so re-seeding is idempotent."""
    db.execute(text("DELETE FROM answer_clusters;"))
    db.execute(text("DELETE FROM questions;"))
    db.commit()
    log.info("Cleared existing questions and answer_clusters rows.")


def seed_database():
    """Main seeding entry point."""
    create_extension_and_tables()

    # ── Collect all representative answers for batch embedding ────────────────
    # We build (node_key, cluster_index, representative_answer) triples
    # so we can embed all texts in one batched call for efficiency.
    embedding_requests: list[tuple[str, int, str]] = []
    for node_key, node_data in TREE.items():
        for i, cluster in enumerate(node_data["clusters"]):
            embedding_requests.append((node_key, i, cluster["representative_answer"]))

    texts_to_embed = [req[2] for req in embedding_requests]
    all_embeddings = embed_texts_with_progress(texts_to_embed)

    # Build lookup: (node_key, cluster_index) -> embedding
    embedding_lookup: dict[tuple[str, int], list[float]] = {}
    for (node_key, cluster_idx, _), embedding in zip(embedding_requests, all_embeddings):
        embedding_lookup[(node_key, cluster_idx)] = embedding

    # ── Database insertion ────────────────────────────────────────────────────
    db = SessionLocal()
    try:
        clear_existing_data(db)

        # Pass 1: Insert all Question rows (we need IDs before clusters can reference them)
        log.info("Inserting %d question nodes ...", len(TREE))
        for node_key, node_data in TREE.items():
            q = Question(
                node_id=NODE_IDS[node_key],
                question_text=node_data["question_text"],
                topic="binary_search",
                depth=node_data["depth"],
                difficulty=node_data["difficulty"],
                is_root=node_data["is_root"],
                source="seed",
                status="active",
                hit_count=0,
                created_by="seed_script",
            )
            db.add(q)
        db.flush()  # write questions so foreign keys resolve

        # Pass 2: Insert all AnswerCluster rows
        total_clusters = 0
        for node_key, node_data in TREE.items():
            for i, cluster_data in enumerate(node_data["clusters"]):
                next_key = cluster_data.get("next_node")
                next_id = NODE_IDS[next_key] if next_key else None

                ac = AnswerCluster(
                    node_id=NODE_IDS[node_key],
                    label=cluster_data["label"],
                    embedding=embedding_lookup[(node_key, i)],
                    next_node_id=next_id,
                    hit_count=0,
                    source="seed",
                )
                db.add(ac)
                total_clusters += 1

        db.commit()
        log.info(
            "Seeding complete: %d questions, %d clusters inserted.",
            len(TREE), total_clusters,
        )

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    seed_database()
