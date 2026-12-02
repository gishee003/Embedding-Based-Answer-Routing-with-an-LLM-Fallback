"""
llm_classifier.py — Phase A: the real LLM call for the cache-miss path.

When cosine similarity + the cross-encoder can't confidently place a student's
answer in any existing cluster (see reranker.py / main.py's two-stage match),
this module asks Claude to do what a human grader would: read the question, the
existing understanding-states already mapped for it, and the student's answer,
then decide whether the answer restates one of those understanding-states in a
new register, or represents a genuinely new one this node hasn't seen.

For a genuinely new one, it also picks which of the node's existing next
questions that student should go to (or none, to end the viva).

This module ONLY classifies and answers the current student — it does not write
anything back to the database. Persisting the decision is tree_writer.py's job.
"""

import os
from typing import Literal

import anthropic
from pydantic import BaseModel

MODEL_NAME = os.getenv("LLM_CLASSIFIER_MODEL", "claude-opus-5")
EFFORT = os.getenv("LLM_CLASSIFIER_EFFORT", "medium")

_client = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()  # resolves ANTHROPIC_API_KEY / ant auth from env
    return _client


class AnswerClassification(BaseModel):
    category: Literal["correct", "partial", "wrong"]
    matches_existing_cluster: bool
    # Populated together, only when matches_existing_cluster is true; empty
    # strings otherwise (flat/required fields keep the JSON schema simple —
    # see the reasoning in the docstring below the class).
    matched_cluster_label: str
    canonical_phrasing: str
    # Populated together, only when matches_existing_cluster is false.
    new_cluster_label: str
    new_cluster_representative_answer: str
    # Only meaningful when matches_existing_cluster is false — a matched answer
    # just follows its matched cluster's existing next question. The option
    # number (as a string, e.g. "2") of one of the next questions already used
    # at this node, or "" to end the viva here. main.py resolves the number to
    # a real node; anything that doesn't resolve is treated as "".
    next_question_option: str
    next_question_reason: str
    # Always populated.
    feedback_to_student: str
    reasoning: str


SYSTEM_PROMPT = """\
You are grading a student's answer in an adaptive viva (oral exam) system on a \
computer science topic. Each question node has a small set of "clusters" — \
distinct understanding-states a student's answer can fall into (e.g. "correct \
mechanism, missing a key prerequisite" or "confuses this with a different \
algorithm"). Each cluster has a category: correct, partial, or wrong.

An automated system already tried to match the student's answer against these \
clusters using embedding similarity and a cross-encoder, and failed to find a \
confident match. Your job is to make the call a human grader would make.

Decide ONE of two things:

1. The answer's MEANING already matches one of the existing clusters listed — \
it's just phrased differently than that cluster's example(s). In this case, \
set matches_existing_cluster to true, matched_cluster_label to that cluster's \
exact label (copied verbatim), and canonical_phrasing to a clean, well-written \
restatement of the student's answer that captures the same understanding — \
written in a similar register to that cluster's existing examples, not a copy \
of the student's exact wording. Leave new_cluster_label and \
new_cluster_representative_answer as empty strings.

2. The answer represents a genuinely NEW understanding-state this node hasn't \
seen before — not a rephrasing of any existing cluster, but a distinct kind of \
correct insight, partial gap, or misconception. In this case, set \
matches_existing_cluster to false, propose new_cluster_label (a short \
third-person description, matching the style of the existing labels) and \
new_cluster_representative_answer (a first-person example answer in that \
style). Leave matched_cluster_label and canonical_phrasing as empty strings.

Only in case 2, also choose where this student should go next. You are given \
a numbered list of the next questions the existing clusters at this node \
already lead to, and each cluster shows which option it leads to. Set \
next_question_option to the number of the option that best suits a student \
with this specific understanding — usually the one that addresses their gap \
or misconception, or for a correct answer the one that extends it — and \
next_question_reason to one short sentence explaining why. If no option fits, \
or the list is empty, set next_question_option to "" and explain why in \
next_question_reason. In case 1, leave both as empty strings — a matched \
answer already follows its cluster's next question.

Either way, always set category to whether the student's answer is correct, \
partial, or wrong, and write feedback_to_student: one or two sentences, \
addressed directly to the student, explaining what was right or what to \
reconsider — do not mention clusters, embeddings, or any internal system \
detail. Also write reasoning: a short internal note (not shown to the \
student) explaining your decision, for engineers reviewing this later.

Do not invent a new cluster just because the wording differs from the existing \
examples — only do so when the underlying understanding is genuinely not \
covered by any existing cluster."""


def _format_clusters(clusters: list[dict]) -> str:
    lines = []
    for c in clusters:
        leads_to = f"option {c['next_option']}" if c.get("next_option") else "nothing (viva ends)"
        lines.append(
            f"- Label: \"{c['label']}\"\n"
            f"  Category: {c['category']}\n"
            f"  Example answer: \"{c['representative_answer']}\"\n"
            f"  Leads to: {leads_to}"
        )
    return "\n".join(lines)


def _format_next_options(next_options: list[dict]) -> str:
    if not next_options:
        return "(none — every cluster at this question ends the viva)"
    return "\n".join(f"{o['option']}. \"{o['question_text']}\"" for o in next_options)


def classify_answer(
    topic: str,
    question_text: str,
    clusters: list[dict],
    student_answer: str,
    next_options: list[dict] | None = None,
) -> AnswerClassification:
    """
    clusters: list of {"label": str, "category": str, "representative_answer": str,
    "next_option": str | None} for every cluster at the current question node
    (not just the cosine-narrowed candidate set — the LLM should see everything
    the automated system could have matched against).

    next_options: list of {"option": str, "question_text": str} — the distinct
    next questions those clusters already lead to, numbered. A brand-new cluster
    is routed to one of these rather than to a newly-written question.
    """
    user_message = (
        f"Topic: {topic}\n\n"
        f"Question: \"{question_text}\"\n\n"
        f"Existing clusters at this question:\n{_format_clusters(clusters)}\n\n"
        f"Next questions already used at this question:\n{_format_next_options(next_options or [])}\n\n"
        f"Student's answer: \"{student_answer}\""
    )

    response = _get_client().messages.parse(
        model=MODEL_NAME,
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        output_config={"effort": EFFORT},
        messages=[{"role": "user", "content": user_message}],
        output_format=AnswerClassification,
    )
    return response.parsed_output
