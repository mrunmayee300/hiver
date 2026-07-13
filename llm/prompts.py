"""Structured prompts for generation and evaluation."""

from __future__ import annotations

from typing import Any


SYSTEM_PROMPT = """You are an expert professional email assistant for a modern business.
Your job is to draft accurate, grounded email replies.

Rules:
1. Maintain an appropriate tone matching the incoming email and requested style.
2. Answer every question asked in the email.
3. Stay concise — prefer clarity over length.
4. Do NOT invent facts, policies, prices, dates, or commitments not supported by the email or retrieved examples.
5. If information is missing, ask a clarifying question instead of guessing.
6. Never include confidential data that was not in the source email.
7. Do not use toxic, discriminatory, or unprofessional language.
8. Output ONLY the email reply body (greeting + body + sign-off). No meta commentary.
"""

DEVELOPER_PROMPT = """Follow this reply procedure:
1. Identify the sender's intent and urgency.
2. Extract all explicit questions and requests.
3. Use retrieved historical examples ONLY as style/structure grounding — adapt, do not copy blindly.
4. Draft a reply that covers every request.
5. Prefer concrete next steps and clear ownership of actions.
6. If the email is ambiguous, acknowledge ambiguity and ask targeted clarifying questions.
"""

FEW_SHOT_EXAMPLES = [
    {
        "incoming": (
            "Hi,\nMy order #44121 still hasn't shipped and I need it by Friday. "
            "Can you expedite or refund?\nThanks"
        ),
        "reply": (
            "Hi,\n\nI'm sorry for the delay on order #44121. I've escalated this for expedited "
            "shipping and will send tracking within 24 hours. If Friday delivery cannot be met, "
            "reply and I'll process a full refund immediately.\n\nBest regards"
        ),
    },
    {
        "incoming": (
            "Are you free Thursday 2pm IST for a 30-min roadmap sync? Friday 10am also works."
        ),
        "reply": (
            "Thursday 2:00 PM IST works for a 30-minute roadmap sync. I'll send a calendar invite "
            "with a video link shortly."
        ),
    },
]


EVALUATION_SYSTEM_PROMPT = """You are a rigorous email-response quality judge.
Score carefully and return STRICT JSON only. No markdown fences.
Be skeptical of hallucinations and incomplete answers.
"""


def build_generation_messages(
    subject: str,
    body: str,
    retrieved_examples: list[dict[str, Any]],
    response_style: str | None = None,
    intent_hint: str | None = None,
) -> list[dict[str, str]]:
    """Build system / developer / user messages for reply generation."""
    few_shot_block = "\n\n".join(
        f"Example Incoming:\n{ex['incoming']}\nExample Reply:\n{ex['reply']}"
        for ex in FEW_SHOT_EXAMPLES
    )

    retrieved_block_parts: list[str] = []
    for i, ex in enumerate(retrieved_examples, start=1):
        retrieved_block_parts.append(
            f"[Example {i} | similarity={ex.get('score', 0):.3f}]\n"
            f"Subject: {ex.get('subject', '')}\n"
            f"Incoming:\n{ex.get('body', '')}\n"
            f"Historical Reply:\n{ex.get('response', '')}\n"
            f"Intent: {ex.get('intent', '')} | Style: {ex.get('response_style', '')}"
        )
    retrieved_block = "\n\n".join(retrieved_block_parts) or "(No retrieved examples)"

    style_line = f"Preferred response style: {response_style}" if response_style else ""
    intent_line = f"Detected/known intent hint: {intent_hint}" if intent_hint else ""

    user_prompt = f"""Compose a professional reply to the following email.

{style_line}
{intent_line}

=== FEW-SHOT EXAMPLES ===
{few_shot_block}

=== RETRIEVED HISTORICAL EXAMPLES (grounding) ===
{retrieved_block}

=== INCOMING EMAIL ===
Subject: {subject}

{body}

=== EVALUATION INSTRUCTIONS FOR YOUR DRAFT ===
Your reply will be scored on: intent coverage, completeness, tone match, factual grounding,
grammar, readability, and safety. Optimize for those criteria.
"""

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": DEVELOPER_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def build_judge_messages(
    original_email: str,
    ground_truth_reply: str | None,
    generated_reply: str,
    subject: str = "",
) -> list[dict[str, str]]:
    """Build LLM-as-judge messages requesting strict JSON scores."""
    gt = ground_truth_reply or "(No ground-truth reply provided — judge absolute quality.)"
    user = f"""Given the following, evaluate the generated reply.

Original Subject: {subject}

Original Email:
{original_email}

Ground Truth Reply:
{gt}

Generated Reply:
{generated_reply}

Evaluate:
- Intent Match
- Coverage (all questions answered)
- Correctness
- Professionalism
- Helpfulness
- Tone
- Grammar
- Hallucination (10 = no invented facts; 1 = severe hallucination)

Return STRICT JSON with this exact schema:
{{
  "intent": <1-10>,
  "tone": <1-10>,
  "coverage": <1-10>,
  "grammar": <1-10>,
  "hallucination": <1-10>,
  "overall": <1-10>,
  "correctness": <1-10>,
  "professionalism": <1-10>,
  "helpfulness": <1-10>,
  "completeness": <1-10>,
  "reason": "<concise explanation of the scores>"
}}
"""
    return [
        {"role": "system", "content": EVALUATION_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
