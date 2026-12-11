from __future__ import annotations


def build_vlm_prompt(
    stt_text: str,
    *,
    base_prompt_template: str,
    question_prefix: str = "User question (from speech):",
) -> str:
    question = " ".join(str(stt_text or "").strip().split())
    if not question:
        question = "unknown question"
    prefix = " ".join(str(question_prefix or "").strip().split()) or "User question:"
    body = str(base_prompt_template or "").strip()
    if not body:
        body = "Answer the user's question about the image."
    return f"{prefix} {question}\n\n{body}"
