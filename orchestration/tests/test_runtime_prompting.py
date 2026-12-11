from __future__ import annotations

from apps.runtime.prompting import build_vlm_prompt


def test_build_vlm_prompt_prefixes_stt_text():
    prompt = build_vlm_prompt(
        "where is the door",
        base_prompt_template="Answer using the image.",
        question_prefix="User question (from speech):",
    )
    assert prompt.startswith("User question (from speech): where is the door")
    assert "Answer using the image." in prompt


def test_build_vlm_prompt_handles_empty_transcript():
    prompt = build_vlm_prompt(
        "",
        base_prompt_template="Answer clearly.",
        question_prefix="Q:",
    )
    assert prompt.startswith("Q: unknown question")
