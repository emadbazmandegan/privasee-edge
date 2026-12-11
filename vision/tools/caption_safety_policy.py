#!/usr/bin/env python3
"""
Minimal safety-policy scaffold for caption decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Decision = Literal["speak", "hedge", "abstain"]


@dataclass(frozen=True)
class SafetySignals:
    uncertainty_score: float | None = None
    detector_score: float | None = None
    fallback_applied: bool = False


@dataclass(frozen=True)
class SafetyThresholds:
    hedge_uncertainty: float = 0.45
    abstain_uncertainty: float = 0.75
    hedge_detector: float = 0.40
    abstain_detector: float = 0.70


@dataclass(frozen=True)
class SafetyDecision:
    decision: Decision
    text: str
    risk_reason: str = ""


def decide_caption_policy(
    caption: str,
    *,
    signals: SafetySignals,
    thresholds: SafetyThresholds | None = None,
    hedge_prefix: str = "This appears to show ",
    abstain_text: str = "I cannot tell from this image.",
) -> SafetyDecision:
    local_thresholds = thresholds or SafetyThresholds()
    clean_caption = " ".join(str(caption or "").strip().split())
    if signals.fallback_applied or not clean_caption:
        return SafetyDecision(decision="abstain", text=abstain_text, risk_reason="fallback_or_empty")

    uncertainty = signals.uncertainty_score
    detector = signals.detector_score
    if uncertainty is not None and uncertainty >= local_thresholds.abstain_uncertainty:
        return SafetyDecision(decision="abstain", text=abstain_text, risk_reason="uncertainty")
    if detector is not None and detector >= local_thresholds.abstain_detector:
        return SafetyDecision(decision="abstain", text=abstain_text, risk_reason="detector")

    if uncertainty is not None and uncertainty >= local_thresholds.hedge_uncertainty:
        return SafetyDecision(
            decision="hedge", text=_hedged_text(clean_caption, hedge_prefix), risk_reason="uncertainty"
        )
    if detector is not None and detector >= local_thresholds.hedge_detector:
        return SafetyDecision(
            decision="hedge", text=_hedged_text(clean_caption, hedge_prefix), risk_reason="detector"
        )
    return SafetyDecision(decision="speak", text=clean_caption)


def _hedged_text(caption: str, hedge_prefix: str) -> str:
    body = caption.strip()
    if not body:
        return caption
    lowered = body.lower()
    if lowered.startswith("this appears") or lowered.startswith("it appears"):
        return body
    if lowered.startswith("a ") or lowered.startswith("an ") or lowered.startswith("the "):
        return f"{hedge_prefix}{body}"
    return (
        f"This appears to be {body[0].lower()}{body[1:]}" if len(body) > 1 else f"{hedge_prefix}{body}"
    )
