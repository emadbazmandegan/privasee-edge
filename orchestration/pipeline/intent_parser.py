"""
Intent Parser — Vision Assist
Maps STT transcription to a structured command for path dispatch.

Supported intents:
  DESCRIBE   — "what do I see", "describe", "what's around me"
  FIND       — "find the X", "where is the X", "locate X"
  COUNT_PEOPLE — "how many people do you see"
  PATH_CLEAR — "is in front of me empty to walk", "is the path clear"
  READ       — "read this", "what does it say", "read the sign"
  WHO        — "who is this", "who's there"
  STOP       — "stop", "quiet", "mute"
  RESUME     — "resume", "continue"
"""

import re
from dataclasses import dataclass
from typing import Optional


class Intent:
    DESCRIBE = "describe"
    FIND = "find"
    COUNT_PEOPLE = "count_people"
    PATH_CLEAR = "path_clear"
    READ = "read"
    WHO = "who"
    STOP = "stop"
    RESUME = "resume"
    UNKNOWN = "unknown"


@dataclass
class ParsedIntent:
    intent: str
    target: Optional[str] = None  # for FIND: the object name


_PATTERNS = [
    (
        Intent.COUNT_PEOPLE,
        [
            r"how many (people|persons) (do )?(you )?see( right now| now| currently)?",
            r"count (the )?(people|persons)",
            r"how many (people|persons) are (there|ahead|in front)",
        ],
    ),
    (
        Intent.PATH_CLEAR,
        [
            r"is (in\s*)?(front|infront|infornt) of me (empty|clear) to walk",
            r"is informed of me (empty|clear) to walk",
            r"is (the )?path (ahead|in front|clear)",
            r"can i walk (ahead|forward|straight)",
            r"is it safe to walk (ahead|forward|straight)",
        ],
    ),
    (
        Intent.DESCRIBE,
        [
            r"what do (i|you) see",
            r"describe",
            r"what'?s around",
            r"what'?s happening",
            r"what is happening",
            r"what('s| is) (in front|ahead|there)",
            r"look around",
            r"scene",
        ],
    ),
    (
        Intent.FIND,
        [
            r"find (the |a )?(?P<target>.+)",
            r"where is (the |a )?(?P<target>.+)",
            r"locate (the |a )?(?P<target>.+)",
            r"where'?s (the |a )?(?P<target>.+)",
        ],
    ),
    (
        Intent.READ,
        [
            r"read (this|it|the sign|the label|the text)",
            r"what does it say",
            r"what('s| is) (written|on the sign|on the label)",
            r"read",
        ],
    ),
    (
        Intent.WHO,
        [
            r"who is (this|that|there)",
            r"who'?s (this|that|there)",
            r"do (i|you) know (this|that) person",
        ],
    ),
    (
        Intent.STOP,
        [
            r"\bstop\b",
            r"\bquiet\b",
            r"\bmute\b",
            r"shut up",
        ],
    ),
    (
        Intent.RESUME,
        [
            r"\bresume\b",
            r"\bresum\b",
            r"\bcontinue\b",
            r"start again",
        ],
    ),
]


_FIND_STRIP_RE = re.compile(r"[\s\.,!\?]+$")
_FILLER_RE = re.compile(r"\b(please|now|for me|over there)\b")


def _clean_find_target(target: Optional[str]) -> Optional[str]:
    if not target:
        return None
    cleaned = target.strip()
    cleaned = _FIND_STRIP_RE.sub("", cleaned)
    cleaned = _FILLER_RE.sub("", cleaned).strip()
    return cleaned or None


def parse_intent(text: str) -> ParsedIntent:
    text = text.lower().strip()

    for intent, patterns in _PATTERNS:
        for pattern in patterns:
            m = re.search(pattern, text)
            if m:
                target = None
                if intent == Intent.FIND:
                    target = _clean_find_target(m.groupdict().get("target"))
                return ParsedIntent(intent=intent, target=target)

    return ParsedIntent(intent=Intent.UNKNOWN)
