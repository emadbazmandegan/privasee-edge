from __future__ import annotations

from pipeline.intent_parser import Intent, parse_intent


def test_find_target_strips_filler_words():
    result = parse_intent("find the door please")
    assert result.intent == Intent.FIND
    assert result.target == "door"


def test_unknown_when_no_command_pattern_matches():
    result = parse_intent("tell me a joke")
    assert result.intent == Intent.UNKNOWN
    assert result.target is None


def test_count_people_command_is_parsed():
    result = parse_intent("how many people you see right now")
    assert result.intent == Intent.COUNT_PEOPLE
    assert result.target is None


def test_path_clear_command_with_typo_is_parsed():
    result = parse_intent("is infornt of me empty to walk")
    assert result.intent == Intent.PATH_CLEAR
    assert result.target is None


def test_path_clear_command_with_stt_word_substitution_is_parsed():
    result = parse_intent("is informed of me empty to walk")
    assert result.intent == Intent.PATH_CLEAR
    assert result.target is None
