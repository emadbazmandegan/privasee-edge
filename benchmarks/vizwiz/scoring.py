"""VizWiz VQA accuracy for ten reference answers.

The VizWiz Python evaluation API (Qing Li) is the reference for the
punctuation rules and contraction spellings, including Unicode apostrophes.
See https://vizwiz.org/tasks-and-datasets/vqa/ and POLICIES.md.
"""

import re
from collections.abc import Sequence

METRIC = "vizwiz-vqa-loo-10-v1"
_NUMBERS = {
    word: str(i)
    for i, word in enumerate("zero one two three four five six seven eight nine ten".split())
}
_NUMBERS["none"] = "0"
_PUNCTUATION = ';/[]"{}()=+\\_-<>@' + chr(96) + ",?!"
_CONTRACTIONS = {
    "Id’ve": "I’d’ve",
    "Im": "I’m",
    "Ive": "I’ve",
    "I’dve": "I’d’ve",
    "aint": "ain't",
    "arent": "aren't",
    "cant": "can't",
    "couldn'tve": "couldn’t’ve",
    "couldnt": "couldn't",
    "couldnt’ve": "couldn’t’ve",
    "couldve": "could've",
    "didnt": "didn’t",
    "doesnt": "doesn’t",
    "dont": "don’t",
    "hadn'tve": "hadn’t’ve",
    "hadnt": "hadn’t",
    "hadnt’ve": "hadn’t’ve",
    "hasnt": "hasn’t",
    "havent": "haven’t",
    "hed": "he’d",
    "hed’ve": "he’d’ve",
    "hes": "he’s",
    "he’dve": "he’d’ve",
    "howd": "how’d",
    "howll": "how’ll",
    "hows": "how’s",
    "isnt": "isn’t",
    "itd": "it’d",
    "itd’ve": "it’d’ve",
    "itll": "it’ll",
    "it’dve": "it’d’ve",
    "let’s": "let’s",
    "maam": "ma’am",
    "mightnt": "mightn’t",
    "mightnt’ve": "mightn’t’ve",
    "mightn’tve": "mightn’t’ve",
    "mightve": "might’ve",
    "mustnt": "mustn’t",
    "mustve": "must’ve",
    "neednt": "needn’t",
    "notve": "not’ve",
    "oclock": "o’clock",
    "oughtnt": "oughtn’t",
    "ow’s’at": "’ow’s’at",
    "shant": "shan’t",
    "shed’ve": "she’d’ve",
    "she’dve": "she’d’ve",
    "she’s": "she’s",
    "shouldnt": "shouldn’t",
    "shouldnt’ve": "shouldn’t’ve",
    "shouldn’tve": "shouldn’t’ve",
    "shouldve": "should’ve",
    "somebodyd’ve": "somebody’d’ve",
    "somebodyll": "somebody’ll",
    "somebodys": "somebody’s",
    "somebody’d": "somebodyd",
    "somebody’dve": "somebody’d’ve",
    "someoned": "someone’d",
    "someoned’ve": "someone’d’ve",
    "someonell": "someone’ll",
    "someones": "someone’s",
    "someone’dve": "someone’d’ve",
    "somethingd": "something’d",
    "somethingd’ve": "something’d’ve",
    "somethingll": "something’ll",
    "something’dve": "something’d’ve",
    "thats": "that’s",
    "thered": "there’d",
    "thered’ve": "there’d’ve",
    "therere": "there’re",
    "theres": "there’s",
    "there’dve": "there’d’ve",
    "theyd": "they’d",
    "theyd’ve": "they’d’ve",
    "theyll": "they’ll",
    "theyre": "they’re",
    "theyve": "they’ve",
    "they’dve": "they’d’ve",
    "twas": "’twas",
    "wasnt": "wasn’t",
    "wed’ve": "we’d’ve",
    "werent": "weren’t",
    "weve": "we've",
    "we’dve": "we’d’ve",
    "whatll": "what’ll",
    "whatre": "what’re",
    "whats": "what’s",
    "whatve": "what’ve",
    "whens": "when’s",
    "whered": "where’d",
    "wheres": "where's",
    "whereve": "where’ve",
    "whod": "who’d",
    "whod’ve": "who’d’ve",
    "wholl": "who’ll",
    "whos": "who’s",
    "whove": "who've",
    "who’dve": "who’d’ve",
    "whyll": "why’ll",
    "whyre": "why’re",
    "whys": "why’s",
    "wont": "won’t",
    "wouldnt": "wouldn’t",
    "wouldnt’ve": "wouldn’t’ve",
    "wouldn’tve": "wouldn’t’ve",
    "wouldve": "would’ve",
    "yall": "y’all",
    "yall’d’ve": "y’all’d’ve",
    "yall’ll": "y’all’ll",
    "youd": "you’d",
    "youd’ve": "you’d’ve",
    "youll": "you’ll",
    "youre": "you’re",
    "youve": "you’ve",
    "you’dve": "you’d’ve",
    "y’alld’ve": "y’all’d’ve",
    "y’allll": "y’all’ll",
    "y’all’dve": "y’all’d’ve",
    "’ows’at": "’ow’s’at",
    "’ow’sat": "’ow’s’at",
}


def normalize_prediction(value: str) -> str:
    """Only the prediction is normalized. The reference labels are compared verbatim."""
    original = value.replace("\n", " ").replace("\t", " ").strip()
    text = original
    thousands_separator = re.search(r"\d,\d", original)
    for symbol in _PUNCTUATION:
        adjacent_space = symbol + " " in original or " " + symbol in original
        text = text.replace(symbol, "" if thousands_separator or adjacent_space else " ")
    # The API passes re.UNICODE as the substitution count (32).
    text = re.sub(r"\.(?!\d)", "", text, count=32)
    return " ".join(
        _NUMBERS.get(word, _CONTRACTIONS.get(word, word))
        for word in text.lower().split()
        if word not in {"the", "a", "an"}
    )


def count_matches(prediction: str, answers: Sequence[str]) -> int:
    if isinstance(answers, str) or len(answers) != 10 or not all(isinstance(a, str) for a in answers):
        raise ValueError("Expected ten text answers per VizWiz question")
    return answers.count(normalize_prediction(prediction))


def score_from_matches(matches: int) -> float:
    """Mean of ten leave-one-annotator-out scores, simplified for ten votes."""
    if not 0 <= matches <= 10:
        raise ValueError("Match count must be between 0 and 10")
    # With 1–3 matches, each contributes 1/3 in nine of ten folds. At 4+ all folds saturate.
    return min(3 * matches, 10) / 10


def vizwiz_accuracy_single(prediction: str, annotator_answers: Sequence[str]) -> float:
    return score_from_matches(count_matches(prediction, annotator_answers))
