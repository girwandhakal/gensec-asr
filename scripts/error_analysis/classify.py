"""Map Universal Dependencies POS tags to linguistic error categories."""

from __future__ import annotations

POS_TO_CLASS: dict[str, str] = {
    "NOUN": "content",
    "PROPN": "content",
    "VERB": "content",
    "ADJ": "content",
    "ADV": "content",
    "NUM": "content",
    "DET": "function",
    "PRON": "function",
    "ADP": "function",
    "CCONJ": "function",
    "SCONJ": "function",
    "AUX": "function",
    "PART": "function",
    "INTJ": "discourse_filler",
    "X": "other",
    "SYM": "other",
    "PUNCT": "other",
    "SPACE": "other",
    "": "other",
}

STANDARD_FILLERS: frozenset[str] = frozenset({"mm", "um", "uh", "mhm", "hmm", "hm", "mhmm"})

LENGTH_BUCKETS: tuple[tuple[str, int, int | None], ...] = (
    ("1 word", 1, 1),
    ("2 words", 2, 2),
    ("3-5 words", 3, 5),
    ("6-10 words", 6, 10),
    ("11+ words", 11, None),
)


def broad_class(pos_tag: str) -> str:
    """Map a UD POS tag to content, function, discourse_filler, or other."""
    return POS_TO_CLASS.get(pos_tag, "other")


def collapsed_class(category: str) -> str:
    """Collapse discourse_filler into function_or_filler for 2-way comparisons."""
    if category == "content":
        return "content"
    if category in ("function", "discourse_filler"):
        return "function_or_filler"
    return "other"


def length_bucket(word_count: int) -> str:
    """Bucket a reference utterance word count using the evaluation bins."""
    for label, low, high in LENGTH_BUCKETS:
        if word_count >= low and (high is None or word_count <= high):
            return label
    return "0 words"
