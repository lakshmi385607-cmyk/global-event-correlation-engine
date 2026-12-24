"""Lexical grounding checks for generated summaries.

These are cheap screens. They catch unsupported content and invented citations, but a
sentence can reuse source words and still be wrong.
"""

import re

STOP = set(
    "a an and are as at be by for from has have in into is it its of on or that the this to was "
    "were will with after amid over event events".split()
)
CITATION = re.compile(r"\[([\w-]+)\]")


def content_words(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", CITATION.sub(" ", text).lower())
    return {w for w in words if w not in STOP}


def groundedness(answer: str, sources: list[str], threshold: float = 0.6) -> float:
    """Fraction of sentences whose content words mostly appear in a single source."""
    pool = [content_words(s) for s in sources]
    sentences = [w for s in re.split(r"(?<=[.!?])\s+", answer) if (w := content_words(s))]
    if not sentences or not pool:
        return 0.0
    ok = sum(max(len(w & src) / len(w) for src in pool) >= threshold for w in sentences)
    return ok / len(sentences)


def cited_ids(answer: str) -> list[str]:
    return list(dict.fromkeys(CITATION.findall(answer)))


def invalid_citations(answer: str, allowed: set[str]) -> list[str]:
    return [c for c in cited_ids(answer) if c not in allowed]
