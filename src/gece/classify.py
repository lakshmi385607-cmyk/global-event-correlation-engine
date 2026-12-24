import re

from .llm import LLM
from .models import Category, Event

KEYWORDS: dict[Category, set[str]] = {
    Category.FINANCIAL: {
        "stock", "stocks", "shares", "bond", "bonds", "yield", "yields", "bank", "equity",
        "equities", "futures", "currency", "selloff", "liquidity", "default", "credit",
    },
    Category.GEOPOLITICAL: {
        "sanctions", "border", "military", "treaty", "election", "conflict", "embargo",
        "ceasefire", "strait", "diplomatic", "troops", "coup", "blockade",
    },
    Category.ECONOMIC: {
        "inflation", "gdp", "unemployment", "tariff", "tariffs", "exports", "imports",
        "manufacturing", "recession", "prices", "supply", "wages", "output",
    },
}

PROMPT = """Classify the event into exactly one label: financial, geopolitical, economic, other.
Reply with the label only.

Event: {text}"""


def classify_keywords(text: str) -> Category:
    tokens = re.findall(r"[a-z]+", text.lower())
    hits = {cat: sum(t in words for t in tokens) for cat, words in KEYWORDS.items()}
    best = max(hits, key=hits.get)
    return best if hits[best] else Category.OTHER


def classify(event: Event, llm: LLM | None = None) -> Category:
    if event.category:
        return event.category
    if llm:
        reply = llm(PROMPT.format(text=event.text)).strip().lower().strip(".")
        if reply in {c.value for c in Category}:
            return Category(reply)
    return classify_keywords(event.text)  # also the fallback for malformed LLM replies
