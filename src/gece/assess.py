"""Retrieval-augmented risk assessment."""

from .grounding import cited_ids, groundedness
from .llm import LLM
from .models import Assessment, Event
from .retrieval import EventIndex

PROMPT = """Use only the events below. Cite each claim with its event id in square brackets.
If the events do not answer the question, say so.

{context}

Question: {query}"""


def format_context(events: list[Event]) -> str:
    return "\n".join(f"[{e.id}] {e.timestamp:%Y-%m-%d} {e.text}" for e in events)


def risk_score(hits: list[tuple[Event, float]]) -> float:
    """Relevance-weighted mean severity of the retrieved events."""
    total = sum(s for _, s in hits)
    return sum(e.severity * s for e, s in hits) / total if total else 0.0


def risk_level(score: float) -> str:
    return "high" if score >= 0.7 else "medium" if score >= 0.4 else "low"


def assess(index: EventIndex, query: str, k: int = 4, llm: LLM | None = None) -> Assessment:
    hits = index.search(query, k)
    events = [e for e, _ in hits]
    if not events:
        summary = "No relevant events found."
    elif llm:
        summary = llm(PROMPT.format(context=format_context(events), query=query))
    else:
        summary = " ".join(f"{e.title} [{e.id}]." for e in events)
    allowed = {e.id for e in events}
    score = risk_score(hits)
    return Assessment(
        query=query,
        risk=score,
        level=risk_level(score),
        summary=summary,
        citations=[c for c in cited_ids(summary) if c in allowed],
        groundedness=groundedness(summary, [e.text for e in events]),
    )
