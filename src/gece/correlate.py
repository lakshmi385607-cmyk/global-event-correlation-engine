"""Pairwise event correlation.

score = (w_sim * cosine + w_ent * jaccard) * exp(-lag / tau)

Links run from the earlier to the later event and only within `window_hours`.
"""

import math

from .models import Event, Link
from .retrieval import EventIndex


def jaccard(a: list[str], b: list[str]) -> float:
    x, y = {s.lower() for s in a}, {s.lower() for s in b}
    return len(x & y) / len(x | y) if x | y else 0.0


def correlate(
    index: EventIndex,
    window_hours: float = 168,
    tau_hours: float = 72,
    w_sim: float = 0.5,
    w_ent: float = 0.5,
    min_score: float = 0.08,
) -> list[Link]:
    sim = index.similarity_matrix()
    order = sorted(range(len(index.events)), key=lambda i: index.events[i].timestamp)
    links = []
    for pos, i in enumerate(order):
        for j in order[pos + 1 :]:
            a, b = index.events[i], index.events[j]
            lag = (b.timestamp - a.timestamp).total_seconds() / 3600
            if lag > window_hours:
                break  # events are time-sorted
            overlap = jaccard(a.entities, b.entities)
            score = (w_sim * sim[i, j] + w_ent * overlap) * math.exp(-lag / tau_hours)
            if score >= min_score:
                links.append(
                    Link(
                        source=a.id,
                        target=b.id,
                        score=score,
                        similarity=float(sim[i, j]),
                        entity_overlap=overlap,
                        lag_hours=lag,
                    )
                )
    return sorted(links, key=lambda link: -link.score)


def clusters(events: list[Event], links: list[Link]) -> list[list[str]]:
    """Connected components of the link graph, largest first (union-find)."""
    parent = {e.id: e.id for e in events}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for link in links:
        parent[find(link.source)] = find(link.target)
    groups: dict[str, list[str]] = {}
    for e in events:
        groups.setdefault(find(e.id), []).append(e.id)
    return sorted((g for g in groups.values() if len(g) > 1), key=len, reverse=True)
