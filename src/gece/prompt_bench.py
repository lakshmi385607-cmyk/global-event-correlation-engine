"""Prompt-variation benchmark.

Builds a 4 x 3 x 2 x 2 grid (48 prompts) and scores each on grounding, citation validity
and consistency across repeated runs.

    python -m gece.prompt_bench            # needs OPENAI_API_KEY and GECE_MODEL
"""

import json
from dataclasses import asdict, dataclass
from itertools import product
from statistics import mean

from .assess import format_context
from .grounding import cited_ids, content_words, groundedness, invalid_citations
from .llm import LLM, llm_from_env
from .retrieval import EventIndex

ROLES = {
    "none": "",
    "analyst": "You are a geopolitical risk analyst. ",
    "economist": "You are a macroeconomist. ",
    "auditor": "You are a sceptical fact-checker. ",
}
GROUNDING = {
    "loose": "Answer using the events.",
    "strict": "Use only facts stated in the events.",
    "abstain": "Use only facts stated in the events, and say so if they are insufficient.",
}
FORMATS = {"prose": "Write at most three sentences.", "bullets": "Write at most three bullets."}
CITING = {"plain": "Cite event ids in [brackets].", "each": "End every sentence with an [id]."}


@dataclass
class Result:
    variant: str
    groundedness: float
    citation_validity: float
    consistency: float

    @property
    def overall(self) -> float:
        return mean((self.groundedness, self.citation_validity, self.consistency))


def variants() -> dict[str, str]:
    return {
        "/".join(keys): (
            f"{ROLES[keys[0]]}{GROUNDING[keys[1]]} {FORMATS[keys[2]]} {CITING[keys[3]]}"
            "\n\n{context}\n\nQuestion: {query}"
        )
        for keys in product(ROLES, GROUNDING, FORMATS, CITING)
    }


def consistency(answers: list[str]) -> float:
    """Mean pairwise Jaccard overlap of content words."""
    sets = [content_words(a) for a in answers]
    pairs = [(a, b) for i, a in enumerate(sets) for b in sets[i + 1 :]]
    return mean(len(a & b) / len(a | b) if a | b else 1.0 for a, b in pairs) if pairs else 1.0


def run(index: EventIndex, queries: list[str], llm: LLM, repeats: int = 3) -> list[Result]:
    results = []
    for name, template in variants().items():
        g, c, k = [], [], []
        for query in queries:
            events = [e for e, _ in index.search(query)]
            prompt = template.format(context=format_context(events), query=query)
            answers = [llm(prompt) for _ in range(repeats)]
            for a in answers:
                cited = cited_ids(a)
                bad = invalid_citations(a, {e.id for e in events})
                g.append(groundedness(a, [e.text for e in events]))
                c.append(1 - len(bad) / len(cited) if cited else 0.0)
            k.append(consistency(answers))
        results.append(Result(name, mean(g), mean(c), mean(k)))
    return sorted(results, key=lambda r: -r.overall)


if __name__ == "__main__":
    from .store import load_events

    model = llm_from_env()
    if model is None:
        raise SystemExit("Set OPENAI_API_KEY and GECE_MODEL to run the benchmark.")
    questions = ["What is the risk to oil shipping?", "How are bond markets reacting?"]
    for r in run(EventIndex(load_events()), questions, model):
        print(json.dumps({**asdict(r), "overall": r.overall}))
