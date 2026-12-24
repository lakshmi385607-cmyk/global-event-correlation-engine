import pytest
from fastapi.testclient import TestClient

from gece.api import create_app
from gece.assess import assess
from gece.classify import classify, classify_keywords
from gece.correlate import clusters, correlate
from gece.grounding import groundedness, invalid_citations
from gece.models import Category, Event
from gece.prompt_bench import run, variants
from gece.retrieval import EventIndex
from gece.store import load_events


@pytest.fixture
def index():
    return EventIndex(load_events())


def test_keyword_classifier():
    assert classify_keywords("Military blockade of the strait") is Category.GEOPOLITICAL
    assert classify_keywords("Bond yields climb") is Category.FINANCIAL
    assert classify_keywords("A quiet afternoon") is Category.OTHER


def test_malformed_llm_label_falls_back():
    event = Event(id="x", timestamp="2030-01-01T00:00:00Z", title="Inflation rises")
    assert classify(event, lambda _: "I think it is...") is Category.ECONOMIC
    assert classify(event, lambda _: "Financial.") is Category.FINANCIAL


def test_links_follow_time_and_window(index):
    times = {e.id: e.timestamp for e in index.events}
    links = correlate(index, window_hours=48)
    assert links
    assert all(times[x.source] <= times[x.target] and x.lag_hours <= 48 for x in links)
    assert (links[0].source, links[0].target) == ("e1", "e2")


def test_unrelated_stories_stay_separate(index):
    groups = clusters(index.events, correlate(index))
    assert {"e6", "e7"} in [set(g) for g in groups]


def test_assessment_is_grounded_and_ranked(index):
    a = assess(index, "oil shipping through the strait")
    assert a.citations and a.groundedness == 1.0
    assert a.risk > assess(index, "Kestria election").risk


def test_no_match(index):
    a = assess(index, "zebra")
    assert a.risk == 0 and a.citations == []


def test_hallucination_checks():
    src = ["Oil futures jump after the strait closure"]
    assert groundedness("Oil futures jump.", src) == 1
    assert groundedness("Aliens landed yesterday.", src) == 0
    assert invalid_citations("Up [e1], down [e99].", {"e1"}) == ["e99"]


def test_prompt_benchmark(index):
    assert len(variants()) == 48
    good = run(index, ["oil shipping"], lambda _: "Oil tankers halted [e1].", repeats=2)
    bad = run(index, ["oil shipping"], lambda _: "Aliens landed [e99].", repeats=2)
    assert good[0].overall > bad[0].overall
    assert bad[0].citation_validity == 0


def test_api():
    client = TestClient(create_app())
    assert len(client.get("/events").json()) == 7
    assert client.get("/correlations").json()
    assert client.get("/assess", params={"q": "oil prices"}).status_code == 200
    new = {"id": "e8", "timestamp": "2030-03-22T00:00:00Z", "title": "Tariffs on exports"}
    assert client.post("/events", json=new).json()["category"] == "economic"
    assert client.post("/events", json=new).status_code == 409
    assert TestClient(create_app([])).get("/clusters").status_code == 409
