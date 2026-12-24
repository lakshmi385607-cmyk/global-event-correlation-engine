from fastapi import FastAPI, HTTPException, Query

from .assess import assess
from .classify import classify
from .correlate import clusters, correlate
from .llm import llm_from_env
from .models import Assessment, Event, Link
from .retrieval import EventIndex
from .store import load_events


def create_app(events: list[Event] | None = None) -> FastAPI:
    app = FastAPI(title="Global Event Correlation Engine")
    llm = llm_from_env()

    def prepare(items: list[Event]) -> dict[str, Event]:
        return {e.id: e.model_copy(update={"category": classify(e, llm)}) for e in items}

    store = prepare(load_events() if events is None else events)

    def index() -> EventIndex:
        if not store:
            raise HTTPException(409, "no events loaded")
        return EventIndex(list(store.values()))

    @app.get("/events")
    def list_events() -> list[Event]:
        return list(store.values())

    @app.post("/events", status_code=201)
    def add_event(event: Event) -> Event:
        if event.id in store:
            raise HTTPException(409, f"event {event.id} already exists")
        store.update(prepare([event]))
        return store[event.id]

    @app.get("/correlations")
    def get_correlations(min_score: float = Query(0.08, ge=0, le=1)) -> list[Link]:
        return correlate(index(), min_score=min_score)

    @app.get("/clusters")
    def get_clusters() -> list[list[str]]:
        return clusters(list(store.values()), correlate(index()))

    @app.get("/assess")
    def get_assessment(q: str = Query(min_length=3), k: int = Query(4, ge=1, le=20)) -> Assessment:
        return assess(index(), q, k, llm)

    return app


app = create_app()
