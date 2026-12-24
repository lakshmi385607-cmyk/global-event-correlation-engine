import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .models import Event


class EventIndex:
    """TF-IDF index over events. Vectors are L2-normalised, so dot product is cosine."""

    def __init__(self, events: list[Event]):
        if not events:
            raise ValueError("cannot index an empty event list")
        self.events = events
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = self._vectorizer.fit_transform([e.text for e in events])

    def similarity_matrix(self) -> np.ndarray:
        return (self._matrix @ self._matrix.T).toarray()

    def search(self, query: str, k: int = 5) -> list[tuple[Event, float]]:
        scores = (self._matrix @ self._vectorizer.transform([query]).T).toarray().ravel()
        order = np.argsort(-scores)[:k]
        return [(self.events[i], float(scores[i])) for i in order if scores[i] > 0]
