# Global Event Correlation Engine

Links financial, geopolitical and economic events, groups them into storylines, and answers
risk questions with cited, grounding-checked summaries.

> Re-implementation. The original project files were lost in a drive failure. The sample events
> are fictional and are not taken from any news source.

## How it works

```
events -> classify -> TF-IDF index -> correlate -> clusters
                           |
                 query -> retrieve -> risk score + summary -> grounding check
```

- **Classification:** an LLM label, with a keyword classifier as fallback.
- **Correlation:** text similarity and shared entities, decayed by time lag. Links always run
  from the earlier to the later event.
- **Risk assessment (RAG):** risk is the relevance-weighted severity of the retrieved events.
  The summary cites event ids, and each sentence is checked against its sources.
- **Prompt benchmark:** 48 prompt variants scored on grounding, citation validity and consistency.

It runs offline by default. Set `OPENAI_API_KEY` and `GECE_MODEL` to use an OpenAI model through
LangChain.

## Run

```bash
pip install -e ".[dev]"          # add ,llm for the LangChain/OpenAI integration
uvicorn gece.api:app --reload    # docs at http://localhost:8000/docs
pytest
```

```bash
curl "localhost:8000/assess?q=oil+shipping+risk"
curl "localhost:8000/correlations?min_score=0.1"
python -m gece.prompt_bench      # makes paid API calls: 48 variants x 2 questions x 3 repeats
```

To use your own data, point `GECE_EVENTS` at a JSON file shaped like `data/sample_events.json`.

## Limitations

- A link means two events are related in text, entities and time. It does not show causation.
- Grounding is a lexical check, so a misleading sentence that reuses source words can pass.
- Events are held in memory, and correlation is quadratic within the time window.
