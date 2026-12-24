"""LLM access. Everything else depends only on the `LLM` callable, so it can be faked in tests."""

import os
from collections.abc import Callable

LLM = Callable[[str], str]


def openai_llm(model: str | None = None) -> LLM:
    from langchain_openai import ChatOpenAI

    chat = ChatOpenAI(model=model or os.environ["GECE_MODEL"], temperature=0)
    return lambda prompt: str(chat.invoke(prompt).content)


def llm_from_env() -> LLM | None:
    """Return a configured LLM, or None to run in the offline (deterministic) mode."""
    if os.getenv("OPENAI_API_KEY") and os.getenv("GECE_MODEL"):
        return openai_llm()
    return None
