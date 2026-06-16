"""Ollama model factory for the coding agent.

LLM token streaming is enabled so the frontend can display live generation
progress. Each token fires through _TokenStreamHandler into the SSE queue.

think=False disables Gemma4's extended reasoning mode, which dramatically
reduces CPU/RAM usage. Set THINK=True only when you need deeper reasoning
at the cost of much higher compute.
"""

from langchain_core.callbacks import BaseCallbackHandler
from langchain_ollama import ChatOllama

from events import emit

_MODEL = "gemma4:12b"
_BASE_URL = "http://localhost:11434"

# Context window. 4096 halves RAM vs the 8192 default; raise if the model
# starts truncating long codebases.
_NUM_CTX = 4096

# Global flag toggled at runtime via set_think().
_THINK = False


class _TokenStreamHandler(BaseCallbackHandler):
    """Relay each streamed LLM output token to the SSE event queue."""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        if token:
            emit({"type": "token", "content": token})


_HANDLER = _TokenStreamHandler()


def set_think(enabled: bool) -> None:
    """Enable or disable Gemma4's extended thinking (reasoning) mode.

    Args:
        enabled: True to enable thinking, False to disable (default).
    """
    global _THINK
    _THINK = enabled


def get_llm(temperature: float = 0.1) -> ChatOllama:
    """Return a streaming ChatOllama instance for gemma4:12b.

    Args:
        temperature: Sampling temperature. Lower = more deterministic.

    Returns:
        Configured ChatOllama with streaming and token relay active.
    """
    return ChatOllama(
        model=_MODEL,
        base_url=_BASE_URL,
        temperature=temperature,
        num_ctx=_NUM_CTX,
        streaming=True,
        callbacks=[_HANDLER],
        think=_THINK,
    )


def get_coder_llm() -> ChatOllama:
    """Return a low-temperature LLM for deterministic code generation."""
    return get_llm(temperature=0.05)


def get_planner_llm() -> ChatOllama:
    """Return a warmer LLM for planning and review tasks."""
    return get_llm(temperature=0.3)
