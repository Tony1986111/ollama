"""Planner node: decompose a user query into per-file sub-tasks.

Calls the LLM once and expects a JSON array describing which files to
create or edit. Emits progress events throughout so the frontend can
display the planning phase in real time.
"""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from events import emit
from models import get_planner_llm
from state import MainState, SubTask

_SYSTEM = """You are a senior software architect.
The user will give you a coding task. Analyse it and decide which files need
to be created or modified. Then output ONLY a valid JSON array — no prose,
no markdown fences — using exactly this schema:

[
  {
    "file_path": "<path relative to the working directory>",
    "description": "<precise description of what to implement in this file>"
  }
]

Rules:
- One object per file. Never merge two distinct files into one entry.
- file_path must be a concrete path, e.g. "src/utils/math.py".
- description must be specific enough to implement without further context."""


def planner_node(state: MainState) -> dict:
    """Decompose the user query into one SubTask per file.

    Args:
        state: Main graph state containing the user query.

    Returns:
        Dict with a 'tasks' key holding the list of SubTask dicts.

    Raises:
        json.JSONDecodeError: If the LLM response cannot be parsed as JSON.
    """
    emit({"type": "node_start", "node": "planner",
          "msg": "Analysing query and planning file tasks…"})

    llm = get_planner_llm()
    emit({"type": "llm_start", "node": "planner",
          "msg": "Decomposing request into per-file sub-tasks…"})

    response = llm.invoke([
        SystemMessage(content=_SYSTEM),
        HumanMessage(content=f"Coding task:\n{state['query']}"),
    ])
    emit({"type": "llm_done", "node": "planner"})

    raw = response.content.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1].lstrip("json").strip() if len(parts) > 1 else raw

    parsed: list[dict] = json.loads(raw)

    tasks: list[SubTask] = [
        SubTask(
            file_path=item["file_path"],
            description=item["description"],
            original_query=state["query"],
            current_query=item["description"],
        )
        for item in parsed
    ]

    emit({
        "type": "tasks_planned",
        "count": len(tasks),
        "files": [t["file_path"] for t in tasks],
        "descriptions": {t["file_path"]: t["description"] for t in tasks},
    })
    return {"tasks": tasks}
