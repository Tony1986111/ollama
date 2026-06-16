"""Aggregator node: collect all task results and write the final answer.

Called once all parallel file-worker subgraphs have completed. Emits
progress events so the frontend can show the final summary phase.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from events import emit
from models import get_planner_llm
from state import MainState

_SYSTEM = """You are a helpful assistant summarising completed coding work.
Given the original user request and a structured list of file changes,
write a clear, friendly summary that:
- Confirms what was built and where the files are located.
- Briefly explains the architecture or design choices if relevant.
- Tells the user how to run or use the result.
Keep the summary concise (under 200 words)."""


def aggregator_node(state: MainState) -> dict:
    """Summarise all completed task results into a single final answer.

    Args:
        state: Main graph state with all task_results populated.

    Returns:
        Dict with 'final_answer' containing the user-facing summary.
    """
    results = state.get("task_results", [])
    query = state["query"]

    emit({
        "type": "node_start",
        "node": "aggregator",
        "file_count": len(results),
        "msg": f"Aggregating results for {len(results)} file(s)…",
    })

    changes_lines = [
        f"- {r['file_path']}: {r['changes_summary']}"
        for r in results
    ]
    changes_block = "\n".join(changes_lines) or "(no files reported)"

    preview_lines = [
        f"### {r['file_path']}\n```\n{r['content_preview']}\n```"
        for r in results
        if r.get("content_preview")
    ]
    preview_block = "\n\n".join(preview_lines)

    llm = get_planner_llm()
    emit({"type": "llm_start", "node": "aggregator",
          "msg": "LLM generating final summary…"})
    response = llm.invoke([
        SystemMessage(content=_SYSTEM),
        HumanMessage(
            content=(
                f"Original request:\n{query}\n\n"
                f"Files changed:\n{changes_block}\n\n"
                f"Code previews:\n{preview_block}"
            )
        ),
    ])
    emit({"type": "llm_done", "node": "aggregator"})

    return {"final_answer": response.content.strip()}
