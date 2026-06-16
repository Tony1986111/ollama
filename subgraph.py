"""Per-file coding subgraph: coder → tools → reviewer loop.

Each file-level task runs through this subgraph independently. Emits
worker_start and worker_done events, and sets thread-local context so all
events from within the subgraph are tagged with the file path being processed.
"""

from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from events import emit, set_context
from nodes.coder import coder_node, route_after_coder
from nodes.reviewer import reviewer_node, route_after_review
from state import SubgraphState, TaskResult
from tools import ALL_TOOLS

# ─── Subgraph construction ────────────────────────────────────────────────────

def build_subgraph():
    """Build and compile the coder ↔ reviewer subgraph.

    Graph topology:
        coder ──(tool calls?)──► tools ──► coder
              └──(no calls)────► reviewer ──(fail)──► coder
                                          └──(pass)──► END

    Returns:
        Compiled LangGraph subgraph that processes one SubgraphState.
    """
    sg = StateGraph(SubgraphState)

    sg.add_node("coder", coder_node)
    sg.add_node("tools", ToolNode(ALL_TOOLS))
    sg.add_node("reviewer", reviewer_node)

    sg.set_entry_point("coder")

    sg.add_conditional_edges(
        "coder",
        route_after_coder,
        {"tools": "tools", "reviewer": "reviewer"},
    )
    sg.add_edge("tools", "coder")
    sg.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"coder": "coder", "end": END},
    )

    return sg.compile()


_compiled_subgraph = build_subgraph()


# ─── Fan-out worker ───────────────────────────────────────────────────────────

def run_subgraph_node(state: SubgraphState) -> dict:
    """Execute the coding subgraph for one file task.

    Registered as 'file_worker' in the main graph. Sets thread-local context
    so all events emitted during this subgraph run are tagged with the file path.

    Args:
        state: Initial subgraph state delivered by Send() from the fan-out edge.

    Returns:
        Dict with 'task_results' containing a single TaskResult entry.
    """
    task = state["task"]

    # Tag all events from this thread with the file path being processed.
    set_context(file=task["file_path"])

    emit({
        "type": "worker_start",
        "file": task["file_path"],
        "task": task["description"],
        "msg": f"Starting file worker: {task['file_path']}",
    })

    final: SubgraphState = _compiled_subgraph.invoke(state)

    success = final.get("review_passed", False)
    emit({
        "type": "worker_done",
        "file": task["file_path"],
        "success": success,
        "iterations": final.get("iterations", 0),
        "msg": (
            f"✓ {task['file_path']} completed after {final.get('iterations', 0)} iteration(s)"
            if success
            else f"✗ {task['file_path']} did not pass review"
        ),
    })

    result = TaskResult(
        file_path=final["task"]["file_path"],
        changes_summary=final.get("changes_summary", ""),
        content_preview=final.get("code_written", "")[:300],
        success=success,
    )
    return {"task_results": [result]}
