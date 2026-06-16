"""Coder node: write or edit a file using bound tools.

Implements a ReAct-style loop within the subgraph:
  coder → (tool calls?) → ToolNode → coder → … → reviewer

Emits detailed events at each stage so the frontend can track LLM generation,
planned tool calls, and revision rounds in real time.
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from events import emit
from models import get_coder_llm
from state import SubgraphState
from tools import ALL_TOOLS

_SYSTEM = """You are an expert software engineer. Your job is to implement
a specific coding task for a single file.

Workflow:
1. If the file already exists, call read_file first to understand current content.
2. Implement the task fully and correctly.
3. Call write_file to save the result. This is mandatory — always end with write_file.
4. Optionally call check_python_syntax or run_python_snippet to verify.

Write production-quality code: correct, clean, well-documented."""


def coder_node(state: SubgraphState) -> dict:
    """Invoke the LLM with tools to implement or revise a file.

    On the first call, builds the initial prompt from the task. On subsequent
    calls after tool execution, reuses message history. When called after a
    failed review, appends the reviewer critique before re-invoking.

    Args:
        state: Current subgraph state.

    Returns:
        Dict updating 'messages' (delta only), 'code_written', 'iterations',
        and clearing 'review_feedback' after it has been consumed.
    """
    llm = get_coder_llm().bind_tools(ALL_TOOLS)
    task = state["task"]
    existing = state.get("messages", [])
    feedback = state.get("review_feedback", "")
    iter_num = state.get("iterations", 0) + 1

    if feedback:
        emit({
            "type": "revision",
            "node": "coder",
            "file": task["file_path"],
            "iteration": iter_num,
            "feedback": feedback[:400],
        })
        delta = [HumanMessage(content=f"Review feedback — please fix:\n\n{feedback}")]
        context = existing + delta
    elif not existing:
        emit({
            "type": "node_start",
            "node": "coder",
            "file": task["file_path"],
            "iteration": iter_num,
            "msg": f"Writing {task['file_path']} (iteration {iter_num})…",
        })
        delta = [
            SystemMessage(content=_SYSTEM),
            HumanMessage(
                content=(
                    f"File to create/edit: {task['file_path']}\n\n"
                    f"Task: {task['current_query']}\n\n"
                    f"Original request:\n{task['original_query']}"
                )
            ),
        ]
        context = delta
    else:
        # Returning from tool execution: continue conversation as-is.
        emit({
            "type": "coder_continue",
            "node": "coder",
            "file": task["file_path"],
            "msg": "Continuing after tool execution…",
        })
        delta = []
        context = existing

    emit({
        "type": "llm_start",
        "node": "coder",
        "file": task["file_path"],
        "iteration": iter_num,
        "msg": f"LLM generating code for {task['file_path']}…",
    })
    response: AIMessage = llm.invoke(context)
    emit({"type": "llm_done", "node": "coder", "file": task["file_path"]})

    # Report the tool calls the LLM decided to make (before ToolNode executes them).
    for call in getattr(response, "tool_calls", []):
        args = call.get("args", {})
        preview = {
            k: (v[:60] + "…" if isinstance(v, str) and len(v) > 60 else v)
            for k, v in args.items()
            if k != "content"  # omit full file content
        }
        emit({
            "type": "planned_tool",
            "tool": call["name"],
            "args_preview": preview,
            "file": task["file_path"],
        })

    code_written = state.get("code_written", "")
    for call in getattr(response, "tool_calls", []):
        if call["name"] == "write_file":
            code_written = call["args"].get("content", code_written)

    return {
        "messages": delta + [response],
        "code_written": code_written,
        "review_feedback": "",
        "iterations": iter_num,
    }


def route_after_coder(state: SubgraphState) -> str:
    """Route to tool executor if there are pending tool calls, else to reviewer.

    Args:
        state: Current subgraph state after the coder node ran.

    Returns:
        "tools" or "reviewer".
    """
    last: AIMessage = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"
    return "reviewer"
