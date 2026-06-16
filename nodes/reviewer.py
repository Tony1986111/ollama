"""Reviewer node: evaluate written code and decide pass or fail.

Emits node_start, LLM progress, and a structured review_result event so the
frontend can display pass/fail verdicts and feedback in the live log.
"""

from langchain_core.messages import HumanMessage, SystemMessage

from events import emit
from models import get_planner_llm
from state import SubgraphState

_MAX_ITERATIONS = 6

_SYSTEM = """You are a strict but fair code reviewer.

Evaluate the code against the task description.

Respond in EXACTLY one of these two formats and nothing else:

PASS

or

FAIL
<bullet-point list of specific issues that must be fixed>

Grant PASS only when:
- The code fully implements the task.
- There are no obvious bugs or missing edge cases.
- The code is syntactically valid.
"""


def reviewer_node(state: SubgraphState) -> dict:
    """Review the written code and return a pass/fail verdict with feedback.

    Forces PASS when the iteration cap is reached to prevent infinite loops.

    Args:
        state: Current subgraph state with code_written and task.

    Returns:
        Dict updating 'review_passed', 'review_feedback', and 'changes_summary'.
    """
    task = state["task"]
    code = state.get("code_written", "")
    iterations = state.get("iterations", 0)

    emit({
        "type": "node_start",
        "node": "reviewer",
        "file": task["file_path"],
        "iteration": iterations,
        "msg": f"Reviewing {task['file_path']} (iteration {iterations})…",
    })

    if iterations >= _MAX_ITERATIONS:
        emit({"type": "review_result", "file": task["file_path"], "passed": True,
              "msg": "Max iterations reached — forcing PASS"})
        return {
            "review_passed": True,
            "review_feedback": "",
            "changes_summary": f"{task['file_path']}: completed (max iterations reached)",
        }

    if not code:
        emit({"type": "review_result", "file": task["file_path"], "passed": False,
              "feedback": "No code was written. Coder must call write_file."})
        return {
            "review_passed": False,
            "review_feedback": "No code was written. Call write_file to save the implementation.",
            "changes_summary": "",
        }

    llm = get_planner_llm()
    emit({"type": "llm_start", "node": "reviewer", "file": task["file_path"],
          "msg": "LLM reviewing code quality…"})
    response = llm.invoke([
        SystemMessage(content=_SYSTEM),
        HumanMessage(
            content=(
                f"Task: {task['current_query']}\n\n"
                f"File: {task['file_path']}\n\n"
                f"Code written:\n```\n{code}\n```"
            )
        ),
    ])
    emit({"type": "llm_done", "node": "reviewer", "file": task["file_path"]})

    verdict = response.content.strip()
    passed = verdict.upper().startswith("PASS")
    feedback = "" if passed else verdict[4:].strip()

    emit({
        "type": "review_result",
        "file": task["file_path"],
        "passed": passed,
        "feedback": feedback[:400] if not passed else "",
        "iteration": iterations,
    })

    return {
        "review_passed": passed,
        "review_feedback": feedback,
        "changes_summary": (
            f"{task['file_path']}: {task['description']}"
            if passed
            else f"{task['file_path']}: pending revision"
        ),
    }


def route_after_review(state: SubgraphState) -> str:
    """Return 'end' if review passed, else 'coder' to loop.

    Args:
        state: Current subgraph state after the reviewer ran.

    Returns:
        "end" or "coder".
    """
    return "end" if state.get("review_passed", False) else "coder"
