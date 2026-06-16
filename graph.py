"""Main orchestration graph: plan → fan-out → aggregate.

Flow:
  1. planner   — LLM decomposes the query into one SubTask per file.
  2. fan_out   — conditional edge that emits one Send() per task, launching
                 parallel file_worker nodes.
  3. file_worker — each runs the coder ↔ reviewer subgraph to completion.
  4. aggregator — all results converge here; produces the final answer.

The fan-out uses LangGraph's Send API so each file is processed in
parallel and results are safely merged via the operator.add reducer.
"""

from langgraph.graph import END, StateGraph
from langgraph.types import Send

from nodes.aggregator import aggregator_node
from nodes.planner import planner_node
from state import MainState, SubgraphState
from subgraph import run_subgraph_node


def _fan_out(state: MainState) -> list[Send]:
    """Emit one Send per planned task to fan out across file workers.

    Args:
        state: Main graph state with 'tasks' populated by the planner.

    Returns:
        List of Send objects, each targeting 'file_worker' with a fresh
        SubgraphState initialised for that task.
    """
    return [
        Send(
            "file_worker",
            SubgraphState(
                task=task,
                messages=[],
                code_written="",
                review_feedback="",
                review_passed=False,
                iterations=0,
                changes_summary="",
            ),
        )
        for task in state["tasks"]
    ]


def build_main_graph():
    """Build and compile the top-level coding-agent graph.

    Returns:
        Compiled LangGraph ready to accept a MainState with a 'query'.
    """
    g = StateGraph(MainState)

    g.add_node("planner", planner_node)
    g.add_node("file_worker", run_subgraph_node)
    g.add_node("aggregator", aggregator_node)

    g.set_entry_point("planner")

    # Fan out: one file_worker invocation per planned task (parallel).
    g.add_conditional_edges("planner", _fan_out, ["file_worker"])

    # All file_workers converge at the aggregator once complete.
    g.add_edge("file_worker", "aggregator")
    g.add_edge("aggregator", END)

    return g.compile()
