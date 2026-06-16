"""State type definitions for the coding agent graph.

Defines the shared state schemas for both the main orchestration graph
and the per-file coding subgraph. Uses LangGraph reducer annotations
so parallel fan-out nodes can safely append to lists.
"""

import operator
from typing import Annotated, List
from typing_extensions import TypedDict


class SubTask(TypedDict):
    """A single file-level coding task produced by the planner."""

    file_path: str
    description: str
    original_query: str
    current_query: str


class TaskResult(TypedDict):
    """Summary of one completed file-level coding task."""

    file_path: str
    changes_summary: str
    content_preview: str
    success: bool


class MainState(TypedDict):
    """State for the top-level orchestration graph.

    Attributes:
        query: Raw user query.
        tasks: Sub-tasks produced by the planner, one per file.
        task_results: Accumulated results from parallel file workers.
            Uses operator.add so each fan-out node can safely append.
        final_answer: Human-readable summary written by the aggregator.
    """

    query: str
    tasks: List[SubTask]
    task_results: Annotated[List[TaskResult], operator.add]
    final_answer: str


class SubgraphState(TypedDict):
    """State for a single-file coder → reviewer subgraph.

    Attributes:
        task: The file-level task being processed.
        messages: Conversation history; new messages are appended via operator.add.
        code_written: Most recent content passed to write_file.
        review_feedback: Reviewer critique; cleared by coder after processing.
        review_passed: True once the reviewer accepts the code.
        iterations: Number of coder invocations; guards against infinite loops.
        changes_summary: Human-readable description of what was done.
    """

    task: SubTask
    messages: Annotated[List, operator.add]
    code_written: str
    review_feedback: str
    review_passed: bool
    iterations: int
    changes_summary: str
