"""CLI entry point for the Gemma 4 coding agent.

Accepts a coding query from argv or stdin, runs it through the LangGraph
pipeline, and prints the final answer plus a summary of modified files.

Usage:
    python main.py "Create a Python calculator with add/subtract/multiply/divide"
    echo "your query" | python main.py
"""

import sys

from graph import build_main_graph
from state import MainState


def main() -> None:
    """Run the coding agent for a query supplied via argv or stdin."""
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        print("Enter your coding task (Ctrl-D when done):")
        query = sys.stdin.read().strip()

    if not query:
        print("Error: no query provided.", file=sys.stderr)
        sys.exit(1)

    print(f"\nQuery: {query}")
    print("=" * 60)

    graph = build_main_graph()
    initial: MainState = {
        "query": query,
        "tasks": [],
        "task_results": [],
        "final_answer": "",
    }

    result: MainState = graph.invoke(initial)

    print("\n" + "=" * 60)
    print("FILES MODIFIED:")
    for r in result.get("task_results", []):
        status = "✓" if r["success"] else "✗"
        print(f"  {status} {r['file_path']}")

    print("\nANSWER:")
    print(result.get("final_answer", "(no answer generated)"))


if __name__ == "__main__":
    main()
