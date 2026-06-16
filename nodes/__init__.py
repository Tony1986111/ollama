"""Node implementations for the coding agent graph.

Each module owns one node's logic:
  planner   — decomposes the user query into per-file sub-tasks
  coder     — writes/edits a file using bound tools
  reviewer  — evaluates written code and decides pass or fail
  aggregator — collects task results into a final user-facing answer
"""
