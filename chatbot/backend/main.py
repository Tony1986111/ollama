"""FastAPI backend for the LangGraph coding agent.

Exposes POST /api/run which streams LangGraph node events to the browser
via Server-Sent Events. The graph runs in a daemon thread (nodes use sync
LLM calls) and results are relayed through a queue to the async generator.

Run with:
    cd chatbot/backend
    python3 -m uvicorn main:app --port 8000
"""

import asyncio
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path
from queue import Empty, Queue

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Resolve the langgraph root (two levels up from this file) and add it to
# sys.path so that graph.py, state.py, nodes/, etc. can be imported.
_LANGGRAPH_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_LANGGRAPH_ROOT))

from events import set_queue  # noqa: E402
from graph import build_main_graph  # noqa: E402 — must come after sys.path edit
from models import set_think  # noqa: E402
from state import MainState  # noqa: E402

_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="LangGraph Coding Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    """Request body for the /api/run streaming endpoint."""

    query: str
    think: bool = False


_OLLAMA_URL = "http://localhost:11434"


def _ollama_ok() -> bool:
    """Return True if the Ollama server is reachable at localhost:11434.

    Returns:
        True when the /api/tags endpoint responds with HTTP 200.
    """
    try:
        with urllib.request.urlopen(f"{_OLLAMA_URL}/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


@app.get("/api/health")
async def health() -> JSONResponse:
    """Check whether the Ollama server is reachable.

    Returns:
        JSON with keys 'ollama' (bool) and optional 'hint' string.
    """
    ok = _ollama_ok()
    body = {"ollama": ok}
    if not ok:
        body["hint"] = "Ollama is not running. Start it with: ollama serve"
    return JSONResponse(body)


def _sanitize(obj):
    """Recursively replace non-JSON-serialisable values with their str().

    Args:
        obj: Any Python object.

    Returns:
        A JSON-serialisable copy of obj.
    """
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(i) for i in obj]
    try:
        json.dumps(obj)
        return obj
    except (TypeError, ValueError):
        return str(obj)


@app.post("/api/run")
async def run_graph(req: RunRequest) -> StreamingResponse:
    """Stream node-completion events from the LangGraph coding agent.

    Starts the graph in a background thread and yields one SSE message per
    completed node. Event shapes:

        {"type": "node_done", "node": "<name>", "data": {...}}
        {"type": "done"}
        {"type": "error", "message": "<text>"}

    Args:
        req: Contains the user's coding query and think flag.

    Returns:
        StreamingResponse with media_type text/event-stream.
    """
    q: Queue = Queue()

    def _run_graph_thread():
        set_think(req.think)
        # Register the queue so all events.emit() calls in nodes/tools reach SSE.
        set_queue(q)
        try:
            graph = build_main_graph()
            initial = MainState(
                query=req.query,
                tasks=[],
                task_results=[],
                final_answer="",
            )
            for chunk in graph.stream(initial, stream_mode="updates"):
                for node_name, output in chunk.items():
                    q.put(("node", node_name, _sanitize(output)))
            q.put(("done", None, None))
        except Exception as exc:
            msg = str(exc)
            if "Connection refused" in msg or "11434" in msg:
                msg = (
                    "Cannot connect to Ollama (localhost:11434). "
                    "Please start Ollama first:\n  ollama serve\n"
                    "Then try again."
                )
            q.put(("error", msg, None))
        finally:
            set_queue(None)

    threading.Thread(target=_run_graph_thread, daemon=True).start()

    async def _sse_generator():
        while True:
            try:
                item = q.get_nowait()
            except Empty:
                await asyncio.sleep(0.05)
                continue

            # Rich event dicts come from events.emit() inside nodes/tools.
            # Legacy tuples come from graph.stream() wrapper for node_done.
            if isinstance(item, dict):
                yield f"data: {json.dumps(item)}\n\n"
                if item.get("type") in ("done", "error"):
                    break
            else:
                kind, name, data = item
                if kind == "error":
                    payload = json.dumps({"type": "error", "message": name})
                    yield f"data: {payload}\n\n"
                    break
                if kind == "done":
                    yield f"data: {json.dumps({'type': 'done'})}\n\n"
                    break
                payload = json.dumps({"type": "node_done", "node": name, "data": data})
                yield f"data: {payload}\n\n"

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# Static file serving must be mounted after all API routes.
app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")
