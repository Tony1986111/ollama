"""Thread-safe global event emitter for streaming graph progress to the frontend.

All node and tool functions call emit() to push structured events onto the active
SSE queue. The queue is registered per-request by the backend. Thread-local context
lets parallel file_worker threads tag their events with the file they are processing.
"""

import threading
from queue import Queue
from typing import Optional

_queue: Optional[Queue] = None
_local = threading.local()


def set_queue(q: Optional[Queue]) -> None:
    """Register the SSE queue for this process.

    Args:
        q: Queue to write events to, or None to silence all emissions.
    """
    global _queue
    _queue = q


def set_context(**kwargs) -> None:
    """Attach per-thread context tags that are merged into every emit() call.

    Call this at the start of each file_worker thread so events from parallel
    workers automatically carry the file path they are working on.

    Args:
        **kwargs: Arbitrary JSON-serialisable key-value pairs.
    """
    _local.ctx = dict(kwargs)


def emit(event: dict) -> None:
    """Put an event dict on the active SSE queue.

    No-op if no queue is registered (e.g. during unit tests or CLI runs).
    Thread-safe because Queue.put() is atomic.

    Args:
        event: Event payload merged with any context set by set_context().
            All values must be JSON-serialisable.
    """
    q = _queue
    if q is None:
        return
    ctx = getattr(_local, "ctx", {})
    q.put({**ctx, **event})
