"""File-system and code-execution tools for the coding agent.

Each tool emits tool_start / tool_done events before and after execution
so the frontend can display a live log of every tool invocation.
"""

import os
import subprocess
import tempfile
from pathlib import Path

from langchain_core.tools import tool

from events import emit


@tool
def read_file(path: str) -> str:
    """Read and return the full contents of a file.

    Args:
        path: Absolute or relative path to the file to read.

    Returns:
        File contents as a UTF-8 string, or an error description.
    """
    emit({"type": "tool_start", "tool": "read_file", "detail": path})
    try:
        content = Path(path).read_text(encoding="utf-8")
        emit({"type": "tool_done", "tool": "read_file", "ok": True,
              "detail": f"{len(content)} chars"})
        return content
    except FileNotFoundError:
        emit({"type": "tool_done", "tool": "read_file", "ok": False, "detail": "not found"})
        return f"ERROR: file not found: {path}"
    except Exception as exc:
        emit({"type": "tool_done", "tool": "read_file", "ok": False, "detail": str(exc)})
        return f"ERROR reading {path}: {exc}"


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file, creating parent directories as needed.

    Args:
        path: Absolute or relative path for the output file.
        content: Full text content to write (overwrites any existing file).

    Returns:
        Success message including byte count, or an error description.
    """
    size = len(content.encode())
    emit({"type": "tool_start", "tool": "write_file",
          "detail": f"{path}  ({size} bytes)"})
    try:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        result = f"OK: wrote {size} bytes to {path}"
        emit({"type": "tool_done", "tool": "write_file", "ok": True, "detail": result})
        return result
    except Exception as exc:
        emit({"type": "tool_done", "tool": "write_file", "ok": False, "detail": str(exc)})
        return f"ERROR writing {path}: {exc}"


@tool
def list_directory(path: str) -> str:
    """List files and subdirectories at the given path.

    Args:
        path: Directory to inspect.

    Returns:
        Newline-separated entries prefixed with [DIR] or [FILE].
    """
    emit({"type": "tool_start", "tool": "list_directory", "detail": path})
    try:
        entries = sorted(Path(path).iterdir())
        lines = [
            f"{'[DIR] ' if e.is_dir() else '[FILE]'} {e.name}"
            for e in entries
        ]
        result = "\n".join(lines) if lines else "(empty directory)"
        emit({"type": "tool_done", "tool": "list_directory", "ok": True,
              "detail": f"{len(entries)} entries"})
        return result
    except FileNotFoundError:
        emit({"type": "tool_done", "tool": "list_directory", "ok": False, "detail": "not found"})
        return f"ERROR: directory not found: {path}"
    except Exception as exc:
        emit({"type": "tool_done", "tool": "list_directory", "ok": False, "detail": str(exc)})
        return f"ERROR listing {path}: {exc}"


@tool
def create_directory(path: str) -> str:
    """Create a directory and all necessary parent directories.

    Args:
        path: Path of the directory to create.

    Returns:
        Success or error message.
    """
    emit({"type": "tool_start", "tool": "create_directory", "detail": path})
    try:
        Path(path).mkdir(parents=True, exist_ok=True)
        result = f"OK: directory created at {path}"
        emit({"type": "tool_done", "tool": "create_directory", "ok": True, "detail": result})
        return result
    except Exception as exc:
        emit({"type": "tool_done", "tool": "create_directory", "ok": False, "detail": str(exc)})
        return f"ERROR creating directory {path}: {exc}"


@tool
def check_python_syntax(code: str) -> str:
    """Compile a Python string to detect syntax errors without executing it.

    Args:
        code: Python source code to validate.

    Returns:
        "OK" on success, or a SyntaxError description.
    """
    emit({"type": "tool_start", "tool": "check_python_syntax",
          "detail": f"{len(code)} chars"})
    try:
        compile(code, "<string>", "exec")
        emit({"type": "tool_done", "tool": "check_python_syntax", "ok": True,
              "detail": "no syntax errors"})
        return "OK: no syntax errors detected."
    except SyntaxError as exc:
        msg = f"SyntaxError at line {exc.lineno}: {exc.msg}"
        emit({"type": "tool_done", "tool": "check_python_syntax", "ok": False, "detail": msg})
        return msg


@tool
def run_python_snippet(code: str, timeout: int = 10) -> str:
    """Execute a short Python snippet and capture stdout and stderr.

    Args:
        code: Python source code to execute.
        timeout: Maximum wall-clock seconds before killing the process.

    Returns:
        Combined stdout and stderr, truncated to 2 000 chars.
    """
    emit({"type": "tool_start", "tool": "run_python_snippet",
          "detail": f"{len(code)} chars, timeout={timeout}s"})
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as fh:
        fh.write(code)
        tmp = fh.name
    try:
        result = subprocess.run(
            ["python3", tmp],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = (result.stdout + result.stderr).strip() or "(no output)"
        output = output[:2000]
        emit({"type": "tool_done", "tool": "run_python_snippet", "ok": True,
              "detail": output[:80]})
        return output
    except subprocess.TimeoutExpired:
        emit({"type": "tool_done", "tool": "run_python_snippet", "ok": False,
              "detail": f"timed out after {timeout}s"})
        return f"ERROR: timed out after {timeout}s"
    except Exception as exc:
        emit({"type": "tool_done", "tool": "run_python_snippet", "ok": False, "detail": str(exc)})
        return f"ERROR running snippet: {exc}"
    finally:
        os.unlink(tmp)


# ─── Public tool registry ─────────────────────────────────────────────────────

ALL_TOOLS = [
    read_file,
    write_file,
    list_directory,
    create_directory,
    check_python_syntax,
    run_python_snippet,
]
