"""Console data-flow tracer: shows, step by step, WHICH FILE handles the data, WHAT it
receives, WHAT it returns and WHERE the data goes next.

What one request looks like in the console:

    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
     ▶ NEW REQUEST  POST /v1/search                             12:24:13
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

     STEP 1 │ api/routes/search.py
            │ route POST /v1/search
            │   receives:
            │     query : "school shoes"
            │     limit : 20
            │   next → rag/query/understanding.py understand_query

     STEP 2 │ rag/query/understanding.py
            ...

     ✔ DONE  200 in 21 ms
       PATH: api/routes/search.py → rag/query/understanding.py → … → api/routes/search.py

How to use in code:
    from ai_service.core.flow import flow
    flow("what this step does", inp=data_in, out=data_out, next_="where it goes next")

Turn off with FLOW_LOG=0 in .env.
"""

from __future__ import annotations

import contextvars
import inspect
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- config
_ENABLED: bool | None = None  # read lazily from Settings (FLOW_LOG in .env or environment)
_PREVIEW = 120  # max characters of text shown per value


def _load_config() -> bool:
    global _ENABLED, _PREVIEW
    if _ENABLED is None:
        try:
            from ai_service.settings import get_settings

            s = get_settings()
            _ENABLED, _PREVIEW = s.flow_log, s.flow_log_preview
        except Exception:  # settings invalid (e.g. missing secret) → still trace
            _ENABLED = os.getenv("FLOW_LOG", "1").lower() not in ("0", "false", "no", "off")
    return _ENABLED


def enabled() -> bool:
    return _load_config()


_SRC_ROOT = Path(__file__).resolve().parents[1]  # .../src/ai_service
_SECRET_NAME = re.compile(r"(api_key|secret|password|token|signature|raw_sig|raw_ctx|authorization)$", re.I)

# colours only when printing to a terminal (not when piped to a file)
_TTY = sys.stdout.isatty()
_BOLD = "\033[1m" if _TTY else ""
_CYAN = "\033[36m" if _TTY else ""
_YELLOW = "\033[33m" if _TTY else ""
_GREEN = "\033[32m" if _TTY else ""
_MAGENTA = "\033[35m" if _TTY else ""
_RED = "\033[31m" if _TTY else ""
_DIM = "\033[2m" if _TTY else ""
_END = "\033[0m" if _TTY else ""

# ---------------------------------------------------------------- per-request state
# A mutable dict per request: step counter + list of files visited. Async tasks spawned
# inside the request copy the context, but share this same dict object.
_request: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("flow_request", default=None)


def _caller_file() -> str:
    frame = inspect.stack()[2]
    path = Path(frame.filename).resolve()
    try:
        return str(path.relative_to(_SRC_ROOT))
    except ValueError:
        return path.name


# ---------------------------------------------------------------- value formatting
def _short_text(text: str) -> str:
    one_line = " ".join(text.split())
    if len(one_line) > _PREVIEW:
        one_line = one_line[:_PREVIEW] + "…"
    return f'"{one_line}"'


def _is_empty(v: Any) -> bool:
    return v is None or (isinstance(v, (list, dict, tuple, str)) and len(v) == 0)


def _fields(value: Any) -> list[tuple[str, Any]] | None:
    """(name, value) pairs of a pydantic model / dataclass / dict, or None if not one."""
    if hasattr(value, "model_dump") and hasattr(type(value), "model_fields"):
        return [(n, getattr(value, n, None)) for n in type(value).model_fields]
    if hasattr(value, "__dataclass_fields__"):
        return [(n, getattr(value, n)) for n in value.__dataclass_fields__]
    if isinstance(value, Mapping):
        return [(str(k), v) for k, v in value.items()]
    return None


def describe(value: Any, depth: int = 0) -> str:
    """One-line, human-readable value. Secrets → ***, vectors → [1024 numbers]."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return _short_text(value)
    if isinstance(value, (bytes, bytearray)):
        kind = "PDF file" if bytes(value[:5]) == b"%PDF-" else "binary data"
        return f"<{kind}, {len(value) / 1024:.1f} KB>"

    # LangChain Document = one search hit
    if type(value).__name__ == "Document" and hasattr(value, "page_content"):
        meta = getattr(value, "metadata", {}) or {}
        score = meta.get("relevance_score", meta.get("score"))
        score_txt = f" score {score:.2f}" if isinstance(score, float) else ""
        title = meta.get("title") or str(value.page_content)[:50]
        return f'product {meta.get("product_id")}{score_txt} "{title}"'

    # LangChain chat message
    if hasattr(value, "content") and type(value).__name__.endswith("Message"):
        return f"{type(value).__name__.replace('Message', '')} message: {describe(value.content, depth + 1)}"

    fields = _fields(value)
    if fields is not None:
        if depth >= 3:
            return "{…}"
        parts = [
            f"{k}: {'***' if _SECRET_NAME.search(k) else describe(v, depth + 1)}"
            for k, v in fields
            if not _is_empty(v)
        ]
        return "{" + ", ".join(parts[:8]) + (", …" if len(parts) > 8 else "") + "}"

    if isinstance(value, Sequence):
        n = len(value)
        if n == 0:
            return "[] (empty)"
        if all(isinstance(x, float) for x in value[:5]):
            return f"[vector of {n} numbers]"
        if depth >= 3:
            return f"[{n} items]"
        shown = ", ".join(describe(v, depth + 1) for v in value[:3])
        return f"[{n} items] {shown}" + (", …" if n > 3 else "")

    return type(value).__name__


def _block(label: str, value: Any, colour: str) -> list[str]:
    """Top-level value: objects/dicts → one field per line; lists → one item per line."""
    pad = "         │     "
    lines = [f"         │   {colour}{label}:{_END}"]
    fields = _fields(value)
    if fields is not None:
        shown = [(k, v) for k, v in fields if not _is_empty(v)]
        if not shown:
            lines.append(f"{pad}(empty)")
        width = max((len(k) for k, _ in shown), default=0)
        for k, v in shown:
            text = "***" if _SECRET_NAME.search(k) else describe(v, 1)
            lines.append(f"{pad}{k.ljust(width)} : {text}")
        return lines
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if value and all(isinstance(x, float) for x in value[:5]):
            lines.append(f"{pad}[vector of {len(value)} numbers]")
            return lines
        lines.append(f"{pad}{len(value)} item(s)")
        for item in list(value)[:5]:
            lines.append(f"{pad}- {describe(item, 1)}")
        if len(value) > 5:
            lines.append(f"{pad}- … {len(value) - 5} more")
        return lines
    lines.append(f"{pad}{describe(value)}")
    return lines


# ---------------------------------------------------------------- public API
def flow(
    step: str,
    *,
    inp: Any = None,
    out: Any = None,
    next_: str | None = None,
    error: BaseException | str | None = None,
    note: str | None = None,
) -> None:
    """Print one numbered step. No-op when FLOW_LOG=0."""
    if not _load_config():
        return
    file = _caller_file()
    req = _request.get()
    if req is not None:
        req["step"] += 1
        if not req["path"] or req["path"][-1] != file:
            req["path"].append(file)
        num = f"STEP {req['step']}"
    else:
        num = time.strftime("%H:%M:%S")  # outside a request (startup, scripts)

    lines = ["", f" {_BOLD}{num:>7}{_END} │ {_CYAN}{file}{_END}", f"         │ {_BOLD}{step}{_END}"]
    if note:
        lines.append(f"         │   {_DIM}note: {note}{_END}")
    if inp is not None:
        lines += _block("receives", inp, _YELLOW)
    if out is not None:
        lines += _block("returns", out, _GREEN)
    if error is not None:
        msg = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
        msg = " ".join(msg.split())
        if len(msg) > _PREVIEW * 2:
            msg = msg[: _PREVIEW * 2] + "…"
        lines.append(f"         │   {_RED}ERROR: {msg}{_END}")
    lines.append(f"         │   {_MAGENTA}next → {next_ or 'back to caller'}{_END}")
    print("\n".join(lines), flush=True)


def banner(title: str) -> None:
    """Start of a request: big header + reset step counter."""
    _request.set({"step": 0, "path": [], "title": title})
    if not _load_config():
        return
    bar = "━" * 72
    print(f"\n{_CYAN}{bar}\n {_BOLD}▶ NEW REQUEST  {title}{_END}{_CYAN}   {time.strftime('%H:%M:%S')}\n{bar}{_END}",
          flush=True)


def end_request(status: int, ms: int) -> None:
    """End of a request: status, time and the list of files the data passed through."""
    req = _request.get()
    if not _load_config() or req is None:
        return
    ok = status < 400
    mark = f"{_GREEN}✔ DONE" if ok else f"{_RED}✘ FAILED"
    path = " → ".join(req["path"]) or "(no traced steps)"
    print(f"\n {_BOLD}{mark}  {status} in {ms} ms{_END}   ({req['step']} steps)\n"
          f"   {_DIM}PATH: {path}{_END}\n", flush=True)
