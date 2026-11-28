#!/usr/bin/env python3
"""Prevent Claude Code from sending local images to text-only GLM-5.2.

ProgramBench exposes screenshots and sample images alongside its public text
documentation.  Claude Code's Read tool turns those files into structured
image blocks, which the local GLM-5.2 endpoint rejects before the model can
continue.  This hook blocks only image/PDF Read calls; text Read calls and all
other tools remain unchanged.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


BLOCKED_SUFFIXES = {
    ".avif",
    ".bmp",
    ".gif",
    ".heic",
    ".heif",
    ".ico",
    ".jpeg",
    ".jpg",
    ".pdf",
    ".png",
    ".svg",
    ".tif",
    ".tiff",
    ".webp",
}

MAGIC_PREFIXES = (
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"BM",
    b"II*\x00",
    b"MM\x00*",
    b"\x00\x00\x01\x00",
    b"%PDF-",
)


def _read_path(payload: dict[str, Any]) -> Path | None:
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    raw = tool_input.get("file_path") or tool_input.get("path")
    if not isinstance(raw, str) or not raw.strip():
        return None
    value = os.path.expandvars(os.path.expanduser(raw.strip()))
    path = Path(value)
    if not path.is_absolute():
        cwd = payload.get("cwd")
        base = Path(cwd) if isinstance(cwd, str) and cwd else Path.cwd()
        path = base / path
    return path


def _looks_multimodal(path: Path) -> bool:
    if path.suffix.lower() in BLOCKED_SUFFIXES:
        return True
    try:
        prefix = path.read_bytes()[:16]
    except OSError:
        return False
    if prefix.startswith(MAGIC_PREFIXES):
        return True
    return prefix.startswith(b"RIFF") and prefix[8:12] == b"WEBP"


def _audit(path: Path) -> None:
    audit_path = Path("/logs/agent/image-read-guard.jsonl")
    try:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {"event": "deny_multimodal_read", "path": str(path)},
                    sort_keys=True,
                )
                + "\n"
            )
    except OSError:
        pass


def main() -> int:
    payload = json.load(sys.stdin)
    if str(payload.get("hook_event_name") or "") != "PreToolUse":
        return 0
    if str(payload.get("tool_name") or "").lower() != "read":
        return 0
    path = _read_path(payload)
    if path is None or not _looks_multimodal(path):
        return 0

    _audit(path)
    reason = (
        "The configured GLM-5.2 endpoint is text-only, so this image/PDF Read "
        "would fail before inference. Do not retry Read on this file. Use Bash "
        "tools such as file, identify, strings, pdftotext, or structured byte "
        "inspection, and probe ./executable through its normal interface."
    )
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": reason,
                }
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
