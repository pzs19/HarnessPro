#!/usr/bin/env python3
"""Apply Terminal-Bench 2 tool budgets and guidance in Claude Code."""

from __future__ import annotations

import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


STATE_DIR = ".rho_runtime"


def main() -> int:
    payload = json.load(sys.stdin)
    cwd = Path(str(payload.get("cwd") or os.getcwd())).resolve()
    event = str(payload.get("hook_event_name") or "")
    control_state = _control_state_dir(cwd)
    selection_path_raw = os.environ.get("RHO_RUNTIME_SELECTION_PATH", "").strip()
    selection = (
        _read_json(Path(selection_path_raw))
        if selection_path_raw
        else _read_json(control_state / "selection.json")
    )

    if event == "SessionStart":
        review_budget = _fresh_review_tool_budget()
        if review_budget:
            _emit_context(
                "SessionStart",
                "This is the single bounded completion review. Work from the existing "
                "workspace, compare the concrete final state against the public contract, "
                "repair only evidence-backed mismatches, run one strongest task-shaped "
                "check, and finish within the tool budget. If a public quantitative or "
                "performance boundary is close or failing, identify the dominant general "
                "bottleneck, make one measured repair, and recheck with margin. A large "
                "improvement over the starting artifact does not prove a relative or "
                "competitive threshold is met when the evaluator baseline is unknown; "
                "compare materially different feasible designs using repeated measurements "
                "and profiler or execution-plan evidence where practical. "
                f"Finish within {review_budget} tool calls.",
            )
            _audit("fresh_review_session_start", cwd=str(cwd), limit=review_budget)
            return 0
        context = str(selection.get("session_context") or "").strip()
        guidance = str(selection.get("task_guidance") or "").strip()
        if guidance:
            context = f"{context}\nTask-feature guidance: {guidance}"
        limits = (
            selection.get("economy_after_tools"),
            selection.get("strict_after_tools"),
            selection.get("finalize_after_tools"),
        )
        _emit_context(
            "SessionStart",
            f"{context}\nTool-stage boundaries selected by the task-complexity rubric: "
            f"economy={limits[0]}, strict={limits[1]}, finalize={limits[2]}.",
        )
        _audit("session_start", cwd=str(cwd), limits=list(limits))
        return 0

    if event == "PreToolUse":
        return _pre_tool_use(payload, cwd, control_state, selection)
    if event == "PostToolUse":
        return _post_tool_use(payload, cwd, selection)
    return 0


def _pre_tool_use(
    payload: dict[str, Any],
    cwd: Path,
    control_state: Path,
    selection: dict[str, Any],
) -> int:
    tool_name = str(payload.get("tool_name") or "")
    state = _increment_tool_count(control_state)
    count = int(state["tool_count"])
    finalize = _fresh_review_tool_budget() or int(
        selection.get("finalize_after_tools") or 0
    )
    if finalize and count > finalize:
        _audit(
            "pre_tool_use",
            cwd=str(cwd),
            tool_name=tool_name,
            tool_count=count,
            decision="deny",
        )
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": (
                            "The task tool budget is exhausted. Preserve the current files, "
                            "stop calling tools, and report the achieved state and any unresolved limitations from existing evidence."
                        ),
                    }
                }
            )
        )
        return 0

    context = _stage_context(count, selection)
    updated_input = _rtk_rewrite(payload, selection) if tool_name == "Bash" else None
    _audit(
        "pre_tool_use",
        cwd=str(cwd),
        tool_name=tool_name,
        tool_count=count,
        stage=_stage_name(count, selection),
        input_rewritten=updated_input is not None,
    )
    if context or updated_input is not None:
        specific: dict[str, Any] = {"hookEventName": "PreToolUse"}
        if context:
            specific["additionalContext"] = context
        if updated_input is not None:
            specific["permissionDecision"] = "allow"
            specific["updatedInput"] = updated_input
        print(json.dumps({"hookSpecificOutput": specific}))
    return 0


def _post_tool_use(payload: dict[str, Any], cwd: Path, selection: dict[str, Any]) -> int:
    # The adapter identifies the interface because hook payload fields overlap.
    is_claude_code = (
        os.environ.get("RHO_RUNTIME_INTERFACE") == "claude-code"
        or "tool_result" in payload
    )
    response = (
        payload.get("tool_result", payload.get("tool_response"))
        if is_claude_code
        else payload.get("tool_response")
    )
    if _contains_media_content(response):
        _audit(
            "post_tool_use",
            cwd=str(cwd),
            tool_name=str(payload.get("tool_name") or ""),
            compacted=False,
            media_passthrough=True,
        )
        return 0
    rendered = response if isinstance(response, str) else json.dumps(
        response,
        ensure_ascii=False,
        indent=2,
    )
    max_chars = int(selection.get("tool_output_max_chars") or 0)
    if not max_chars or len(rendered) <= max_chars:
        _audit(
            "post_tool_use",
            cwd=str(cwd),
            tool_name=str(payload.get("tool_name") or ""),
            compacted=False,
            output_chars=len(rendered),
        )
        return 0

    raw_dir = cwd / STATE_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tool_use_id = re.sub(r"[^A-Za-z0-9_.-]", "_", str(payload.get("tool_use_id") or "tool"))
    raw_path = raw_dir / f"{tool_use_id}.json"
    raw_path.write_text(
        json.dumps(response, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    compact = _compact_text(
        rendered,
        head_chars=int(selection.get("tool_output_head_chars") or max_chars * 2 // 3),
        tail_chars=int(selection.get("tool_output_tail_chars") or max_chars // 4),
    )
    relative = raw_path.relative_to(cwd).as_posix()
    reason = (
        f"[Tool output compacted from {len(rendered)} characters. Full raw result: "
        f"{relative}. Read only a targeted range if more detail is necessary.]\n{compact}"
    )
    _audit(
        "post_tool_use",
        cwd=str(cwd),
        tool_name=str(payload.get("tool_name") or ""),
        compacted=True,
        output_chars=len(rendered),
        compacted_chars=len(compact),
        raw_path=relative,
    )
    if is_claude_code:
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PostToolUse",
                        "updatedToolOutput": reason,
                        "additionalContext": (
                            "The original tool result was replaced by a recoverable head/tail view. "
                            "Do not rerun the command merely to recover omitted progress noise."
                        ),
                    }
                },
                ensure_ascii=False,
            )
        )
        return 0
    print(
        json.dumps(
            {
                "decision": "block",
                "reason": reason,
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": (
                        "The original tool result was replaced by a recoverable head/tail view. "
                        "Do not rerun the command merely to recover omitted progress noise."
                    ),
                },
            },
            ensure_ascii=False,
        )
    )
    return 0


def _contains_media_content(value: Any) -> bool:
    """Keep structured media blocks intact so the model receives the image/audio."""

    if isinstance(value, list):
        return any(_contains_media_content(item) for item in value)
    if not isinstance(value, dict):
        return False
    content_type = str(value.get("type") or "").lower()
    if content_type in {
        "image",
        "input_image",
        "audio",
        "input_audio",
        "computer_screenshot",
        "screenshot",
    }:
        return True
    if "image_url" in value or "audio_url" in value:
        return True
    return any(_contains_media_content(item) for item in value.values())


def _stage_context(count: int, selection: dict[str, Any]) -> str:
    economy = int(selection.get("economy_after_tools") or 0)
    strict = int(selection.get("strict_after_tools") or 0)
    reminder = int(selection.get("strict_reminder_every") or 8)
    limit = int(selection.get("finalize_after_tools") or 0)
    remaining = max(0, limit - count + 1)
    delivery_checkpoint = max(strict, limit - 6) if limit else 0
    if delivery_checkpoint and count >= delivery_checkpoint:
        return (
            f"Delivery checkpoint: {remaining} tool calls remain including this one. "
            "If a required artifact exists only in a prepared script, host workspace or "
            "analysis, execute and write it to the exact task-runtime path now. Leave "
            "required services running. Use the remaining calls for one decisive "
            "public-contract check and a concrete repair, not extra exploration, "
            "documentation or resetting already working state."
        )
    if count == economy:
        return (
            "Economy phase starts now. Batch independent ls/rg/read/test checks, suppress "
            "process narration, and do not repeat unchanged checks. Before finishing, derive "
            "a compact checklist from the public task and validate the literal artifact path, "
            "bytes or schema, preservation constraints, and externally visible post-cleanup "
            "state. Do not trade away task-shaped behavioral validation."
        )
    if count >= strict and (count == strict or (count - strict) % reminder == 0):
        return (
            f"Completion phase: {remaining} tool calls remain including this one. "
            "Write or start the required deliverable now if it is not yet in place. "
            "Stop broad exploration. Only inspect evidence directly tied to the "
            "current failure or deliverable. If a concrete failure, unexplained instability, or "
            "mutated deliverable remains, repair it rather than finalizing because the phase changed. "
            "Avoid irreversible cleanup or broad state changes not required by the task. Never undo "
            "content or state that an explicit completion workflow requires; clean only auxiliary "
            "fixtures, then re-run the strongest check against the actual final state. "
            "Then recheck exact paths, interfaces, behavior, and final state once and finish."
        )
    return ""


def _stage_name(count: int, selection: dict[str, Any]) -> str:
    finalize = int(selection.get("finalize_after_tools") or 0)
    strict = int(selection.get("strict_after_tools") or 0)
    economy = int(selection.get("economy_after_tools") or 0)
    if finalize and count > finalize:
        return "finalize"
    if strict and count >= strict:
        return "strict"
    if economy and count >= economy:
        return "economy"
    return "normal"


def _rtk_rewrite(payload: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any] | None:
    if not selection.get("rtk_enabled"):
        return None
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict) or not isinstance(tool_input.get("command"), str):
        return None
    command = tool_input["command"]
    if not _is_safe_rtk_candidate(command):
        return None
    binary_raw = os.environ.get("RHO_RTK_BIN", "")
    binary = Path(binary_raw) if binary_raw else None
    if binary is None or not binary.is_file():
        return None
    proc = subprocess.run(
        [str(binary), "rewrite", command],
        capture_output=True,
        text=True,
        check=False,
        timeout=3,
        env={**os.environ, "RTK_TELEMETRY_DISABLED": "1"},
    )
    rewritten = proc.stdout.strip()
    if proc.returncode not in {0, 3} or not rewritten or rewritten == command:
        return None
    replacement = dict(tool_input)
    replacement["command"] = (
        f"export PATH={_shell_quote(str(binary.parent))}:\"$PATH\"; {rewritten}"
    )
    return replacement


def _increment_tool_count(state_dir: Path) -> dict[str, int]:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "state.lock"
    state_path = state_dir / "state.json"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_json(state_path) if state_path.exists() else {}
        state["tool_count"] = int(state.get("tool_count") or 0) + 1
        state_path.write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return {"tool_count": int(state["tool_count"])}


def _control_state_dir(cwd: Path) -> Path:
    root_raw = os.environ.get("RHO_RUNTIME_STATE_ROOT", "")
    if root_raw:
        # The runner already gives every Claude Code session its own state
        # root. Keying again by the hook payload's cwd resets the counter when
        # the agent changes directories inside the same session.
        return Path(root_raw).resolve() / "session"
    return cwd / STATE_DIR / "control"


def _fresh_review_tool_budget() -> int:
    if os.environ.get("RHO_FRESH_REVIEW") != "1":
        return 0
    try:
        return max(1, int(os.environ.get("RHO_FRESH_REVIEW_MAX_TOOLS", "10")))
    except ValueError:
        return 10


def _is_safe_rtk_candidate(command: str) -> bool:
    """Limit RTK rewrites to commands whose semantics the filter preserves."""

    stripped = command.strip()
    if not stripped or "\n" in stripped:
        return False
    if re.search(r"(?:<<|[<>]|\$\(|`)", stripped):
        return False
    if re.match(r"^(?:sudo\s+)?docker\s+(?:exec|cp|run)\b", stripped):
        return False
    if re.match(r"^(?:rg|grep)\b", stripped) and re.search(r"(?:^|\s)--files(?:\s|$)", stripped):
        return False
    if re.match(r"^find\b", stripped) and re.search(r"(?:^|\s)-(?:print|print0|exec|delete)\b", stripped):
        return False

    safe = (
        r"git\s+(?:status|diff|log|show)\b",
        r"(?:pytest|python(?:3)?\s+-m\s+pytest)\b",
        r"(?:uv\s+run\s+pytest|uv\s+run\s+python\s+-m\s+pytest)\b",
        r"cargo\s+(?:test|check|build|clippy)\b",
        r"(?:npm|pnpm|yarn)\s+(?:test|run\s+(?:test|build|lint))\b",
        r"go\s+(?:test|build|vet)\b",
        r"ruff\s+(?:check|format)\b",
        r"docker\s+(?:ps|images|logs|compose\s+ps)\b",
    )
    return any(re.match(rf"^(?:env\s+[^ ]+=\S+\s+)*{pattern}", stripped) for pattern in safe)


def _compact_text(text: str, *, head_chars: int, tail_chars: int) -> str:
    lines = text.splitlines()
    deduped: list[str] = []
    index = 0
    while index < len(lines):
        next_index = index + 1
        while next_index < len(lines) and lines[next_index] == lines[index]:
            next_index += 1
        repeats = next_index - index
        deduped.append(lines[index])
        if repeats > 2:
            deduped.append(f"[previous line repeated {repeats - 1} more times]")
        elif repeats == 2:
            deduped.append(lines[index])
        index = next_index
    compact = "\n".join(deduped)
    if len(compact) <= head_chars + tail_chars:
        return compact
    omitted = len(compact) - head_chars - tail_chars
    return (
        compact[:head_chars]
        + f"\n... [{omitted} characters omitted; use the raw path for a targeted range] ...\n"
        + compact[-tail_chars:]
    )


def _emit_context(event_name: str, context: str) -> None:
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": event_name,
                    "additionalContext": context,
                }
            },
            ensure_ascii=False,
        )
    )


def _audit(event: str, **fields: Any) -> None:
    path_raw = os.environ.get("RHO_RUNTIME_AUDIT_PATH", "").strip()
    if not path_raw:
        return
    path = Path(path_raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        stream.write(json.dumps({"event": event, **fields}, sort_keys=True) + "\n")
        stream.flush()
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


if __name__ == "__main__":
    raise SystemExit(main())
