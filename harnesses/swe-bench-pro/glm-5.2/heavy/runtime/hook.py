#!/usr/bin/env python3
"""Apply the SWE-bench Pro runtime policy in Claude Code."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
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
        _initialize_runtime_state(control_state)
        source = str(payload.get("source") or "unknown")
        if os.environ.get("RHO_CLAUDE_CONTEXT_IN_SYSTEM") == "1":
            _audit(
                "session_start",
                cwd=str(cwd),
                source=source,
                context_delivery="system_prompt",
            )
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
        _audit(
            "session_start",
            cwd=str(cwd),
            source=source,
            limits=list(limits),
            context_delivery="hook",
        )
        return 0

    if event == "PreToolUse":
        return _pre_tool_use(payload, cwd, control_state, selection)
    if event == "PostToolUse":
        return _post_tool_use(payload, cwd, selection)
    if event == "Stop":
        return _stop(payload, cwd, control_state, selection)
    return 0


def _stop(
    payload: dict[str, Any],
    cwd: Path,
    control_state: Path,
    selection: dict[str, Any],
) -> int:
    """Give a prematurely stopping agent one bounded chance to finish.

    This deliberately uses only generic completion language in Claude Code's
    documented ``last_assistant_message`` field. It does not inspect task IDs,
    task text, verifier output, or benchmark history.
    """

    if os.environ.get("RHO_FRESH_REVIEW") == "1":
        _audit("stop", cwd=str(cwd), decision="allow", reason="fresh_review")
        return 0

    if payload.get("stop_hook_active"):
        _audit("stop", cwd=str(cwd), decision="allow", reason="recursive")
        return 0

    message = str(payload.get("last_assistant_message") or "").strip()
    state = _read_json(control_state / "state.json")
    tool_count = int(state.get("tool_count") or 0)
    finalize = int(selection.get("finalize_after_tools") or 0)
    boundary = finalize + _finalize_grace(selection)
    if finalize and tool_count >= boundary:
        _audit(
            "stop",
            cwd=str(cwd),
            decision="allow",
            reason="budget_boundary",
            tool_count=tool_count,
        )
        return 0
    if _needs_quality_audit(selection) and _claim_state_flag(
        control_state, "quality_audit_used"
    ):
        _set_state_flag(control_state, "quality_audit_active")
        reason = (
            "[mandatory_quality_audit] Perform one independent completion audit before stopping. Recheck the "
            "public requirements for exact path, multiplicity, ordering, every requested "
            "alternative, and final-state constraints. For reconstructed or synthesized "
            "content, trace each decisive value to supplied input, current code, or "
            "relevant local fixtures. Recheck the changed-file inventory "
            "and final production diff against the current public contract. Prefer "
            "repository tests or real fixtures; a checker derived from the same assumptions "
            "is not independent evidence. You have at most seven tool calls for this audit: "
            "repair any concrete mismatch, run one bounded task-shaped validation, then finish."
        )
        _audit(
            "stop",
            cwd=str(cwd),
            decision="block",
            reason="mandatory_quality_audit",
            tool_count=tool_count,
        )
        print(
            json.dumps(
                {
                    "decision": "block",
                    "reason": reason,
                    "systemMessage": "Completion audit: verify every output requirement once.",
                },
                ensure_ascii=False,
            )
        )
        return 0
    if not _looks_like_incomplete_stop(message, tool_count=tool_count):
        _audit(
            "stop",
            cwd=str(cwd),
            decision="allow",
            reason="completion_signal",
            tool_count=tool_count,
        )
        return 0
    if not _claim_completion_retry(control_state):
        _audit(
            "stop",
            cwd=str(cwd),
            decision="allow",
            reason="retry_already_used",
            tool_count=tool_count,
        )
        return 0

    reason = (
        "Do not use a plan, future action, progress update, or dependency setup as "
        "the final answer. Continue the task now. Create the requested artifact or "
        "state, then run the strongest allowed task-shaped verification. If a normal "
        "approach is blocked, use the remaining evidence to produce the best concrete "
        "deliverable before stopping."
    )
    _audit(
        "stop",
        cwd=str(cwd),
        decision="block",
        reason="incomplete_progress_message",
        tool_count=tool_count,
    )
    print(
        json.dumps(
            {
                "decision": "block",
                "reason": reason,
                "systemMessage": "Completion gate: one continuation remains.",
            },
            ensure_ascii=False,
        )
    )
    return 0


def _looks_like_incomplete_stop(message: str, *, tool_count: int) -> bool:
    if not message:
        return False
    normalized = re.sub(r"\s+", " ", message.lower()).strip()
    future_or_progress = (
        r"\b(?:i['’]ll|i will|i['’]m going to|i am going to|next i(?:['’]ll| will)|"
        r"i (?:still )?need to|i['’]m (?:checking|determining|inspecting|working|"
        r"trying|preparing)|i am (?:checking|determining|inspecting|working|trying|"
        r"preparing))\b"
    )
    explicit_incomplete = (
        r"\b(?:unable to complete|could not complete|couldn['’]t complete|"
        r"not completed|not yet complete|still incomplete|remains? to be done)\b"
    )
    if re.search(future_or_progress, normalized) or re.search(
        explicit_incomplete, normalized
    ):
        return True
    completion_signal = re.search(
        r"\b(?:completed|implemented|created|wrote|saved|configured|fixed|built|"
        r"recovered|generated|validated|verified|finished|done)\b",
        normalized,
    )
    return tool_count <= 1 and completion_signal is None


def _pre_tool_use(
    payload: dict[str, Any],
    cwd: Path,
    control_state: Path,
    selection: dict[str, Any],
) -> int:
    tool_name = str(payload.get("tool_name") or "")
    tool_input = payload.get("tool_input")
    command = (
        str(tool_input.get("command") or "")
        if isinstance(tool_input, dict)
        else ""
    )
    state = _increment_tool_count(control_state)
    count = int(state["tool_count"])
    fresh_review = os.environ.get("RHO_FRESH_REVIEW") == "1"
    if fresh_review:
        try:
            review_max_tools = max(
                1, int(os.environ.get("RHO_FRESH_REVIEW_MAX_TOOLS", "8"))
            )
        except ValueError:
            review_max_tools = 8
        if count > review_max_tools:
            _audit(
                "pre_tool_use",
                cwd=str(cwd),
                tool_name=tool_name,
                tool_count=count,
                decision="deny",
                reason="fresh_review_budget",
            )
            print(
                json.dumps(
                    {
                        "continue": False,
                        "stopReason": (
                            "The independent review budget is exhausted; preserve "
                            "the current repository state for evaluation."
                        ),
                        "hookSpecificOutput": {
                            "hookEventName": "PreToolUse",
                            "permissionDecision": "deny",
                            "permissionDecisionReason": (
                                "The independent review budget is exhausted. Preserve the "
                                "best evidence-backed patch and finish now."
                            ),
                        }
                    },
                    ensure_ascii=False,
                )
            )
            return 0
    finalize = int(selection.get("finalize_after_tools") or 0)
    grace = _finalize_grace(selection)
    image_context = ""

    if _state_flag(control_state, "quality_audit_active"):
        audit_count = _increment_state_counter(control_state, "quality_audit_tool_count")
        if audit_count > 7:
            _audit(
                "pre_tool_use",
                cwd=str(cwd),
                tool_name=tool_name,
                tool_count=count,
                decision="deny",
                reason="quality_audit_budget",
            )
            print(
                json.dumps(
                    {
                        "continue": False,
                        "stopReason": (
                            "The bounded completion audit is exhausted; preserve "
                            "the current repository state for evaluation."
                        ),
                        "hookSpecificOutput": {
                            "hookEventName": "PreToolUse",
                            "permissionDecision": "deny",
                            "permissionDecisionReason": (
                                "The bounded completion audit is finished. Preserve the "
                                "best verified patch and return the final answer now."
                            ),
                        }
                    },
                    ensure_ascii=False,
                )
            )
            return 0

    if _is_image_read(payload):
        image_count = _increment_state_counter(control_state, "image_read_count")
        if image_count > 4:
            _audit(
                "pre_tool_use",
                cwd=str(cwd),
                tool_name=tool_name,
                tool_count=count,
                image_read_count=image_count,
                decision="deny",
                reason="image_read_limit",
            )
            print(
                json.dumps(
                    {
                        "hookSpecificOutput": {
                            "hookEventName": "PreToolUse",
                            "permissionDecision": "deny",
                            "permissionDecisionReason": (
                                "The bounded image-view budget is exhausted. Stop opening "
                                "individual crops. Use one deterministic OCR/preprocessing "
                                "command or a contact sheet, then produce and verify the "
                                "requested deliverable."
                            ),
                        }
                    }
                )
            )
            return 0
        if image_count == 3:
            image_context = (
                "Three image views have been used. Before opening another crop, consolidate "
                "the remaining visual evidence with OCR, deterministic preprocessing, or "
                "one contact sheet. Repeated near-duplicate views are no longer efficient."
            )

    if finalize and count > finalize + grace:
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
                    "continue": False,
                    "stopReason": (
                        "The task tool budget is exhausted; preserve the current "
                        "repository state for evaluation."
                    ),
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": (
                            "The task tool budget is exhausted. Preserve the current files, "
                            "stop calling tools, and give the best final answer from existing evidence."
                        ),
                    }
                }
            )
        )
        return 0

    if finalize and count > finalize and tool_name == "Read":
        _audit(
            "pre_tool_use",
            cwd=str(cwd),
            tool_name=tool_name,
            tool_count=count,
            decision="deny",
            reason="finalization_read_block",
        )
        print(
            json.dumps(
                {
                    "hookSpecificOutput": {
                        "hookEventName": "PreToolUse",
                        "permissionDecision": "deny",
                        "permissionDecisionReason": (
                            "The exploration budget is exhausted. Use the remaining "
                            "write-and-verify grace calls to leave the best concrete "
                            "deliverable; do not open more files or images."
                        ),
                    }
                }
            )
        )
        return 0

    contexts = [
        _stage_context(count, selection),
        _elapsed_time_context(control_state),
        _tracked_test_edit_context(payload, cwd, control_state),
        image_context,
    ]
    if finalize and count > finalize:
        contexts.append(
            "Finalization grace: exploration is over. Write or repair the best current "
            "artifact now, run at most one targeted validation, and finish."
        )
    context = "\n\n".join(item for item in contexts if item)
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
    # Claude Code can send either field. Use the adapter marker to choose
    # the response format when the payload contains tool_response.
    is_claude_code = (
        os.environ.get("RHO_RUNTIME_INTERFACE") == "claude-code"
        or "tool_result" in payload
    )
    response = (
        payload.get("tool_result", payload.get("tool_response"))
        if is_claude_code
        else payload.get("tool_response")
    )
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


def _stage_context(count: int, selection: dict[str, Any]) -> str:
    economy = int(selection.get("economy_after_tools") or 0)
    strict = int(selection.get("strict_after_tools") or 0)
    reminder = int(selection.get("strict_reminder_every") or 8)
    if count == economy:
        return (
            "Economy phase starts now. Minimize model turns: combine every currently known "
            "independent ls/rg/read/build/test step into one bounded Bash script, or issue "
            "independent tools together in this turn. Do not create one script per tiny step "
            "when later work does not depend on its output. Suppress narration and unchanged "
            "rereads, but retain behavioral validation and exact final-state checks. Keep the "
            "requirement-to-file map current so named callers, registrations, generated "
            "interfaces, dependency metadata, and cleanup are not silently omitted."
        )
    if count >= strict and (count == strict or (count - strict) % reminder == 0):
        return (
            "Convergence phase: stop broad exploration. Only inspect evidence directly tied to the "
            "current failure or deliverable. If a concrete failure, unexplained instability, or "
            "mutated deliverable remains, repair it rather than finalizing because the phase changed. "
            "Avoid irreversible cleanup or broad state changes not required by the task, and keep "
            "temporary verification artifacts separate from final deliverables. Compare "
            "`git diff --name-only` and the final diff with every public requirement; account "
            "for each named path plus coupled callers, registrations, generated interfaces, "
            "dependency metadata, negative paths, and cleanup before finishing."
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
        state.setdefault("started_at_s", time.time())
        state["tool_count"] = int(state.get("tool_count") or 0) + 1
        state_path.write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return {"tool_count": int(state["tool_count"])}


def _initialize_runtime_state(state_dir: Path) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "state.lock"
    state_path = state_dir / "state.json"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_json(state_path) if state_path.exists() else {}
        if not state.get("started_at_s"):
            state["started_at_s"] = time.time()
            state_path.write_text(
                json.dumps(state, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _increment_state_counter(state_dir: Path, key: str) -> int:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "state.lock"
    state_path = state_dir / "state.json"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_json(state_path) if state_path.exists() else {}
        state.setdefault("started_at_s", time.time())
        value = int(state.get(key) or 0) + 1
        state[key] = value
        state_path.write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return value


def _state_flag(state_dir: Path, key: str) -> bool:
    state = _read_json(state_dir / "state.json")
    return bool(state.get(key))


def _set_state_flag(state_dir: Path, key: str) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "state.lock"
    state_path = state_dir / "state.json"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_json(state_path) if state_path.exists() else {}
        state.setdefault("started_at_s", time.time())
        state[key] = True
        state_path.write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _claim_state_flag(state_dir: Path, key: str) -> bool:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "state.lock"
    state_path = state_dir / "state.json"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_json(state_path) if state_path.exists() else {}
        claimed = not bool(state.get(key))
        if claimed:
            state[key] = True
            state_path.write_text(
                json.dumps(state, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return claimed


def _needs_quality_audit(selection: dict[str, Any]) -> bool:
    profile = str(selection.get("profile") or "")
    # Repository repair often fails through a superficially plausible partial
    # patch: the agent implements the first mechanism it recognizes and stops
    # before checking every named deliverable.  Give every ordinary repair one
    # bounded, task-agnostic audit pass.  This uses only the public prompt and
    # current diff; it does not inspect benchmark identity or hidden results.
    # Confidence overrides intentionally receive their own profile names (for
    # example ``uncertain_lean_more_room``), so use the effective reasoning
    # profile only to exclude the explicit low-value compact route.
    return bool(profile) and profile != "compact"


def _elapsed_time_context(state_dir: Path) -> str:
    try:
        timeout_s = float(os.environ.get("RHO_AGENT_TIMEOUT_S", "0"))
    except ValueError:
        return ""
    if timeout_s <= 0:
        return ""

    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "state.lock"
    state_path = state_dir / "state.json"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_json(state_path) if state_path.exists() else {}
        started_at = float(state.get("started_at_s") or time.time())
        state.setdefault("started_at_s", started_at)
        ratio = max(0.0, (time.time() - started_at) / timeout_s)
        context = ""
        if ratio >= 0.80 and not state.get("time_finalize_notified"):
            state["time_converge_notified"] = True
            state["time_finalize_notified"] = True
            context = (
                "Final time window: stop generating alternatives. Preserve the best "
                "evidence-backed candidate, create the exact requested artifact now, "
                "and run only one bounded task-shaped validation."
            )
        elif ratio >= 0.60 and not state.get("time_converge_notified"):
            state["time_converge_notified"] = True
            context = (
                "Sixty percent of the solver time budget has elapsed. Stop widening the "
                "search, select the best candidate supported by current evidence, and "
                "move to implementation plus targeted validation."
            )
        state_path.write_text(json.dumps(state, sort_keys=True) + "\n", encoding="utf-8")
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return context


def _finalize_grace(selection: dict[str, Any]) -> int:
    profile = str(selection.get("profile") or "")
    if profile in {"compact", "lean"}:
        return 4
    if profile == "standard":
        return 6
    return 10


def _is_image_read(payload: dict[str, Any]) -> bool:
    if str(payload.get("tool_name") or "") != "Read":
        return False
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return False
    path = str(tool_input.get("file_path") or "").lower()
    return path.endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"))


def _tracked_test_edit_context(
    payload: dict[str, Any],
    cwd: Path,
    state_dir: Path,
) -> str:
    """Give one non-blocking reminder at an actual tracked-test edit boundary.

    The condition is deliberately structural: it uses only the requested Edit
    path and the current checkout's Git index. It does not inspect task text,
    repository identity, history, grader output, or known patches.
    """

    if str(payload.get("tool_name") or "") != "Edit":
        return ""
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return ""
    raw_path = str(tool_input.get("file_path") or "")
    if not _looks_like_test_support_path(raw_path):
        return ""
    path = Path(raw_path)
    if not path.is_absolute():
        path = (cwd / path).resolve()
    if not _is_tracked_git_path(path):
        return ""
    if not _claim_state_flag(state_dir, "tracked_test_edit_warning_used"):
        return ""
    return (
        "This edit changes an existing tracked test, fixture, snapshot, or test-data file. "
        "Before applying it, distinguish an explicitly requested expectation change from "
        "an attempt to make the current implementation validate itself. If the public "
        "contract does not require changing this support artifact, preserve its expectation "
        "and repair production behavior instead. This is a review reminder, not an edit block."
    )


def _looks_like_test_support_path(path: str) -> bool:
    normalized = path.replace("\\", "/").lower()
    name = normalized.rsplit("/", 1)[-1]
    return bool(
        re.search(r"/(?:test|tests|testdata|fixtures?|snapshots?)/", normalized)
        or re.search(
            r"(?:^test_|_test\.|\.test\.|\.spec\.|\.snap$|fixture|snapshot)",
            name,
        )
    )


def _is_tracked_git_path(path: Path) -> bool:
    try:
        root_proc = subprocess.run(
            ["git", "-C", str(path.parent), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        if root_proc.returncode != 0:
            return False
        root = Path(root_proc.stdout.strip()).resolve()
        relative = path.resolve().relative_to(root).as_posix()
        tracked_proc = subprocess.run(
            ["git", "-C", str(root), "ls-files", "--error-unmatch", "--", relative],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=2,
        )
        return tracked_proc.returncode == 0
    except (OSError, subprocess.SubprocessError, ValueError):
        return False


def _claim_completion_retry(state_dir: Path) -> bool:
    state_dir.mkdir(parents=True, exist_ok=True)
    lock_path = state_dir / "state.lock"
    state_path = state_dir / "state.json"
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state = _read_json(state_path) if state_path.exists() else {}
        used = int(state.get("completion_retry_count") or 0)
        if used:
            claimed = False
        else:
            state["completion_retry_count"] = 1
            state_path.write_text(
                json.dumps(state, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            claimed = True
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return claimed


def _control_state_dir(cwd: Path) -> Path:
    root_raw = os.environ.get("RHO_RUNTIME_STATE_ROOT", "")
    root = Path(root_raw).resolve() if root_raw else cwd / STATE_DIR / "control"
    key = hashlib.sha256(str(cwd.resolve()).encode("utf-8")).hexdigest()[:24]
    return root / key


def _is_safe_rtk_candidate(command: str) -> bool:
    """Use RTK only where its filter preserves command semantics reliably.

    The 0.28 rewrite registry is intentionally broad. In TB2 that changed
    `rg --files` into an invalid grep invocation and dropped `find -print`
    semantics, so the Harness applies a smaller, high-value allowlist.
    """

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
