"""Claude event bridge for the unchanged published ProgramBench budget hook."""
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def selection():
    policy = json.loads((HERE / "policy.json").read_text())
    instructions = (HERE / "model_instructions.md").read_text()
    return {
        **policy["profiles"][policy["default_profile"]],
        "session_context": policy["session_context"] + "\n\n" + instructions,
    }


def main():
    payload = json.load(sys.stdin)
    config = selection()
    if payload.get("hook_event_name") == "PreToolUse":
        root = Path(os.environ.get("HPRO_PROGRAMBENCH_STATE_ROOT", "/tmp/hpro-programbench-runtime"))
        root.mkdir(parents=True, exist_ok=True)
        # One task per container. Keep hook bookkeeping outside /workspace so it
        # cannot be mistaken for an authored submission file.
        with (root / "budget.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = root / "budget.json"
            state = json.loads(path.read_text()) if path.exists() else {"ids": [], "count": 0}
            identity = payload.get("tool_use_id")
            if identity and identity in state["ids"]:
                count = state["ids"].index(identity) + 1
            else:
                state["count"] += 1
                count = state["count"]
                state["ids"].append(identity or f"unidentified-{count}")
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(state) + "\n")
                temp.replace(path)
            with (root / "events.jsonl").open("a") as stream:
                stream.write(json.dumps({"event": "PreToolUse", "count": count,
                    "tool": payload.get("tool_name"), "tool_use_id": identity}) + "\n")
        hard = config["finalize_after_tools"] + max(8, config["strict_reminder_every"])
        if count > hard:
            print(json.dumps({"continue": False, "stopReason": "Harness tool budget exhausted; preserve current submission and end the task.", "hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "Harness tool budget exhausted."}}))
            return
    else:
        count = 0
    spec = importlib.util.spec_from_file_location("published_hook", HERE / "hook.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._selection = lambda: config
    module._next_count = lambda cwd: count
    sys.stdin = io.StringIO(json.dumps(payload))
    module.main()


if __name__ == "__main__":
    main()
