# Claude Code evaluation setup

Terminal-Bench 2 and SWE-bench Pro run the host Claude Code CLI and use Docker
bind mounts for their benchmark workspaces. ProgramBench runs Claude Code inside
its cleanroom task container.

## GLM-5.2 evaluation

Run from the repository root after `uv sync --frozen` and
`uv run python scripts/prepare_runtime.py`. Supply `HARNESSPRO_CLAUDE_BASE_URL`
and `HARNESSPRO_CLAUDE_API_KEY` in your environment for your GLM-5.2 Anthropic
Messages endpoint. Install Claude Code in an environment with Node.js 22 or newer:

```bash
npm install -g @anthropic-ai/claude-code@2.1.231
claude --version
```

Set `MODE` to `lite`, `medium`, or `heavy`. Remove `--max-tasks 1` to
run the full split.

### Terminal-Bench 2

Set `TB2_TASKS` to the task dataset directory.

```bash
uv run python scripts/run_tb2_harness_eval.py \
  --dataset "$TB2_TASKS" --heldout-ids splits/terminal-bench-2-test.txt \
  --run-dir "runs/tb2-glm-$MODE" --harness-label "$MODE" \
  --harness-dir "harnesses/terminal-bench-2/glm-5.2/$MODE" \
  --agent-backend claude-code --model glm-5.2 --claude-code-model-alias glm-5.2 \
  --classifier-anthropic-base-url "$HARNESSPRO_CLAUDE_BASE_URL" \
  --classifier-anthropic-api-key-env HARNESSPRO_CLAUDE_API_KEY \
  --no-claude-code-profile-client-key --claude-code-completion-stop-hook \
  --claude-code-binary "$(command -v claude)" \
  --concurrency 1 --max-tasks 1
```

### SWE-bench Pro

Prepare benchmark inputs, Docker grading images, repository caches, and exact
Go toolchains as described in the [evaluation guide](evaluation.md#swe-bench-pro).
Set `SWE_PRO_PARQUET` to the SWE-bench Pro `v1` test Parquet.

```bash
uv run python scripts/run_swebench_pro_harness_eval.py \
  --dataset "$SWE_PRO_PARQUET" --heldout-ids splits/swe-bench-pro-test.txt \
  --run-dir "runs/swe-pro-glm-$MODE" --harness-label "$MODE" \
  --harness-dir "harnesses/swe-bench-pro/glm-5.2/$MODE" \
  --agent-backend claude-code --model glm-5.2 --claude-code-model-alias glm-5.2 \
  --claude-code-binary "$(command -v claude)" \
  --classifier-anthropic-base-url "$HARNESSPRO_CLAUDE_BASE_URL" \
  --classifier-anthropic-api-key-env HARNESSPRO_CLAUDE_API_KEY \
  --claude-code-inline-task-prompt --claude-code-completion-stop-hook \
  --docker-command "$(command -v docker)" --cache-root cache/swe-bench-pro \
  --solver-env "PATH=$(pwd)/scripts/swebench-pro-toolchain-bin:$PATH" \
  --concurrency 1 --max-tasks 1
```

### ProgramBench

[Prefetch the images and grader archives and generate the tasks](evaluation.md#programbench).
Use a Linux x86-64 Claude Code executable and a C compiler capable of static linking.
Docker mounts the CLI and Harness read-only in the task container.

```bash
uv run python scripts/run_programbench_eval.py \
  --task-ids splits/programbench-test.txt --tasks-root cache/programbench-tasks \
  --programbench-root third_party/programbench --docker-executable "$(command -v docker)" \
  --run-dir "runs/programbench-glm-$MODE" \
  --harness-dir "harnesses/programbench/glm-5.2/$MODE" \
  --agent-backend claude-code --claude-code-binary "$(command -v claude)" \
  --concurrency 1 --max-tasks 1
```

For a single task with Claude Code already installed at `/usr/local/bin/claude`
in its task image, pass `--claude-code-task-image IMAGE` in place of
`--claude-code-binary`. ProgramBench grades in its official image.
The grader uses direct network access for dependencies by default. If it needs
an HTTP proxy, set `RHO_PROGRAMBENCH_EVALUATOR_PROXY_URL` to an address reachable
from the grading container.

## Other model configurations

`--claude-code-model-alias` sets the endpoint's routing name. For a
Terminal-Bench 2 router that uses effort-qualified keys, omit
`--no-claude-code-profile-client-key`. The GPT-5.5 harness classifiers use
a Responses provider configured with `--codex-config`.
