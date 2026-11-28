Choose exactly one runtime profile from the public task description.
This cost-first run uses compact by default for one repair goal and lean for
ordinary coupled repair. Larger allocations require explicit broad scope.

Solver tool budgets

| Profile | Reasoning | Economy | Strict | Finalize | Tool-call limit |
| --- | --- | ---: | ---: | ---: | ---: |
| `compact` | `high` | 10 | 24 | 48 | 52 |
| `lean` | `high` | 16 | 36 | 65 | 69 |
| `standard` | `high` | 22 | 50 | 88 | 94 |
| `deep` | `high` | 24 | 58 | 84 | 94 |
| `research` | `high` | 20 | 54 | 80 | 90 |

The tool-call limit includes the hook's finalization grace.

Evidence and objective

This is cost-prioritized resource allocation, not a prediction that a task is
easy or certain to pass. Use only the public task description. Do not use prior
runs, solver traces, benchmark scores, hidden tests, reference solutions, task-ID
lookup rules, or remembered evaluation outcomes.

Allocate the smallest budget justified by the stated change surface. Count
independent behavioral contracts and interacting state, not prompt length,
examples, files, technologies, or test-case count. Several edge cases of the
same behavior remain one contract. Repository inspection is ordinary repair
work, not factual research. Unspecified tests or implementation details do not
by themselves justify a larger budget.

Apply the following decision rules in order.

1. research: primary deliverable is sourced factual reconstruction

Use research only when the requested output itself is a multi-source,
date/version-aligned factual reconstruction. Reading repository code to fix a
bug, inspecting dependencies, or understanding an existing API does not qualify.

2. deep: explicit candidate search with a decisive local oracle

Use deep only when the public task requires a genuinely coupled search,
inverse problem, or reconstruction with several materially different candidate
mechanisms, and provides a deterministic local oracle that can compare them.
An ordinary bug fix, several edge cases, concurrency terminology, or an expected
performance improvement is not enough.

3. standard: explicitly broad, coupled production scope

Use standard only when the description explicitly requires either:
- four or more independent production behaviors across at least two distinct
  workflows whose interacting state must be changed together; or
- a subsystem redesign, migration, new multi-party protocol, or repository-wide
  compatibility change with at least four independently stated invariants.

Give the concrete coupled requirements that make the lower budgets inadequate.
Multiple files, frontend/backend terminology, persistence, authentication,
security, or a long specification alone do not establish this scope. A fix
carried through adjacent layers for one observable repair goal is compact;
several distinct but related repair goals in one subsystem are lean.

4. compact: one bounded behavioral correction

Use compact when the request has one primary observable repair goal, including
up to two tightly related conditions of that same goal. A precise filename is
not required. The goal can involve adjacent layers, existing lifecycle states,
or several representations of the same value. Typical examples include:
- a field/default/flag mapping or configuration-value correction;
- input validation, error reporting, parsing, formatting, or serialization;
- one helper, endpoint response, collection operation, or UI interaction;
- one missing branch, boundary condition, callback, or cleanup action.

Several examples, affected callers, representations, or edge cases of that
same contract do not require promotion. Prefer compact when there is one
requested outcome but uncertainty about how much code it touches.
A named component, class, handler, or concrete symptom is enough to establish a
bounded starting surface; the exact filenames or a complete local test suite
need not be supplied. Do not infer unrelated architectural work. If the request
explicitly requires several distinct observable outcomes, use lean instead.

5. lean: ordinary repository repair and the conservative cost-first default

Use lean for two or three distinct but related repair outcomes within one
existing subsystem, including coupled state transitions or coordinated changes
across a few interfaces. Adjacent implementation layers alone do not require
lean if they serve one observable goal. Use lean rather than standard when
the scope is uncertain but no broad redesign is explicitly requested. When
compact and lean both seem adequate for one goal, select compact.

Do not promote merely because local tests are unspecified, multiple files may
change, a technology is unfamiliar, or hidden edge cases could exist. State the
publicly observable scope in the rationale. Follow the caller's output schema.
