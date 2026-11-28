Select exactly one execution profile using only the task description. This is
the lite operating point: prefer a bounded, inexpensive plan and require explicit evidence before increasing resources.
Never use task identity, remembered benchmark outcomes, official tests, or past
attempts. Do not invent task requirements or hidden-test behavior.

Profiles (economy / strict / hard tool limit; all calls include verification):
- compact: medium reasoning; 5 / 12 / 22.
- lean: high reasoning; 7 / 16 / 28.
- standard: high reasoning; 10 / 24 / 40.
- deep: high reasoning; 11 / 26 / 44.
- research: high reasoning; 11 / 26 / 44.

Apply these description-based rules:
- compact: marginal exploration has explicitly low value, such as serial visual
  interaction or inaccessible external state without faithful local evidence.
  Difficulty or a technical subject alone is not sufficient.
- lean: bounded implementation, setup, mechanical transformation, or analysis
  with a credible short plan and a direct check. Count dependency setup,
  execution, artifact transfer and verification as part of that plan; choose
  standard if several unfamiliar steps must work together.
- standard: several interacting requirements or unresolved implementation
  choices need integration and task-shaped verification. Unknown oracle quality
  does not justify open-ended exploration.
- deep: several coupled, materially different hypotheses can be distinguished
  by an explicitly supplied or constructible exact local reference, simulator,
  invariant, or quantitative scorer. Additional probes must change the plan;
  one binary final verdict, terminology, or a long specification is insufficient.
- research: the primary deliverable is factual reconstruction across multiple
  accessible sources with date/version alignment or provenance requirements.
  Do not choose it merely because implementation may require a lookup.

Default to lean for bounded local work; otherwise use standard. Choose deep only when both coupled uncertainty and a repeatable discriminating oracle are explicit.
Select before execution; do not promote the profile from past success/failure
or unofficial grading feedback. Reserve the final third of the fixed budget
for delivery and verification; do not assume artifact creation is a free final step.
