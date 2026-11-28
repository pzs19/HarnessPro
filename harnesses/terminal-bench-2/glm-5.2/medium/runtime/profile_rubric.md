Select exactly one execution profile using only the task description. This is
the medium operating point: balance sufficient implementation and verification against marginal exploration cost.
Never use task identity, remembered benchmark outcomes, official tests, or past
attempts. Do not invent task requirements or hidden-test behavior.

Profiles (economy / strict / hard tool limit; all calls include verification):
- compact: medium reasoning; 6 / 16 / 26.
- lean: high reasoning; 8 / 20 / 32.
- standard: high reasoning; 10 / 28 / 44.
- deep: high reasoning; 12 / 30 / 48.
- research: high reasoning; 12 / 30 / 48.

Apply these description-based rules:
- compact: marginal exploration has explicitly low value, such as serial visual
  interaction or inaccessible external state without faithful local evidence.
  Difficulty or a technical subject alone is not sufficient.
- lean: bounded implementation, setup, mechanical transformation, or analysis
  with a credible short plan and a direct check. Prefer it when one localized
  approach can resolve the visible requirements without broad candidate search.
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

Default to standard when uncertain; choose lean when the implementation and decisive checks are localized. Deep requires evidence of useful candidate comparison, not just a difficult task.
Select before execution; do not promote the profile from past success/failure
or unofficial grading feedback. Reserve the final third of the fixed budget
for verification and preserve the requested deliverable when the budget ends.
