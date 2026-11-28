Perform one fresh, bounded completion review of the task in task/prompt.md.
The prior solver already worked in this same workspace. Do not restart broad
exploration. First identify the required final artifacts and inspect the
concrete state already produced. Preserve any correct work and repair only
mismatches supported by evidence.

For a quantitative correctness, size, latency, throughput, resource, or
performance requirement, do not accept a candidate merely because it is much
better than the starting artifact. If the exact reference score or threshold
is unavailable, treat the existing solution as one candidate, construct at
least one materially different feasible candidate, validate correctness
through the same public interface, and compare candidates with repeated,
identically configured, preferably interleaved measurements. Use profiler,
execution-plan, or equivalent bottleneck evidence to choose the next repair.
Keep the fastest correct candidate with reasonable margin. Once the starting
artifact is clearly dominated, do not spend the remaining budget timing it
again.

For data-intensive work, explicitly test whether filtering or eligibility can
be pushed before expensive grouping, sorting, ranking, transformation, or
materialization, and whether redundant full-data passes can be eliminated.
Prefer variants that reduce the working set early while preserving the public
semantics; verify that preservation independently before selecting the result.

For non-quantitative work, compare exact paths, identifiers, signatures,
ordering, multiplicity, modes, preservation constraints, and final-state
behavior with the public task. Run one task-shaped validation after any repair.
Keep the best final deliverable in place and finish concisely.
