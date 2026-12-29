# Bounded independent-run parallelism evidence, 2026-12-29

## Validation passed

The final complete Release CTest suite passed **9/9** in `522.91 s` under the
20 GB scope. The bounded-runner suite passed **23 tests in 9.786 s**. Two
independent real-driver seeds also passed the two-segment integration in
`0.08 s`. Raw output is in
`data/runs/green_cadence_20261229/full_ctest_parallel_complete.log` and
`parallel_tests_final.log`.

The coordinator supports independent temperatures, lattice sizes, and seeds
with an explicit concurrency bound. Segments within each trajectory remain
serial. It preserves immutable attempts, input and output hashes, controller
state, commands, logs, and checkpoints. Completed-plan resume launches nothing.
Interrupted segments recover in a new attempt from the last completed
checkpoint.

The validation covers actual overlap with a hard bound, serial checkpoint
chaining, exclusive outputs, duplicate and changed-artifact rejection,
pre-launch setup recovery, coordinator temporary files, peer-failure stop
propagation, controller-only SIGINT and SIGTERM, executable replacement during
execution, malformed streams, summary recomputation, and literal shell
metacharacters.

The real integration uses seeds `20261225` and `20261226` with `max_jobs=2`.
Each has `L=2`, `beta=2`, `dtau=0.2`, `U=4`, `mu=0.25`, four warmups, two
2-sweep segments, and Green rebuild interval two. Every header carries that
cadence. Each second segment resumes its first checkpoint and ends with a
nonempty checkpoint and one valid summary and numerics record. A completed-plan
resume leaves every job artifact byte-identical.

The upgraded shakedown adapter uses the same coordinator with one ten-segment
job at interval two. It propagates resume, selects only the latest successful
attempt for each segment, preserves runner and analysis errors, and applies the
six statistical gates plus the Green drift gate. Its recovery, no-result
attempt, resume, and SIGTERM paths have focused coverage.

Implementation commit: `b9959e7`. This is correctness evidence, not a
performance claim. The predeclared upgraded shakedown is next. The production
grid remains a separate later decision.
