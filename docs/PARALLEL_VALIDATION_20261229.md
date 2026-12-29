# Bounded independent-run parallelism validation, 2026-12-29

## Scope

Add one standard-library coordinator for independent fixed-chemical-potential
DQMC trajectories. Different temperatures, lattice sizes, and seeds may run
concurrently with an explicit positive bound. Segments within one trajectory
remain serial and resume the preceding checkpoint. The coordinator never
launches a production grid or changes hardware state.

The entire coordinator and all children inherit one 20 GB user scope. Runtime
output is scientific provenance only. No performance claim is authorized.

## Required fake-driver gates

Use temporary real subprocesses to prove:

1. Actual overlap without exceeding the requested concurrency bound.
2. Serial segments and exact checkpoint chaining within each job.
3. Immutable attempts, isolated paths, exclusive JSONL creation, and artifact
   hashes.
4. Completed-plan resume launches nothing. Interrupted segments recover in a
   fresh attempt from the preceding completed checkpoint.
5. Changed plans, executables, checkpoints, and duplicate successes fail closed.
6. Pre-launch setup partials recover without overwriting them. Known coordinator
   temporary files survive resume.
7. A peer failure stops queued jobs and prevents every other active job from
   starting another segment after its current segment drains.
8. Controller-only SIGINT and SIGTERM terminate child process groups, write
   interrupted records, and permit recovery.
9. Executable replacement during an attempt invalidates that attempt.
10. Malformed, truncated, nonfinite, wrongly headed, wrongly swept, missing, or
    statistically incorrect JSONL records invalidate the segment.
11. Paths containing spaces and shell metacharacters remain literal.

## Real-driver gate

Use `build/green_cadence/dqmc_run` with two independent jobs at seeds `20261225`
and `20261226`, `max_jobs=2`. Each job has `L=2`, `beta=2`, `dtau=0.2`, `U=4`,
`mu=0.25`, four warmup sweeps, two 2-sweep segments, measurement every sweep,
and Green rebuild interval two.

Require completed status, actual independent output directories, exact segment
ordering, the interval in every header, a resumed second segment from the first
checkpoint, one summary and numerics record per segment, finite observables, and
nonempty final checkpoints. A subsequent completed-plan resume must launch
nothing and leave every artifact byte-identical.

The upgraded ten-segment shakedown is declared separately after these gates and
the complete CTest suite pass. Its six statistical gates and separate Green
drift gate remain in force. Production sizing and the production grid are not
launched by this runner.
