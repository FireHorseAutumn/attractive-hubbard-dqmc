# Upgraded L=14 autocorrelation shakedown protocol, 2026-12-29

## Prerequisites and fixed numerical path

Independent calibration passed at `mu=-0.692232`. Candidate seed `20261229`
gave density `0.4988531875`; validation seed `20261230` gave `0.48884446875`.
The validated two-slice Green rebuild cadence is required. Before launch, the
complete Release CTest suite, including fake and real independent-run tests,
must pass under the 20 GB scope. Record the tested source and executable hashes
in the run state.

The shakedown uses `L=14`, `T=0.15`, `dtau=0.1`, `U=5`, fixed
`mu=-0.692232`, and the third predeclared independent seed `20261231`.
`green_rebuild_interval=2` and `recompute_after_sweep=1` are fixed. It has 200
warmup sweeps and exactly 1,000 measured sweeps, measured every sweep.

## Bounded execution and output layout

The run contains ten consecutive 100-sweep segments in one independent job. The
parallel coordinator uses `max_jobs=1` for this shakedown. Segment one performs
the 200 warmups. Each later segment resumes the preceding completed checkpoint.
Every attempt has a distinct started record, driver log, JSONL stream, final
checkpoint, and result record with hashes.

The output root is `data/runs/upgraded_shakedown_20261229/`. Generic coordinator
state and attempts live under `runner/`; the protocol, plan, monitor, shakedown
state, and final analysis live at the root. Existing artifacts are never
overwritten. Runtime data is scientific provenance only, not performance
evidence.

Launch through:

```bash
systemd-run --user --scope -p MemoryMax=20G \
  python3 analysis/run_shakedown.py \
  --executable build/green_cadence/dqmc_run \
  --output-dir data/runs/upgraded_shakedown_20261229 \
  --protocol docs/SHAKEDOWN_PROTOCOL_UPGRADED_20261229.md \
  --calibration-state data/runs/recalibration_20261229/calibration_state.json
```

Only this coordinator and its children run inside the scope. No nested memory
scopes or hardware-state commands are allowed.

## Interruption and recovery

Preserve every partial and completed attempt. Resume with `--resume` appended to
the same command. Resume requires a byte-identical plan, executable, protocol,
calibration state, and job parameters. It validates every completed artifact and
checkpoint before scheduling anything. An interrupted segment restarts in a new
attempt from the preceding completed checkpoint; segment one restarts from the
original seed and full warmup.

Only the latest successful attempt for each segment may enter analysis. Exactly
one successful attempt per segment is required, with no later failed attempt.
Partial and superseded attempts remain preserved and excluded. A completed-plan
resume launches nothing. Changed binaries, duplicate successes, changed input
checkpoints, ambiguous files, and malformed reports stop for review.

## Required analysis

Combine the ten nonoverlapping measurement streams. Analyze density, energy,
double occupancy, pair structure, `minus_kinetic_x`, both current responses,
`rho_s=(minus_kinetic_x-lambda_T_qy1)/4`, and gauge residual
`lambda_L_qx1-minus_kinetic_x`.

For every channel report mean, sample standard deviation, naive standard error,
bounded Sokal integrated autocorrelation time, window convergence, effective
sample size, autocorrelation-aware standard error, every admissible pairwise
blocking level, the maximum reported standard error, and first-half/second-half
statistics with their combined difference error.

## Validity gates

A shakedown valid for production sizing must pass all of these predeclared gates:

1. Exactly ten complete segments and 1,000 finite measurement records are
   present, with sweep numbers `1..1000`, one summary and numerics record per
   segment, and exact parameter, seed, and cadence headers.
2. Every segment has finite Green drift status, a positive rebuild count, and
   per-site Frobenius and maximum diagonal drift no greater than `2e-8`.
3. The full density mean remains in `[0.48, 0.52]`.
4. The gauge residual's three-reported-standard-error interval contains zero.
5. The bounded Sokal window converges for every raw and derived channel.
6. Density and `rho_s` each have at least 30 effective samples.
7. Density and `rho_s` split halves agree within three combined reported
   standard errors.

The first gate is the original completeness gate. The second is the additional
numerical drift gate. The remaining five are the original statistical gates.
A failed gate records `invalid` and blocks production sizing. No tolerance,
seed, warmup, sweep count, cadence, or analysis threshold may change after
seeing the result.

## Production sizing input and stop rule

For each channel report `N_i=ceil(2*tau_int_i*200)`. If the shakedown is valid,
the later production protocol will use the maximum `N_i` over all channels,
rounded upward to a multiple of 100, as measured sweeps per independent seed.
The production grid and seed list must still be predeclared and committed
separately. This shakedown never launches that grid.
