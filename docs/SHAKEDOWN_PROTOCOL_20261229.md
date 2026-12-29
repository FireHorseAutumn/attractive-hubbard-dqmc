# L=14 autocorrelation shakedown protocol, 2026-12-29

## Prerequisite and fixed numerical path

Independent calibration passed at `mu=-0.692232`. Candidate seed `20261229`
gave density `0.4988531875`; validation seed `20261230` gave `0.48884446875`.
Both passed the unchanged density target `0.5` and tolerance `0.02`. The outcome
is recorded in `docs/CALIBRATION_OUTCOME_20261229.md` and commit `35e78a9`.

The shakedown uses the unchanged Release driver at `L=14`, `T=0.15`, `dtau=0.1`,
`U=5`, fixed `mu=-0.692232`, and the third predeclared independent seed
`20261231`. Per-slice recomputation remains enabled. It has 200 warmup sweeps
and exactly 1,000 measured sweeps, measured every sweep.

## Checkpoint and output layout

The run consists of ten consecutive 100-sweep segments. Segment one performs the
200 warmups. Each later segment resumes the previous checkpoint, so checkpoint
restart preserves the same trajectory. Every segment has a distinct JSONL, log,
and final checkpoint. Checkpoints occur every 100 measured sweeps, and every
checkpoint is preserved rather than overwritten by the next segment.

The expected sweep ranges are `1-100`, `101-200`, ..., `901-1000`. Every resumed
header must carry the same lattice, beta, dtau, U, mu, and seed, with
`start_sweep` equal to the preceding segment's final sweep. The driver has
already passed the bitwise checkpoint/resume reproduction test.

Run the new analysis tests and complete CTest suite under the 20 GB scope before
launch. Commit this protocol, runner, and analysis before launch. Execute:

```bash
systemd-run --user --scope -p MemoryMax=20G \
  python3 analysis/run_shakedown.py \
  --executable build/recalibration_20261229/dqmc_run \
  --output-dir data/runs/recalibration_20261229 \
  --protocol docs/SHAKEDOWN_PROTOCOL_20261229.md \
  --calibration-state data/runs/recalibration_20261229/calibration_state.json
```

Only one DQMC process runs at a time. The runner stops after the shakedown gate
and never launches production.

## Required analysis

Combine the ten nonoverlapping measurement streams. Analyze density, energy,
double occupancy, pair structure, `minus_kinetic_x`, both current responses,
`rho_s=(minus_kinetic_x-lambda_T_qy1)/4`, and gauge residual
`lambda_L_qx1-minus_kinetic_x`.

For every channel report:

- mean, sample standard deviation, and naive standard error;
- bounded Sokal integrated autocorrelation time, window convergence, effective
  sample size, and autocorrelation-aware standard error;
- every pairwise blocking level retaining at least eight blocks;
- the maximum of naive, Sokal, and coarsest-block standard errors;
- first-half and second-half statistics, their difference, and the combined
  standard error of that difference.

The split-half diagnostic compares second minus first half with three times the
combined standard error. It tests local stability of the measured series. It is
not a proof of equilibrium.

## Validity gates

A shakedown valid for production sizing must pass all of these predeclared gates:

1. Exactly ten complete segments and 1,000 finite measurement records are
   present, with sweep numbers `1..1000`, one summary per segment, and exact
   parameter and seed headers.
2. The full density mean remains in `[0.48, 0.52]`.
3. The gauge residual's three-reported-standard-error interval contains zero.
4. The bounded Sokal window converges for every raw and derived channel. Any
   nonconvergence leaves statistical sizing unresolved and blocks production.
5. Density and `rho_s` each have at least 30 effective samples.
6. Density and `rho_s` split halves agree within three combined reported
   standard errors.

A failed gate records `invalid` and blocks production. No tolerance, seed,
warmup, sweep count, or analysis threshold may be changed after seeing the
result. The completed shakedown remains evidence even when invalid.

## Production sizing input

For each channel, report the measured-sweep estimate for 200 effective samples:

```
N_i = ceil(2 * tau_int_i * 200).
```

If the shakedown is valid, the later production protocol will use the maximum
`N_i` over all raw and derived channels, rounded upward to a multiple of 100, as
its measured sweeps per independent seed. This conservative rule covers the
slowest analyzed channel. The production grid and seed list must still be
predeclared and committed separately. A valid shakedown does not launch that
grid automatically.

## Interruption and recovery

Preserve partial files and the last completed segment checkpoint. If a segment
is interrupted, rerun only that segment from the preceding preserved checkpoint,
with the same seed stream and a new recovery filename. Segment one restarts from
the original seed and 200 warmups because it has no earlier checkpoint. A complete
recovery segment replaces its interrupted partial segment in the analysis; the
partial file remains preserved and excluded. Checkpoint equivalence makes this
a technical continuation, not a new statistical sample.

Any ambiguous checkpoint, duplicate sweep, changed parameter, or nonzero driver
exit stops for review. No partial shakedown can authorize production.

Raw logs, driver resource records, monitor events, hashes, checkpoints, and
negative results remain under `data/runs/recalibration_20261229/`. Timing output
is run provenance only. No performance claim or hardware-state change is
authorized.
