# Green drift remediation protocol, 2026-12-30

## Scope and stop rules

Diagnose the long-trajectory Green drift that invalidated the upgraded shakedown. Cwen Option B has completed, so the hold on the prepared diagnostic is released. Do not launch a production grid, change an acceptance bound, or make a performance claim. Preserve the invalid run and every diagnostic artifact. Heavy commands run one at a time under `systemd-run --user --scope -p MemoryMax=20G`; a cap kill stops the affected diagnostic and is not retried with a larger cap.

The first diagnostic stops at the first cumulative drift exceedance or after the 100 sweeps of segment two, whichever comes first. Exit status 3 marks the expected drift finding; exit status 1 is a diagnostic error. If all 100 sweeps complete without an exceedance, the replay disagrees with the preserved run and must be reviewed before further execution.

## Fixed input and execution identity

Resume from the successful segment-one checkpoint:

`data/runs/upgraded_shakedown_20261229/runner/jobs/L14_T0p15_seed20261231/segment_0001/attempt_0001/checkpoint.chk`

Its recorded SHA-256 is `647c98d677ccd55fef263f411f7164292a52b4d2d2da7c3c91ec7ce2ef755e7e`. Segment two then resumes from that checkpoint with 100 additional sweeps. The original segment-two diagonal maximum is `3.202699184e-8`, above the unchanged `2e-8` bound.

Build `analysis/drift_replay.cpp` against the preserved `build/green_cadence/libdqmc_core.a`, the library used for the original run. The numerical source is unchanged from commit `5f993cd` through the current `93a3725` documentation commits. The diagnostic adds no arithmetic and only calls the existing public sweep, drift, and checkpoint interfaces.

```bash
g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Wpedantic \
  -Iinclude -I/usr/include/eigen3 analysis/drift_replay.cpp \
  build/green_cadence/libdqmc_core.a -o build/green_cadence/drift_replay
```

Create a fresh output directory and run:

```bash
systemd-run --user --scope -p MemoryMax=20G --collect \
  build/green_cadence/drift_replay \
  --resume data/runs/upgraded_shakedown_20261229/runner/jobs/L14_T0p15_seed20261231/segment_0001/attempt_0001/checkpoint.chk \
  --sweeps 100 \
  --out data/runs/green_remediation_20261230/segment2_drift.jsonl \
  --checkpoint data/runs/green_remediation_20261230/segment2_drift.chk
```

The output records the cumulative maxima after every sweep, accepted and attempted update counts, rebuild counts, and the first crossing. The checkpoint is written only at the crossing or after all 100 sweeps. Existing artifacts are never overwritten.

## Remediation decision

Use the first failing sweep and its checkpoint to localize the next bounded probe. Compare the default and candidate cadence under identical conditions before changing numerical code. Any source remediation must then pass the existing complete CTest suite, fixed cross-size drift cases, exact-response, gauge, Trotter, deterministic CLI, and checkpoint gates. A successful diagnostic or short test does not authorize another upgraded shakedown or production run.

## First outcome

The first replay reproduced the original diagonal maximum exactly at sweep 182, and the rebuild trace located the first exceedance at slice 44. Only the diagonal gate failed. The interval-one comparison subsequently failed at sweep 140. The current long-double candidate and its exact 40-sweep replay through that failure point are tracked in `GREEN_REMEDIATION_OUTCOME_20261230.md` and `../ROADMAP.md`.
