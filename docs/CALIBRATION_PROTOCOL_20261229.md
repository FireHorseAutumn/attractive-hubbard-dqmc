# Bounded approximate-density calibration, 2026-12-29

## Decision and scope

Use a bounded fixed-chemical-potential calibration at `L=14`, `T=0.15`,
`dtau=0.1`, and `U=5`. The target is density `0.5` with the existing absolute
acceptance tolerance `0.02`. This is an approximate-density gate for the
statistical shakedown. It does not replace the driver's `1e-3` calibration
tolerance for a later production protocol and it is not a `Tc` calculation.

The unchanged numerical driver uses fixed `--mu`; per-slice Green-function
recomputation remains enabled. The fresh Release CTest baseline passed 4/4
before this protocol or any new scientific run. Its raw log is
`data/runs/recalibration_20261229/fresh_ctest.log`.

The original full calibration evaluates `100+100` sweeps at each endpoint and
bisection point, with up to 20 iterations. It writes no production JSONL until
calibration and the requested run complete. The previous attempt produced no
measurement output after 2h54m. The fixed-mu alternative exposes every attempt
and permits a hard candidate cap. That evidence favors this bounded protocol
over another unobservable full-calibration wait.

## What failed before

All previous candidates used seed `20261226`. The candidate runs used five
warmup and eight measured sweeps. Eight measurements provide no blocking level
with at least eight blocks. The overnight candidate at `mu=-0.67` covered
sweeps 6 through 13 and gave mean density `0.492628`. Its validation reused the
same seed but covered sweeps 21 through 52 after 20 warmups, giving
`0.524110594`. Selection and validation therefore did not estimate the same
initialized trajectory or use independent random streams.

The 32-sweep validation had naive standard error `0.002446967` and binned
standard error `0.00351546`. Its split halves were `0.525856` and `0.522366`.
The measured validation segment was stable across that split, but it differed
from the earlier candidate segment. The new protocol aligns warmup and measured
counts between selection and validation and separates their seeds.

Every earlier point remains raw evidence. None is relabeled as an accepted
calibration. The prior lower bracket point is `mu=-0.72`, density `0.4698855`.
The prior upper point is the longer validation at `mu=-0.67`, density
`0.52411059375`.

## Candidate generation

Each new candidate uses:

- seed `20261229`;
- 20 warmup sweeps followed by 32 measured sweeps;
- measurement every sweep;
- a checkpoint every eight measured sweeps and at the end;
- a distinct JSONL, log, checkpoint, and analysis filename.

At most four new candidates are allowed. The initial point is the secant
estimate from the declared prior bracket, rounded to six decimals:
`mu=-0.692232`.

After a candidate outside tolerance, replace the corresponding side of the
bracket only when it narrows the existing bracket. Select the next point by
linear secant using the measured means. Clamp the secant to the central 80% of
the chemical-potential bracket, round to six decimals, and use the midpoint if
the density denominator is not positive. The monotonic density/mu relationship
is used only for this bracket update.

The bracket rule is `0.48 <= mean_density <= 0.52` for all 32 finite candidate
measurements. Stop candidate generation at the first candidate satisfying this
rule. Do not inspect another candidate after selection. If none of the four
candidates satisfies it, record `candidate_cap_exhausted` and stop before
validation and shakedown.

## Independent validation

Validate exactly one selected candidate. Validation repeats the same fixed mu,
20 warmup sweeps, 32 measured sweeps, and measurement cadence with the
predeclared independent seed `20261230`. It must not reuse the candidate
stream, candidate checkpoint, or seed `20261229`.

Validation passes only when the run completes, all 32 measurements are finite,
and its actual mean lies in `[0.48, 0.52]`. A failed validation records
`independent_validation_failed` and ends this sequence before shakedown. There
is no second validation seed, further mu refinement, or tolerance relaxation
within this protocol. A future attempt requires a new approved protocol.

If validation passes, the only shakedown seed authorized by this plan is the
separate predeclared seed `20261231`, at the validated fixed mu. The shakedown
requires a separate prelaunch record with 200 warmup and 1,000 measured sweeps
and checkpoints every 100 measured sweeps. Production remains conditional on a
valid shakedown and a later committed production protocol.

## Uncertainty and analysis

For density and every reported channel, preserve the mean, sample standard
deviation, naive standard error, Sokal self-consistent integrated
autocorrelation time, effective sample size, and every pairwise blocking level
that retains at least eight blocks. The window search is bounded and records
whether the Sokal self-consistency condition converged. A nonconverged window is
a statistical limitation, not an automatic gate relaxation. Also analyze
`rho_s` and the gauge residual when analyzing complete runs.

The reported standard error is the maximum of the naive, Sokal, and coarsest
admissible blocking estimates. The three-standard-error interval is descriptive.
With short candidate series it is not a guarantee that the equilibrium density
lies within the tolerance. Neither the interval nor the autocorrelation result
changes candidate or validation acceptance. Those gates use only the actual
mean and the fixed `0.02` tolerance declared above.

## Stop and recovery rules

Stop on the candidate cap, failed independent validation, nonzero driver exit,
missing or extra records, non-finite values, or a header that differs from the
declared parameters. Preserve partial output. Never overwrite an existing
JSONL, log, checkpoint, analysis, protocol, monitor record, or hash.

If a process is interrupted, the same candidate may be continued only with the
same mu and seed. Resume from the latest valid measured-sweep checkpoint into
new recovery files, with an explicitly reviewed remaining-sweep count. Reconstruct
exactly 32 unique measurement sweeps from nonoverlapping original and recovery
ranges before applying a gate. If interruption occurs before the first
checkpoint, restart the same mu and seed under a new recovery filename. A
restart is a technical continuation of the same capped candidate, not a new
selection opportunity. Any ambiguity stops the gate for review.

The automated runner stops after its final gate decision. It does not launch
shakedown or production.

## Execution and provenance

Run the analysis tests and complete CTest suite under the 20 GB user scope
before calibration. Commit this protocol and its new runner/analysis code before
the first candidate. Record the source commit and binary SHA-256 in the run
plan. Execute the unchanged driver through:

```bash
systemd-run --user --scope -p MemoryMax=20G \
  python3 analysis/run_calibration.py \
  --executable build/recalibration_20261229/dqmc_run \
  --output-dir data/runs/recalibration_20261229 \
  --protocol docs/CALIBRATION_PROTOCOL_20261229.md
```

Only one DQMC process may run at a time. Driver timings and `/usr/bin/time`
resource output are scientific run provenance only. No performance session or
hardware-performance claim is authorized. No power, clock, driver, profile, or
machine-preparation setting may be changed.
