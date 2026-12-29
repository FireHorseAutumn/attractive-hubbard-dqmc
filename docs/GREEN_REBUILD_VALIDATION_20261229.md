# Green rebuild-cadence validation, 2026-12-29

## Scope and candidate

Add a positive `green_rebuild_interval` counted in slice advances within each
sweep. Rebuild after propagation when the interval reaches a multiple of its
configured value. If the interval does not divide the slice count, the retained
`recompute_after_sweep` control rebuilds at the boundary. The default interval
is one. The initial candidate was `interval=M`, giving one full stabilized
Green rebuild at every sweep boundary. It failed the drift gate decisively and
is rejected. The bounded scan below now selects the shakedown candidate.

The numerical driver must expose and record the interval. Checkpoints must
preserve it. Default-interval measurement records and summaries must remain
byte-identical to the version-1 fixture. Checkpoint bytes and headers may change
only for the deliberate schema additions. Version-1 checkpoints must remain
readable.

This is correctness work. Runtime output is provenance only. No hardware state
or power setting may change.

## Deterministic gates

1. Reject a zero or negative rebuild interval.
2. For checkpoint intervals one, a nondivisor, and `M`, verify immediate Green
   equality after loading and bitwise continuation of observables and counters.
   Saving is valid exactly when the interval divides `M` or boundary
   recomputation is enabled.
3. Preserve `tests/data/cli_reference/checkpoint_v1.bin`. Loading it and
   continuing must match an uninterrupted default-interval trajectory.
4. Compare default-interval measurement and summary lines byte-for-byte with
   `trajectory_v1.jsonl`. Repeated runs and split/resumed runs must retain the
   existing byte-equality gates.
5. Write a terminal numerics record with rebuild counts, raw and per-site drift
   maxima, and a finite-status flag. A nonfinite status must remain JSON valid
   and must make statistical analysis reject the run.

## Pre-rebuild drift gate

For each fixed case, construct two solvers with identical fields and random
streams. The candidate uses `interval=M` with no separate after-sweep rebuild.
The probe uses `interval=M+1` with boundary recomputation disabled. Their
arithmetic is identical until the candidate's final rebuild. After one sweep:

- both Green matrices and the stabilized reference must be finite;
- acceptance and attempt counters must match;
- the candidate boundary Green must equal the probe's stabilized
  `green_at_slice(0)` bitwise;
- the probe's pre-rebuild Green must differ from that stabilized reference by
  at most `2e-8` in absolute Frobenius norm and `2e-8` in maximum absolute
  diagonal error.

Run fixed cases at `L=2, M=160, dtau=0.05` and production-shaped
`L=14, M=67, dtau=0.1`, all at `U=5` and `mu=-0.692232`. Use seeds `20261231`,
`20261232`, and `20261233` for each case. Record every error. Any failure blocks
the selected candidate for shakedown use.

## Bounded interval scan after the per-sweep rejection

Instrument every scheduled rebuild. Before replacing the propagated Green
matrix, compute its absolute Frobenius, per-site Frobenius, and maximum diagonal
differences from the stabilized matrix already required for the rebuild. The
per-site metric is `||delta G||_F/N`, where `N=Lx*Ly`. It replaces the absolute
Frobenius acceptance metric for this cross-size scan because the absolute gate
rejected the per-slice control at `N=196` while passing it at `N=4`. The raw
absolute values remain recorded. This instrumentation must make nonfinite drift
sticky and must not alter fields, random-stream consumption, acceptance
decisions, or rebuild arithmetic.

Scan intervals `{1,2,4,8,16,32}` with boundary recomputation enabled. Run four
sweeps for each of the six fixed cases above. Record rebuild counts and the
maximum drift over every rebuild, not only sweep boundaries. Require the
expected rebuild count and a bitwise boundary Green match for every case.

An interval passes only when its maximum per-site Frobenius and maximum
diagonal errors both remain at most `2e-8` across every rebuild in every case.
Any nonfinite propagated matrix, stabilized matrix, or drift value rejects the
interval. Select the largest passing interval for the remaining statistical
gates. If only interval one passes, the cadence upgrade
has no validated speed path and the upgraded shakedown stops for review.
Interval `M` is excluded after its recorded failure.

The selected interval and all maxima must be added to the outcome record before
the upgraded shakedown is declared. The shakedown must also retain per-segment
drift maxima so a later excursion blocks production sizing.

## Response and gauge gates

Run the existing stochastic exact-response comparisons at interval one and the
selected interval.
Retain the current exact-diagonalization tolerances, NaN/Inf rejection, nonzero
longitudinal momentum, and independently nonzero 2D momentum checks. The
sampled longitudinal gauge residual `Lambda_L-minus_kinetic_x` must agree
between default and candidate cadences within three combined standard errors.
Use pairwise blocking through the coarsest level retaining at least eight
blocks. Exhaustive fields established a finite-Trotter residual in both paths,
so a zero-residual gate at fixed `dtau` cannot distinguish cadence correctness.
The Trotter scan must instead show contraction of the absolute residual. The
shakedown retains its separate zero-residual gate at its declared `dtau`.

Exhaustive-field response checks remain estimator regressions. They do not
count as cadence coverage because they perform no stochastic slice updates.

## Trotter-convergence gate

At fixed `beta=8`, use the three-site longitudinal response with `U=2`,
`mu=-0.3`, and the selected candidate. This is the historical `1.27613`
reference geometry, confirmed by exact diagonalization. Scan `M=40,80,160`,
with `dtau=8/M`, 1,000 warmup
sweeps, and 4,000 measured sweeps. Use seed `20261300+M`. Record the exact
reference, sampled mean, and standard error at each step.

Require finite values and absolute DQMC/exact differences below `0.15`, `0.06`,
and `0.03` respectively. The absolute response difference and the absolute
longitudinal gauge residual must both decrease from `M=40` to `M=80` and from
`M=80` to `M=160`. A failure blocks the candidate until the numerical path is
reviewed. These thresholds are declared before the new scan.

## Acceptance

All deterministic, drift, response, gauge, Trotter, and existing CTest gates
must pass under the 20 GB user scope. Record actual values and negative results.
Only then may the upgraded shakedown protocol use the selected interval. A
passing correctness gate does not authorize a production grid or a performance
claim.
