# Green drift diagnostic outcome, 2026-12-30

## Status

Numerical remediation is active. No production grid, performance claim, or acceptance-bound change is active.

## First segment-two replay

The original-library replay completed 82 additional sweeps from the preserved segment-one checkpoint and stopped at sweep 182 with exit status 3. It reproduced the original segment-two diagonal maximum exactly: `3.2026991836353602e-08`, exceeding the unchanged `2e-8` bound. The per-site Frobenius maximum was `1.0173568697333446e-08` and remained below that bound.

The input checkpoint hash passed. The diagnostic source, preserved library, debug binary, and GDB script hashes are under `data/runs/green_remediation_20261230/BUILD.sha256` and `DEBUG_BUILD.sha256`.

## Rebuild trace

A debug build using the same numerical source recorded every rebuild. The first threshold exceedance occurred at **slice 44 of sweep 182**. Later rebuilds retained the same maximum, and the diagnostic stopped after the sweep as designed. The per-sweep maxima matched the original-library replay exactly.

The first replay and trace therefore establish the failing cadence position without relying on the final per-segment summary alone.

## Interval-one comparison

The interval-one cadence comparison also failed, this time at sweep 140 after 40 sweeps. Its cumulative per-site Frobenius maximum was `1.4042493413364988e-07`, and its diagonal maximum was `1.6870275665326062e-07`. Both exceed the unchanged `2e-8` bound. Interval one is therefore not a simple fallback.

A one-sweep control executed 67 rebuilds, confirming interval-one behavior before the full comparison. The one-sweep header was emitted before the cadence setter ran and is not used as cadence evidence; the rebuild count is the direct evidence.

The interval-one trace located the first exceedance at slice 45, site 38. The propagated diagonal was `-6.2695753558833491` and the stabilized diagonal was `-6.2695751871805925`, giving the recorded `1.6870275665326062e-07` error. The reference value itself is far outside the usual 0–1 Green diagonal range, so conditioning of the stabilized inverse must be checked rather than treating all error as propagation drift.

The compile-time condition probe measured `middle_rcond=6.77905e-12` at the failing slice. This confirms that the stabilized inverse is severely ill-conditioned and that a double-precision LU inverse cannot provide a reliable reference there.

The first remediation attempt used a long-double inverse only when `rcond` was nonfinite or below `1e-10`; ordinary matrices retained the original LU path. That attempt still failed at sweep 140, with per-site Frobenius `1.3739648240203495e-07` and diagonal `1.6336638442027152e-07`. The stabilized inverse is therefore only part of the problem.

A second implementation uses long double for the LDR product, Green updates, and propagation, while preserving the double-precision B-matrix checkpoint format. A new inverse regression test covers an ill-conditioned diagonal matrix. The first long-double sweep completed with per-site Frobenius `1.4038606063601202e-13` and diagonal `3.4191920128545661e-13`, compared with `6.2227815777516231e-10` and `1.6163589355855379e-09` for the original interval-one path. The preliminary run recorded sweeps 101 through 103 below the `2e-8` bound, then was stopped because its 100-sweep setting would continue to sweep 200 after a pass at 140. Its `wide_condition.*` artifacts are preserved without a final checkpoint. The exact 40-sweep replay completed through sweep 140 as `wide_to140.*` with exit status zero and a final checkpoint. Its cumulative maxima were `1.8589452914661636e-11` per site and `2.216840990290625e-11` diagonal, both finite and below `2e-8`. It recorded 2,680 rebuilds over 40 sweeps, directly confirming 67 rebuilds per sweep at `L=14,M=67`. The long-double replay is substantially slower than the double-precision runs. Fresh Release configuration and compilation completed; full CTest validation is active.

## Artifacts

- `data/runs/green_remediation_20261230/segment2_drift.jsonl`: per-sweep cumulative maxima and first crossing.
- `segment2_drift.chk`: checkpoint at the first crossing.
- `segment2_drift.exit` and `segment2_driver.log`: exit status and driver evidence.
- `segment2_trace.gdb.log`: every rebuild through the first crossing.
- `segment2_trace.jsonl` and `segment2_trace.chk`: trace-run output and checkpoint.
- `interval1_smoke2.jsonl`: one-sweep interval-one control.
- `interval1_segment2.*`: completed double-precision interval-one comparison.
- `wide_condition.*`: preserved preliminary long-double sweeps 101 through 103, stopped to correct the replay bound.
- `wide_to140.*`: completed exact 40-sweep long-double replay through sweep 140, including its final checkpoint and exit status.

The failed original shakedown and all diagnostic files remain preserved.
