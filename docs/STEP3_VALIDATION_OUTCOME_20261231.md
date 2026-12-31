# Step 3 validation and freeze outcome, 2026-12-31

## Decision

Step 3 is complete. The long-double numerical candidate is frozen with `green_rebuild_interval=1`. All nine required checks pass across the full-suite attempt and the explained CLI fixture rerun. No production `Tc` run or performance claim is authorized by this outcome.

## Candidate identity

- Frozen commit: `51657a0fc9c29ffb48b96093a46fa50bc3f2b363`
- Base Git commit: `93a3725f5637d72fc6c9ee4d34d039f7eb34d634`
- Numerical state: uncommitted long-double LDR product, Green updates, and propagation, with double-precision B-matrix checkpoints
- Build: Release, Ninja, `CMAKE_EXE_LINKER_FLAGS=-fuse-ld=mold`
- Compiler: GNU C++ 16.2.1 20261029 (Red Hat 16.2.1-3)
- Build directory: `build/remediation`
- Replay executable: `build/green_remediation/drift_replay_condition`
- Replay cadence: interval one, confirmed by 67 rebuilds per `L=14,M=67` sweep
- Final source, patch, and artifact identities: `step3_final_identity.txt`, `step3_final_source.sha256`, and `step3_final_artifacts.sha256`

Interval two retains the preserved long-run drift failure and is not selected.

## Step 2 replay

The exact 40-sweep replay through sweep 140 completed with exit status zero and a final checkpoint. Cumulative drift maxima were `1.8589452914661636e-11` per site and `2.216840990290625e-11` diagonal, both below `2e-8`. The run recorded 2,680 rebuilds over 40 sweeps.

## Step 3 full-suite result

The full Release CTest attempt used four workers under the 20 GB scope. It finished in 7,102.47 seconds with eight of nine tests passing:

- `core`: 29.03 seconds
- `current`: 79.07 seconds
- `current_cadence`: 194.85 seconds
- `checkpoint`: 2.39 seconds
- `cadence_drift`: 7,099.97 seconds, passed
- `analysis`: passed
- `parallel`: passed
- `parallel_real`: passed
- `cli_reproduction`: failed only on the committed JSONL fixture

The complete log is `step3_ctest_parallel.log`.

## CLI fixture diagnosis and rerun

The CLI failure was confined to the final Green-drift diagnostics. Every measurement, summary value, and checkpoint byte matched the committed fixture. The checkpoint SHA-256 was `634f2e510c5e085daf5e4f1234a237a5f79901bcf19cbfbb7d87805339786256` in both cases.

The old diagnostic values were:

- Frobenius drift: `5.5851609192459894e-15`
- Per-site Frobenius drift: `1.3962902298114974e-15`
- Diagonal drift: `2.3314683517128287e-15`

The remediated values were:

- Frobenius drift: `3.522366401048073e-15`
- Per-site Frobenius drift: `8.8059160026201826e-16`
- Diagonal drift: `1.5665095089156811e-15`

The trajectory and checkpoint were otherwise identical, so only the expected diagnostic record changed. The fixture was deliberately updated from the generated trajectory. The CLI rerun passed in 0.10 seconds with exit status zero, recorded in `step3_cli_rerun.log`.

## Freeze and next activation

The selected source and interval-one cadence are frozen by the hashes above. The next activation order is tight-binding Q1/Q4 review, then Kubo R5. The DQMC GPU replay is deferred until a later joint session with Ian. Step 4 and production remain gated.
