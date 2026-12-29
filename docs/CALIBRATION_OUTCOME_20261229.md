# Calibration outcome, 2026-12-29

## Result

The bounded approximate-density gate passed. One candidate was generated at
`mu=-0.692232`, and one independent validation confirmed that selection. The
unchanged driver used `L=14`, `T=0.15`, `dtau=0.1`, `U=5`, 20 warmup sweeps,
and 32 measured sweeps in both runs.

| Stage | Seed | Mean density | Sample SD | Naive SE | Blocked SE | ESS |
|---|---:|---:|---:|---:|---:|---:|
| Candidate | `20261229` | 0.4988531875 | 0.024398071 | 0.004313010 | 0.007859380 | 13.421078 |
| Validation | `20261230` | 0.48884446875 | 0.014565560 | 0.002574851 | 0.002763478 | 32.000000 |

Both actual means satisfy the predeclared `[0.48, 0.52]` bracket. The candidate
had `tau_int=1.192155`; validation had `tau_int=0.5`. These short-run estimates
describe the sampled series and do not establish equilibrium independence.
Only one of the four allowed candidates was needed. No candidate was discarded
or rerun to obtain acceptance.

The validation three-standard-error interval using the largest declared
uncertainty estimate was `[0.480554036, 0.497134902]`. The acceptance rule uses
the actual mean, so the interval does not reverse the passed gate. It also does
not prove that the equilibrium density equals 0.5. The 1,000-sweep shakedown
must reapply the same density tolerance with a third seed and better statistics.

The validation gauge residual mean was `0.002546063` with reported standard
error `0.001823391`; its three-standard-error interval contains zero.

## Decision

`calibration_state.json` records `outcome=validated` and
`shakedown_authorized=true`. The shakedown chemical potential is fixed at
`-0.692232`, with predeclared seed `20261231`. This authorizes only the
autocorrelation shakedown. Production still requires a valid shakedown and a
separately committed grid and sizing protocol.

## Raw evidence

All raw evidence is under `data/runs/recalibration_20261229/`.

- Candidate analysis: `candidate_01_mu_m0p692232_analysis.json`.
- Candidate JSONL SHA-256:
  `3900c7db523558759bdedb3ce2fba49cff9ce74e9cbeef5586377346a3231e84`.
- Candidate checkpoint SHA-256:
  `e49f149b65900a679b01db8b98e4801830d052a8a0cfad1ddf1d7c1143be1df9`.
- Validation analysis: `validation_mu_m0p692232_analysis.json`.
- Validation JSONL SHA-256:
  `9940d19b0e1bb06755c890a7e668ec3067fdd370656d6f8e9a86aba6a9af2ec0`.
- Validation checkpoint SHA-256:
  `7e5b8a0819228bf462929614564838decd67f11be5992aff9620f16dfceb09d7`.
- Binary SHA-256:
  `02bacecf60fa3778fd22a53ab79298c2a6ccc71196f3d761c09429a08192c58b`.
- Source for the run: `dc4bd3d538d66e067d6cbf92e816b2d0a37ef2ad`.
- `monitor.jsonl` preserves exact start/end events and commands.
- `calibration_runner.log` preserves the final machine-readable gate result.

The fresh numerical baseline passed CTest 4/4. The new analysis tests and full
suite passed 5/5 before calibration. Raw driver timings are retained as run
provenance only; no performance claim is made.
