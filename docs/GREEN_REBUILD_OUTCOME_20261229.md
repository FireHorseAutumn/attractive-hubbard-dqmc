# Green rebuild-cadence evidence, 2026-12-29

## Per-sweep candidate rejected

The predeclared `interval=M` candidate failed the first drift gate. The build
succeeded. Core, checkpoint, and analysis tests passed. The new drift test
failed all six fixed cases. The candidate boundary rebuild itself matched the
stabilized reference bitwise and candidate/probe counters matched. The failure
is the update and propagation drift before that rebuild.

| Lattice | Slices | Seed | Frobenius drift | Maximum diagonal drift |
|---|---:|---:|---:|---:|
| `2x2` | 160 | `20261231` | `4.8737027296824005` | `0.93095057651146784` |
| `14x14` | 67 | `20261231` | `503.00993037853789` | `3.0899560645738835` |
| `2x2` | 160 | `20261232` | `2.5779405102095909` | `0.40748325473713831` |
| `14x14` | 67 | `20261232` | `379.03059516642242` | `2.9206611223009977` |
| `2x2` | 160 | `20261233` | `1.9940821671355207` | `0.38004877871115406` |
| `14x14` | 67 | `20261233` | `5727.3364494718417` | `11.70217665063141` |

The declared bound was `2e-8` for both error measures. It remains unchanged.
`interval=M` is blocked for shakedown use. The raw scoped CTest journal is
preserved at `data/runs/green_cadence_20261229/per_sweep_drift_failure.log`.

The next gate is a bounded scan of smaller intervals. It must measure drift at
every rebuild rather than only at the sweep boundary. No shakedown or production
run is authorized by this intermediate implementation.
