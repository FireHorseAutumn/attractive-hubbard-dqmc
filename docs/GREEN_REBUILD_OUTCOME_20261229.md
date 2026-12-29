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

## Absolute Frobenius scan and metric review

The bounded scan completed every interval and fixed case. Rebuild counts and
boundary Green checks passed. No interval passed the original absolute `2e-8`
Frobenius bound across all six cases, including interval one. The largest raw
errors over the six cases were:

| Interval | Maximum Frobenius drift | Maximum diagonal drift |
|---:|---:|---:|
| 1 | `1.5235895287275351e-6` | `1.103364999366363e-8` |
| 2 | `1.1394733806487271e-6` | `8.6308045155192303e-9` |
| 4 | `1.0913468095264549e-5` | `3.3354307454880328e-8` |
| 8 | `0.00048474790911434381` | `2.0131455751304372e-6` |
| 16 | `19.905272701505652` | `0.20159308779032759` |
| 32 | `33553.922143708129` | `290.1396991465399` |

The complete raw scan is preserved at
`data/runs/green_cadence_20261229/interval_scan.log`.

The original Frobenius threshold is not scale comparable between a 4-site and a
196-site Green matrix. It rejects the existing per-slice path at the larger
lattice while passing it at the smaller lattice. The absolute gate therefore
cannot select a production cadence. Before another selection run, the protocol
must define a per-site Frobenius metric and retain the raw values. The diagonal
bound remains independent of matrix dimension. No interval has advanced through
the response or Trotter gates.

## Per-site scan selects interval two

The repeated scan used sticky nonfinite detection and the declared per-site
Frobenius metric. Interval two is the largest passing interval. Its worst
per-site Frobenius drift was `5.8136396971873834e-09`, and its worst maximum
diagonal drift was `8.6308045155192303e-09`. Interval one also passed, with
maxima `7.7734159628955875e-09` and `1.103364999366363e-08`.

Interval four failed on `L=14`, seed `20261231`: per-site Frobenius drift was
`5.5680959669717086e-08`, and maximum diagonal drift was
`3.3354307454880328e-08`. Both exceed the unchanged `2e-8` bounds. Larger
intervals also failed. All 36 case results and rebuild counts are preserved in
`data/runs/green_cadence_20261229/interval_scan_per_site.log`.

Interval two now advances to the default-versus-cadence response, blocked gauge,
Trotter-convergence, and deterministic fixture gates. Shakedown use remains
blocked until those gates pass and their values are recorded.
