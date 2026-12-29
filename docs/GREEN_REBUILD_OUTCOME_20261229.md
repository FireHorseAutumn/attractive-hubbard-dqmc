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

## Response and Trotter gates remain open

The first statistical run failed two predeclared gates. The ordinary
exact-response tolerances passed at both intervals. Interval two did not change
any sampled value in these small systems.

The longitudinal gauge residual was `0.020391585039751` at both intervals one
and two. The coarsest-block standard error was `0.000569867`, giving a
three-standard-error tolerance of `0.0017095998933657`. The interval excludes
zero. The existing absolute response/kinetic tolerance of `0.03` passed, as did
the exact-diagonalization response tolerances. This is a gate failure in the
existing estimator or its acceptance convention, not a cadence-specific result.
It requires root-cause work before the cadence can advance.

The fixed-beta Trotter probe used two sites at `U=2` and `mu=-0.3`. Its exact
response was `1.9402841184608`, so it does not match the historical
`1.27613` reference geometry. Results at interval two were:

| Slices | DQMC | Standard error | Absolute error |
|---:|---:|---:|---:|
| 40 | `2.1840926267048` | `0.00824262` | `0.243809` |
| 80 | `1.99934` | `0.00774776` | `0.0590527` |
| 160 | `1.93892` | `0.00763294` | `0.00136126` |

The error decreased at every step and the `M=80,160` bounds passed. The `M=40`
bound of `0.15` failed. The two-site geometry also does not implement the
intended historical scan. No threshold has been relaxed and interval two has
not advanced to shakedown use. Raw output is in
`data/runs/green_cadence_20261229/response_gauge_trotter.log`.

## Exhaustive-field gauge diagnosis and Trotter geometry

Exhaustive summation over every auxiliary field proves that the small-system
longitudinal residual is already present in the finite-Trotter estimator. It is
not sampling noise and cannot distinguish the two rebuild cadences.

| Slices | Enumerated response | Enumerated kinetic | Enumerated residual | Exact residual |
|---:|---:|---:|---:|---:|
| 1 | `0.20557409434919952` | `0.19847621004175572` | `0.0070978843074437914` | `-3.0531133177191805e-16` |
| 2 | `0.39749285733010142` | `0.38201524425226213` | `0.015477613077839292` | `-9.9920072216264089e-16` |
| 3 | `0.56685655872893581` | `0.54267705946820233` | `0.024179499260733484` | `-2.3314683517128287e-15` |
| 4 | `0.71246230796339727` | `0.67981574608040629` | `0.032646561882990976` | `-2.6645352591003757e-15` |

The exact three-site longitudinal response at `beta=8` is
`1.2761329271029069`, with exact kinetic `1.2761329271029187`. This matches the
historical `1.27613` Trotter table. The two-site probe used the wrong geometry
for that comparison.

The cadence gate must therefore test equality of default and candidate gauge
residuals and contraction of the residual as `dtau` decreases. A zero-residual
gate at finite `dtau` tests the known discretization bias in both paths. The
upgraded shakedown keeps its independent zero-residual statistical gate at its
fixed `dtau`; this diagnosis does not relax that gate. Raw exhaustive evidence
is in `data/runs/green_cadence_20261229/gauge_exhaustive_probe.log`.

## Full cadence validation passed

The complete fresh Release CTest suite passed **7/7** in `528.24 s` under the
20 GB scope. It covered core numerics, default and interval-two response,
checkpoint continuation and rejection paths, the bounded drift scan, deterministic
CLI reproduction, and analysis tests. Raw output is in
`data/runs/green_cadence_20261229/full_ctest.log`.

The three-site Trotter scan at interval two passed every declared response and
residual-contraction gate:

| Slices | Exact | DQMC | Absolute response error | Gauge residual |
|---:|---:|---:|---:|---:|
| 40 | `1.27613` | `1.36062` | `0.0844854` | `0.0815158` |
| 80 | `1.27613` | `1.29616` | `0.0200289` | `0.0217123` |
| 160 | `1.27613` | `1.27268` | `0.0034489` | `0.00518503` |

Default and interval-two longitudinal residuals were identical in the sampled
control. The exact-response and independently nonzero 2D checks passed. Default
measurement and summary records remained byte-identical to the version-1
fixture. Version-1 checkpoint continuation matched the uninterrupted trajectory
and final version-2 checkpoint. New numerics records include rebuild counts,
finite status, raw and per-site drift maxima, and diagonal maxima. Shakedown
analysis has a separate numerical drift gate alongside the six statistical gates.

The validated implementation is commit `b84bf6f`. Bounded independent-run
parallelism is next. The upgraded shakedown and production grid remain separate
steps.
