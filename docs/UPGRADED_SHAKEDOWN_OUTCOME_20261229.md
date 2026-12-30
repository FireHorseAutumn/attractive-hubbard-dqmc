# Upgraded L=14 shakedown outcome, 2026-12-29

## Decision

The upgraded shakedown is **invalid for production sizing**. All six original
completeness and statistical gates passed. The additional Green drift gate
failed. `production_sizing_authorized` is `false`.

No tolerance, seed, warmup, sweep count, cadence, or analysis threshold changed
after seeing the results. No production grid was launched.

## Fixed run identity

- Source: `5f993cd525652e0f2ab04d7de085060eab3ff076`
- Executable SHA-256:
  `32a2731b76a6f8198b68bfeef756368f04c39ad2a78ac4baf374beb7c08efd89`
- Plan SHA-256:
  `53f5591be666c14dc5082714fa0012799cf68fc9af8188266eb1677e887444e4`
- Analysis SHA-256:
  `7ac1cadfc6aaece9863b2b3ddad71a80364ec1928b83cba11e8c3a0737f44e47`
- Runner-state SHA-256:
  `d1240bd5b0bd58f8d8221890ffd908f451dbf8b2dd5389c2d443a2713e87890a`
- `L=14`, `T=0.15`, `beta=6.7`, `dtau=0.1`, 67 slices, `U=5`
- Fixed `mu=-0.692232`, seed `20261231`
- Green rebuild interval two with recomputation after every sweep
- 200 warmup sweeps, followed by ten consecutive 100-sweep measured segments
- One coordinator job with `max_jobs=1`; one successful attempt per segment

The protocol is `docs/SHAKEDOWN_PROTOCOL_UPGRADED_20261229.md`. Raw evidence is
under `data/runs/upgraded_shakedown_20261229/`. The complete machine-readable
report is `shakedown_analysis.json` in that directory.

## Gate outcomes

| Gate | Result | Evidence |
|---|---|---|
| Complete finite segmented run | Pass | Exact sweep numbers 1 through 1,000, ten segments, finite values, exact headers, and one summary and numerics record per segment |
| Green drift within bounds | **Fail** | Seven diagonal exceedances and two per-site exceedances against the fixed `2e-8` bound |
| Density mean in `[0.48, 0.52]` | Pass | `0.498023580` |
| Gauge three-standard-error interval contains zero | Pass | `[-0.0009629172738830121, 0.0019841068738830126]` |
| Every autocorrelation window converged | Pass | Every raw and derived channel has a converged bounded Sokal window |
| Density and `rho_s` have at least 30 effective samples | Pass | Density `80.634622`; `rho_s` `1000.0` |
| Density and `rho_s` split halves agree within three combined standard errors | Pass | Density ratio `2.467368`; `rho_s` ratio `1.224605` |

## Channel statistics

The reported standard error is the maximum of the naive, autocorrelation-aware,
and coarsest admissible pairwise-blocking estimates. The saved analysis also
contains every blocking level, Sokal window, three-standard-error interval, and
split-half summary.

| Channel | Mean | Sample SD | Naive SE | `tau_int` | Effective samples | Reported SE |
|---|---:|---:|---:|---:|---:|---:|
| Density | 0.498023580 | 0.022445158 | 0.000709778 | 6.200810 | 80.634622 | 0.002499550 |
| Energy | -296.629521 | 22.674065 | 0.717016896 | 0.561852 | 889.913751 | 1.051856427 |
| Double occupancy | 0.162657538 | 0.022553729 | 0.000713212 | 1.143710 | 437.173719 | 0.001080183 |
| Pair structure | 22.25416888 | 116.469892 | 3.683101367 | 0.5 | 1000.0 | 4.720893923 |
| `minus_kinetic_x` | 0.517478186 | 0.057700672 | 0.001824655 | 0.810531 | 616.879412 | 0.002323169 |
| `lambda_T_qy1` | 0.521362131 | 0.586401740 | 0.018543651 | 0.5 | 1000.0 | 0.019904887 |
| `lambda_L_qx1` | 0.517988781 | 0.060730438 | 0.001920465 | 0.797092 | 627.279920 | 0.002424799 |
| `rho_s` | -0.000970986 | 0.147813618 | 0.004674277 | 0.5 | 1000.0 | 0.004937339 |
| Gauge residual | 0.000510595 | 0.012846774 | 0.000406251 | 0.5 | 1000.0 | 0.000491171 |

The density split halves are `0.503083256` and `0.492963904`. Their signed
second-minus-first difference is `-0.010119352`, with combined reported
standard error `0.004101273890`. The `rho_s` halves are `0.006553943` and
`-0.008495916`, with difference `-0.015049859` and combined reported standard
error `0.012289565`.

## Green drift evidence

Both drift metrics had to be no greater than `2e-8` in every segment. A segment
passes only when both metrics satisfy that bound.

| Segment | Per-site Frobenius drift | Maximum diagonal drift | Segment result |
|---:|---:|---:|---|
| 1 | 1.513029987e-8 | 1.863659160e-8 | Pass |
| 2 | 1.017356870e-8 | **3.202699184e-8** | Fail: diagonal |
| 3 | 1.818073253e-8 | **1.560707403e-7** | Fail: diagonal |
| 4 | 1.429364344e-8 | **4.412115562e-8** | Fail: diagonal |
| 5 | 1.040420199e-8 | 1.614661693e-8 | Pass |
| 6 | **4.141086745e-8** | **2.901798496e-8** | Fail: both |
| 7 | 9.799903380e-9 | **2.141761435e-8** | Fail: diagonal |
| 8 | 1.107132094e-8 | 1.809523131e-8 | Pass |
| 9 | **4.559761196e-8** | **1.430596235e-7** | Fail: both |
| 10 | 1.957573344e-8 | **3.411359906e-8** | Fail: diagonal |

Every segment had finite drift status and a positive rebuild count. The first
segment performed 10,200 rebuilds including warmup; each later segment performed
3,400. Only segments one, five, and eight passed both drift bounds.

## Production-sizing arithmetic

The predeclared diagnostic formula is
`N_i=ceil(2*tau_int_i*200)`. These values describe the measured run. They do
not authorize production because the drift gate failed.

| Channel | `N_i`, measured sweeps |
|---|---:|
| Density | 2481 |
| Energy | 225 |
| Double occupancy | 458 |
| Pair structure | 200 |
| `minus_kinetic_x` | 325 |
| `lambda_T_qy1` | 200 |
| `lambda_L_qx1` | 319 |
| `rho_s` | 200 |
| Gauge residual | 200 |

The maximum is 2,481 from density. Under a valid shakedown, the protocol would
round that maximum upward to 2,500 measured sweeps per independent seed. This
run is invalid, so that rounded value is not an approved production size.

## Verification and coverage

The coordinator exited successfully. An independent invocation of
`build_report` on the ten saved streams reproduced the complete saved analysis
exactly. A separate hash audit verified the analysis, runner state, calibration
state, executable, every segment's measurement stream, checkpoint, and driver
log. It also verified successful results, source and executable identity, and
the checkpoint linkage from each segment to its predecessor.

This is a statistical and numerical shakedown, not a `Tc` result or admitted
performance measurement. The six original gates establish the quality of the
measured statistical record. The failed drift gate establishes that the
interval-two Green path is not reliable enough to size a production campaign.
