# Validation and reproduction notes

Updated 2027-01-02.

At source `5f993cd`, the determinant core, connected current-response path,
checkpoint integrity,
Green rebuild-cadence validation, bounded independent-run execution, and
deterministic CLI reproduction passed CTest 9/9. Long-slice responses are
finite, and the beta=8 response approaches the exact reference as dtau
decreases. Production helicity-modulus and `Tc` calculations remain to be done.

Step 3 completed on 2026-12-31. The long-double candidate is frozen with
interval-one rebuilds. All nine required checks pass across the full Release
attempt and the explained CLI fixture rerun. The source, executable, fixture,
and artifact identities are in `data/runs/green_remediation_20261230/step3_final_identity.txt`.
See [the Step 3 outcome](docs/STEP3_VALIDATION_OUTCOME_20261231.md).

The [bounded GPU replay design](docs/GPU_REPLAY_DESIGN_20270101.md) is active.
G0 extracted the shared checkpoint codec at
`2ebfe220ecd374cabdd524909f42fea0eab2065a` without changing the default host
numerical path. The complete Release gate passed 9/9 in 9,050.53 seconds.
Version-1 loading and byte-identical version-2 re-save are covered. Evidence is
in `data/runs/gpu_replay_20270101/g0/attempt_0001/`.

LU attempt `0001` was stopped for possible power loss after ten complete sweeps
and a partial sweep 111. Its partial artifacts are preserved without a gate
verdict. Attempt `0002` completed all 40 sweeps with exact trajectory and final
checkpoint equality. All 5,362 solves were finite and full rank with exactly
nonzero pivots. Minimum nonzero pivot/max-pivot ratios were
`2.665168474313352e-13` at `identity_right` and `7.293961326574548e-11` at
`identity_middle`. The simplified full-rank GPU LU contract applies to this host
long-double trace only. Characterization tools are published at `b4d8896`.

The initial GPU candidate is published at `0316f2b`. CUDA 13.2.51 and architecture 120
require the installed supported GCC 15 host compiler on this machine. The
`gpu_real`, `gpu_matrix`, and `gpu_ldr` tests and analysis gate pass. TwoProd's
normal-boundary oracle and a column-major test index were corrected. Tight DD
reconstruction checks use independent 113-bit `__float128` products with their
original tolerances. Evidence is in
`data/runs/gpu_replay_20270101/g1_g2/attempt_0001/`.

FP64 G3 passed all hard gates. The original DD attempt stopped incomplete after 3h11m with only its header and no checkpoint. Nsight showed 99.8 percent of initial DD kernel time in single-thread QR factorization and Q formation. Implementation increments `f60937e`, `9164749`, `99cc333`, and `cf579a2` parallelize QR/LU, pivots, Householder division, and reflector stages. Ordered dot sums and serial failure oracles remain intact. Focused GPU tests and racecheck pass. A row-major variant was rejected as slower. Complete profiling evidence is under `data/runs/gpu_replay_20270101/profiling/`. DD G3 passed in `dd/smoke_0002` with exact counters, 67 rebuilds, raw per-site drift `3.6076294216617678e-15`, diagonal drift `1.8469765978327978e-14`, and the pinned checkpoint. Its 11m33s wall time is correctness provenance only.

G4 passed in `fp64/complete_0001` with all 40 sweeps, exact counters, 2,680 rebuilds, the sweep-140 drift crossing, and the common checkpoint. The first attempt timed out after 27 valid sweeps. A fresh continuation used the sweep-127 boundary checkpoint and completed 13 more sweeps with exit code 3. `analysis/merge_gpu_replay.py` reconstructed the 27+13 record, and its unit coverage passed in the analysis suite. G5 was halted by Ian after nine valid sweeps through sweep 109. Its boundary checkpoint and all artifacts are preserved in `dd/attempt_0001/stop_record.json`. G6, G7, Step 4, production sizing, and the production grid are unlaunched. No further execution is authorized without fresh owner activation. The frozen host long-double solver at `51657a0` remains the correctness baseline and fallback.

[ROADMAP.md](ROADMAP.md) is the sole owner of the current plan, current
position, and next action. This file retains implementation and reproduction
details and dated validation records.

## Reactivation and upgraded-shakedown evidence

- **2026-12-29 activation:** Ian reactivated DQMC with an order for a
  validated Green rebuild-cadence upgrade, bounded independent-run parallelism,
  then a fresh shakedown with the upgraded numerics. The production grid was
  deferred, and no production `Tc` launch was approved.
- **Upgraded-shakedown outcome:** the run completed all ten segments and 1,000
  measurements at source `5f993cd` with Green rebuild interval two. All six
  original completeness and statistical gates passed. The Green drift gate
  failed: seven segments exceeded the diagonal bound and two also exceeded the
  per-site bound. The result is invalid for production sizing. Commit `6231320`
  records the complete gates, channel statistics, drift evidence, and sizing
  arithmetic. That outcome blocked production sizing and did not activate a new
  cadence or rerun. Both old-cadence attempts ended during warmup without
  measurements or a checkpoint.

### 2026-12-30 Green drift localization and replay setup

Cwen Option B completed its implementation and focused correctness gates, and the queued numerical remediation was activated. The fixed protocol is `docs/GREEN_REMEDIATION_PROTOCOL_20261230.md`. The replay source compiled against the preserved original solver library after one local argument-parsing correction. The input checkpoint hash passed, and the segment-two replay reproduced the original diagonal maximum exactly at sweep 182. The rebuild trace located the first exceedance at slice 44. Only the diagonal gate failed; the per-site Frobenius gate passed. An interval-one comparison also failed at sweep 140, so it is not a simple fallback. The first interval-one exceedance was localized to slice 45, site 38, with `middle_rcond=6.77905e-12`. A long-double inverse alone still failed; the candidate uses long double for the LDR product, Green updates, and propagation. Its preliminary replay recorded sweeps 101 through 103 below the drift bound. That invocation was stopped to replace its 100-sweep setting with an exact 40-sweep run through sweep 140, preserving the `wide_condition.*` artifacts and starting `wide_to140.*`. Preliminary evidence is in `docs/GREEN_REMEDIATION_OUTCOME_20261230.md`. The invalid shakedown remains negative evidence; that setup did not authorize a production grid, new scientific sizing, performance claim, or tolerance change.

### 2026-12-29 upgrade-first order (historical record)

1. **Green rebuild cadence.** Implement and validate less frequent full
   stabilized Green rebuilds with rank-1 updates between rebuilds. Gate the
   upgrade on long-slice drift, exact response, gauge, Trotter convergence, and
   checkpoint equivalence. Do not use it for the shakedown until those gates
   pass.
2. **Independent-run parallelism.** Add explicit parallel execution for
   independent temperatures, lattice sizes, and seeds, with bounded concurrency,
   isolated output and checkpoint paths, and per-job evidence. Preserve the
   100 W power limit. Runtime data remains scientific provenance unless a
   separate performance session is admitted.
3. **Upgraded shakedown.** Predeclare and run a fresh shakedown using the
   validated cadence and parallel runner. Record its outcome and sizing
   evidence. The production grid remains a separate later decision.

### 2026-12-29 calibration and interrupted shakedown

A fresh Release build passed CTest 4/4 before any new scientific run. The
bounded approximate-density protocol and statistical runner are committed as
`dc4bd3d`. The complete suite, including the new analysis tests, passed 5/5
before calibration. The candidate cap was four with 20 warmup and 32 measured
sweeps, candidate seed `20261229`, and one independent validation seed
`20261230`. The density target and tolerance remained `0.5` and `0.02`.

The first candidate at `mu=-0.692232` passed with density `0.4988531875`.
Independent validation with seed `20261230` passed at `0.48884446875`. The
outcome is committed as `35e78a9`. Commit `243cd0b` defines six shakedown
validity gates and the production sizing rule.

The initial shakedown task was killed during warmup before writing any
measurement or checkpoint. Its zero-byte files are preserved. The first
recovery used identical parameters under
`data/runs/recalibration_20261229/shakedown_recovery_01/`. Systemd records that
attempt ending after 43 minutes 2 seconds, also during warmup. Its JSONL and
log are zero bytes, no checkpoint exists, and its monitor contains only the
segment-start event. Both partial attempts remain preserved and excluded from
analysis. No process was active when this state was inspected before the
upgrade work.

### 2026-12-26 baseline and calibration evidence

The fresh Release CTest passed 4/4. The first MEAS-B admission failed on SW
Thermal Slowdown (`0x20`). The target-density calibration was stopped after
2h54m with no measurement output. A fresh quiet-window admission then passed
with only the allowed `0x400` bit. The admitted L=14/16/18 fixed-mu baseline
completed, but L=18 failed the declared gauge-bracket gate. No accepted
performance baseline is recorded. Raw validation is in
`data/runs/reactivation_20261226/baseline_validation.json`.

A separate 16-sweep diagnostic gave gauge mean -0.015173875 with standard
error 0.010129172 and a three-standard-error interval containing zero. This
supports a small-sample explanation without changing the original gate. A
bounded fixed-mu precalibration then exhausted its four refinements without a
candidate within 0.02 of density 0.5. The closest was 0.523101 at mu=-0.68.
The subsequent overnight refinement found a bracket candidate at mu=-0.67, but
its independent validation mean was 0.524110594, outside the same tolerance.
Those attempts stopped before the long shakedown. The successful
independent-seed protocol above resolved that calibration blocker.

## Reproduction target

Fontenele, Costa, dos Santos, and Paiva, Phys. Rev. B 105, 184502 (2022), report
results for the 2D square-lattice attractive Hubbard model at `<n>=0.5` and
`U/t=-5`:

- Fig. 3: `Tc/t=0.150±0.003`
- Table 1: `Tc/t=0.152±0.002`

The first production milestone is one critical-temperature point from the
helicity-modulus/Kosterlitz–Thouless analysis, not the full phase diagram.
GPU/RDMA acceleration and d-wave/cuprate interpretations are outside this scientific target.
The precision-aware GPU replay is active as an independent systems experiment.
[ROADMAP.md](ROADMAP.md) owns its activation order and gates.

## Source layout

- `docs/MODEL.md`: model, HS transformation, Green/update conventions, and
  response equations
- `include/dqmc/dqmc.hpp`, `src/dqmc.cpp`: lattice, exact references,
  determinant engine, local updates, basic observables, pairing, calibration,
  and per-slice stabilized Green recomputation
- `include/dqmc/ldr.hpp`: shared one-shot and incremental LDR factorization and
  inverse helpers
- `include/dqmc/current.hpp`, `src/current.cpp`: connected current-current
  response, exact tiny Kubo reference, and deterministic test support
- `tests/test_core.cpp`: core correctness tests
- `tests/test_current.cpp`: direct inverse tests, exhaustive-field response,
  nonzero longitudinal momentum, and 2D response tests

## Core numerical validation

The core tests cover the charge-channel discrete HS identity, determinant
ratios, Green updates, free-fermion and tiny interacting references, chemical
potential, pair operators, pair structure, and chemical-potential bisection.

The current implementation also retains checks for the `exp(2λs) R²` acceptance
ratio, column scaling for `B=A D`, cyclic `A/A^{-1}` propagation order,
one-dimensional self-hopping, diagonal chemical-potential terms, two-site-ring
current tests, and inverse column permutation in one-shot LDR reconstruction.

## Inverse identities and stabilized products

- `inverse_identity_plus` computes `(I+A)^{-1}`. Deterministic tests compare it
  with direct inversion on identity, diagonal, permutation, and
  well-conditioned matrices. An earlier probe used `(A+A^2)^{-1}` and did not
  test the intended identity.
- `inverse_inverse_plus(u,v)` computes `(u^{-1}+v)^{-1}` and is tested on
  identity, diagonal, permuted, and well-conditioned pairs. A near-singular pair
  is not used as an absolute-error acceptance case.
- Incremental `prepend_ldr` folds each new slice matrix into the decomposition
  with a fresh QR instead of forming an ill-conditioned long product. A
  40-factor reconstruction test passes at `1e-10` tolerance.
- `green_at_slice` uses the same stabilized decomposition. Green recomputation
  after every slice is enabled by default through
  `Parameters::green_rebuild_interval = 1`; larger intervals retain rank-1
  updates between scheduled rebuilds and require the cadence validation gates.

## Connected current response

For nonzero momenta with `<J>=0`, the full and connected current-current
responses coincide. The implementation evaluates

```
Λ = (2 Δτ/N) Σ_l -tr[J G(τ_l,0) J† G(0,τ_l)].
```

The slice products are

```
P_l = B_(l-1) … B_0
Q_l = B_(M-1) … B_l
G(τ_l,0) = (P_l^-1 + Q_l)^-1
G(0,τ_l) = -(Q_l^-1 + P_l)^-1.
```

`P` is built incrementally. Each `Q` is built independently with the same
prepend operation to preserve cyclic order. No direct long-product inverse is
used. The exact Kubo reference is compared only where the exact current
expectation vanishes, so full and connected response are consistent.

The response tests:

- reject NaN and Inf in every numerical comparison;
- use `qx=1` for the longitudinal gauge identity rather than `q=0`;
- test a 2x2 transverse response and an independently nonzero 2D momentum
  response;
- check the 2D diamagnetic term against exact diagonalization.

Current CTest results:

- Longitudinal: exact `1.27068`, DQMC `1.29743`, kinetic `1.27704`.
- Nonzero 2D momentum: exact `0.987279`, DQMC `1.01129`, kinetic `0.986929`.
- The 2x2 transverse response is exactly zero by symmetry; DQMC also returns
  zero. The independently nonzero 2D check ensures that the test does not pass
  by returning zero everywhere.

## Enumeration and convergence

Exhaustive auxiliary-field enumeration gives:

| Slices | Enumerated response | Exact response |
|--:|--:|--:|
| 1 | 0.205574 | 0.197193 |
| 2 | 0.397493 | 0.379462 |
| 3 | 0.566857 | 0.538892 |
| 4 | 0.712462 | 0.674879 |
| 5 | 0.836922 | 0.790325 |

The independent sampling scan at dtau `0.2` gives finite responses through
M=40: M=3 `0.566272`, M=5 `0.843724`, M=10 `1.22185`, M=20 `1.35449`, and
M=40 `1.37841`. At fixed beta=8, reducing dtau gives:

| Slices | dtau | DQMC response | Exact response |
|--:|--:|--:|--:|
| 40 | 0.20 | 1.38021 | 1.27613 |
| 80 | 0.10 | 1.29356 | 1.27613 |
| 160 | 0.05 | 1.28083 | 1.27613 |

These are Trotter-convergence checks, not a production `Tc` result or a claim of
exact agreement at every Trotter step.

## Implementation history and path to `Tc`

1. ~~Add and verify checkpoint/restart equivalence and a production CLI/data
   path.~~ **Done 2026-10-27.** `src/checkpoint.cpp` adds versioned,
   checksummed binary checkpoints (FNV-1a over the payload, atomic
   tmp+rename write). The stored state is parameters, Ising fields, the
   accumulated B matrices, the mt19937_64 stream, and the acceptance
   counters plus a driver sweep tag — the B matrices are stored because
   their incremental column updates accumulate rounding that a rebuild from
   fields would not reproduce, and bitwise continuation is the design
   requirement. `tests/test_checkpoint.cpp` verifies that a split run
   reproduces the uninterrupted observable stream exactly (density, energy,
   double occupancy, pair structure, -<K_x> after every sweep), that
   counters and the sweep tag round-trip, and that a flipped payload byte
   or bad magic is rejected. Checkpoints are valid at sweep boundaries and
   saving requires a boundary Green rebuild so the Green function is a pure
   function of the stored state. The production driver is
   `src/dqmc_run.cpp` (`build/dqmc_run`): lattice/beta-or-T/dtau/U/seed,
   `--mu` or `--density` (bisection calibration, coarse-grained on small
   lattices), warmup/sweeps/measure-every, `--checkpoint`/
   `--checkpoint-every`, `--resume` (sweeps count additionally), and JSONL
   records carrying the helicity-modulus ingredients (density, energy,
   double occupancy, pair structure, -<K_x>, and both connected current
   responses at the smallest nonzero momentum per measurement: the
   transverse Lambda_T at qx=0, qy=1 — the production channel entering
   rho_s = (<-K_x> - Lambda_T)/4 — and the longitudinal Lambda_L at qx=1,
   recorded as the gauge-identity check), closing with a blocking/binning
   summary of the measured series. Full suite: CTest 3/3.
2. ~~Measure performance without changing the validated numerical path.~~
   **Done 2026-10-27 (quiet machine, seconds/sweep, dtau=0.1, T=0.15,
   M=67, warmup excluded):** L=14 (N=196): 15.0; L=16 (N=256): 77.7;
   L=18 (N=324): 137.3. The dominant cost is the per-slice stabilized Green
   rebuild (correctness choice — do not disable without rerunning the
   response suite). L=14→16 is worse than N^3 (5.2x for 1.31x sites); the
   16→18 step is 1.8x — small-sample and thermal noise on a laptop, so treat
   the exponent as unresolved. Production cost at 10k sweeps per (T, seed)
   point: L=14 ~42 h, L=16 ~9 days, L=18 ~16 days CPU time. The temperature
   grid and seeds are independent single-core jobs, so wall time divides by
   core count; even so L=18 is not feasible at these sweep counts without a
   validated recompute-cadence reduction or a smaller grid.
3. **Gated path:** follow [ROADMAP.md](ROADMAP.md), the sole owner of the
   current plan, current position, and next action. A valid remediated shakedown
   and separate owner approval are required before the production grid.

## Build and test

```bash
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=mold
cmake --build build
ctest --test-dir build --output-on-failure
```

The `cli_reproduction` entry runs a fixed `2 x 2`, `beta=2`, `dtau=0.2`,
`U=4`, `mu=0.25` experiment with seed `20261225`. It validates the JSONL
schema, finite observables, and summary statistics; requires two complete runs
to produce identical JSONL and checkpoint bytes; and requires a run resumed
from sweep 10 to reproduce every uninterrupted measurement record through
sweep 24. The final JSONL and checkpoint must match the committed files in
`tests/data/cli_reference/` byte-for-byte. This is a correctness fixture, not a
production statistics run.

GitHub Actions installs CMake, Ninja, Eigen3, and Python 3 on Ubuntu 24.04,
then runs the same complete CTest suite on pushes, pull requests, and manual
dispatch.

The default per-slice recomputation is slower than update-only propagation. Do
not disable it without rerunning the response and convergence tests.
