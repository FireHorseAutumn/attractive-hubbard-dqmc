# attractive-hubbard-dqmc

The attractive Hubbard model describes electrons on a lattice that lower their energy by pairing on the same site. It is a controlled setting for studying superconductivity without assuming a pairing field in advance.

This serial C++20 repository implements determinant quantum Monte Carlo, or DQMC, for the two-dimensional model. DQMC samples auxiliary fields stochastically and uses matrix determinants to account for fermions. The code computes densities, pairing correlations, current response, and the ingredients needed to estimate superfluid stiffness.

The reproduction target is Fontenele et al., Phys. Rev. B 105, 184502 (2022), at density `<n>=0.5` and `U/t=-5`. That paper reports `Tc/t=0.150±0.003` in Fig. 3 and `Tc/t=0.152±0.002` in Table 1.

**The current code does not yet produce a production critical-temperature estimate.** It provides the validated numerical engine and response calculations needed for that measurement. GPU and RDMA acceleration are not implemented.

## What has been checked

The determinant updates, exact small-system references, pairing observables, chemical-potential calibration, current response, Green rebuild-cadence validation, bounded independent-run execution, and deterministic CLI reproduction pass CTest 9/9. Versioned, checksummed checkpoints reproduce an uninterrupted trajectory bitwise after resume. The long-double Green remediation is validated and frozen with interval-one rebuilds; all nine required checks pass across the full Release attempt and the explained CLI fixture rerun. See [the Step 3 outcome](docs/STEP3_VALIDATION_OUTCOME_20261231.md).

The subsequent 1,000-sweep L=14 shakedown passed all six original completeness and statistical gates, but interval-two Green propagation failed the long-run drift gate. It is invalid for production sizing. [The outcome record](docs/UPGRADED_SHAKEDOWN_OUTCOME_20261229.md) preserves every gate and the complete drift evidence. No production grid has been launched.

The CLI reproduction gate runs a fixed `2 x 2` experiment twice and compares its JSONL and final checkpoint byte-for-byte. It also checks a split/checkpoint-resumed run against the uninterrupted measurement records, validates the JSONL schema and summaries, and compares both artifacts with `tests/data/cli_reference/`.

One useful convergence check is the current response at `beta=8`. Reducing the imaginary-time step moves the result toward the exact value:

| Time step `dtau` | DQMC response | Exact response |
|--:|--:|--:|
| 0.20 | 1.38021 | 1.27613 |
| 0.10 | 1.29356 | 1.27613 |
| 0.05 | 1.28083 | 1.27613 |

This is a discretization-convergence check, not a `Tc` result. Exhaustive-field response tests through five time slices, nonzero-momentum checks, NaN/Inf rejection, and long-slice scans are also included.

[ROADMAP.md](ROADMAP.md) owns the gated sequence from Green remediation through a reproducible `Tc` estimate. It also owns the approved precision-aware GPU replay experiment, which is deferred until a later joint session with Ian and uses the preserved sweep-140 replay as its first correctness gate. [HANDOFF.md](HANDOFF.md) contains the complete validation record and reproduction details. [docs/MODEL.md](docs/MODEL.md) gives the Hamiltonian, determinant update, response formulas, and sign conventions.

## Build and test

Requires CMake, a C++20 compiler, Ninja, Eigen3, and Python 3. Python scripts use only the standard library.

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

GitHub Actions runs the same Release build and complete CTest suite on pushes, pull requests, and manual dispatch.

Green-function recomputation after every time slice is enabled by default. It prevents update drift in long runs. Disabling it requires rerunning the response and convergence tests.
