# attractive-hubbard-dqmc

The attractive Hubbard model describes electrons on a lattice that lower their energy by pairing on the same site. It is a controlled setting for studying superconductivity without assuming a pairing field in advance.

This serial C++20 repository implements determinant quantum Monte Carlo, or DQMC, for the two-dimensional model. DQMC samples auxiliary fields stochastically and uses matrix determinants to account for fermions. The code computes densities, pairing correlations, current response, and the ingredients needed to estimate superfluid stiffness.

The reproduction target is Fontenele et al., Phys. Rev. B 105, 184502 (2022), at density `<n>=0.5` and `U/t=-5`. That paper reports `Tc/t=0.150±0.003` in Fig. 3 and `Tc/t=0.152±0.002` in Table 1.

**The current code does not yet produce a production critical-temperature estimate.** It provides the validated numerical engine and response calculations needed for that measurement. GPU and RDMA acceleration are not implemented.

## What has been checked

The determinant updates, exact small-system references, pairing observables, chemical-potential calibration, and current response pass CTest 3/3. Versioned, checksummed checkpoints reproduce an uninterrupted trajectory bitwise after resume.

One useful convergence check is the current response at `beta=8`. Reducing the imaginary-time step moves the result toward the exact value:

| Time step `dtau` | DQMC response | Exact response |
|--:|--:|--:|
| 0.20 | 1.38021 | 1.27613 |
| 0.10 | 1.29356 | 1.27613 |
| 0.05 | 1.28083 | 1.27613 |

This is a discretization-convergence check, not a `Tc` result. Exhaustive-field response tests through five time slices, nonzero-momentum checks, NaN/Inf rejection, and long-slice scans are also included.

[HANDOFF.md](HANDOFF.md) contains the complete validation record and reproduction details. [docs/MODEL.md](docs/MODEL.md) gives the Hamiltonian, determinant update, response formulas, and sign conventions.

## Build and test

Requires CMake, a C++20 compiler, Ninja, and Eigen3. Analysis scripts use only the Python standard library.

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Green-function recomputation after every time slice is enabled by default. It prevents update drift in long runs. Disabling it requires rerunning the response and convergence tests.
