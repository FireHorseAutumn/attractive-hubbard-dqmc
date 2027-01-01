# GPU replay design, 2027-01-01

## Status

Draft for Ian's joint review. This document defines the implementation and
correctness contract for the bounded GPU replay in `ROADMAP.md`. It does not
activate implementation, Step 4, a performance session, or production.

The design is based on current repository commit
`db92740d11df21ff5f64793169162d53acbecc79`. Its numerical source is unchanged
from frozen Step 3 commit `51657a0fc9c29ffb48b96093a46fa50bc3f2b363`; the
intervening commit changes only project records.

## 1. Objective

Build a single-chain CUDA prototype on the RTX 5060 Laptop GPU that resumes the
preserved segment-one checkpoint and replays exactly 40 additional sweeps,
through sweep 140, with interval-one Green rebuilds.

Use two arithmetic backends through the same solver and linear-algebra paths:

1. FP64 as the control. It should reproduce the preserved FP64 trajectory and
   its first drift exceedance at sweep 140.
2. Double-double arithmetic as the extended-precision candidate. It should
   reproduce the same update trajectory, complete all 40 sweeps, and keep both
   drift metrics finite and no greater than `2e-8`.

The first milestone includes deterministic repetition and checkpoint/restart
equivalence. The complete numerical suite, current-response execution on the
GPU, batched independent chains, Step 4, and production remain subsequent gates.

## 2. Fixed evidence and replay contract

### 2.1 Input and reference artifacts

Input checkpoint:

`data/runs/upgraded_shakedown_20261229/runner/jobs/L14_T0p15_seed20261231/segment_0001/attempt_0001/checkpoint.chk`

SHA-256:

`647c98d677ccd55fef263f411f7164292a52b4d2d2da7c3c91ec7ce2ef755e7e`

FP64 interval-one reference:

- JSONL: `data/runs/green_remediation_20261230/interval1_segment2.jsonl`
- JSONL SHA-256: `00e9feb11f95f9249f6e7f03b00b339ba097cb1b0097809f29f86d1c81fb2c02`
- Outcome: drift exceeded at sweep 140.

Frozen long-double reference:

- JSONL: `data/runs/green_remediation_20261230/wide_to140.jsonl`
- JSONL SHA-256: `69c9d9718eb527c6822147284133288fb0be09771c54e4c19228dd9744dcbc27`
- Outcome: 40 sweeps completed successfully.

Both CPU references finish with the same checkpoint bytes:

- Checkpoint SHA-256: `e5552e7f8bf209a73953dd26f440b2a20ba5ed7136c84423d77f99b1f62692b4`

That shared checkpoint is direct evidence that the two CPU arithmetic paths
made the same update decisions. It gives the GPU prototype an exact trajectory
oracle in addition to the numerical drift gates.

### 2.2 Parameters and expected counters

| Field | Value |
|---|---|
| Lattice | `L=14`, `N=196` |
| Imaginary-time slices | `M=67` |
| `dtau` | `0.1` |
| `U` | `5` |
| `mu` | `-0.692232` |
| Initial checkpoint sweep tag | `100` |
| Additional sweeps | `40` |
| Final sweep tag | `140` |
| Green rebuild interval | `1` |
| Rebuilds per sweep | `67` |
| Total replay rebuilds | `2,680` |
| Final accepted count | `2,388,869` |
| Final attempted count | `4,464,880` |
| Per-site Frobenius drift bound | `2e-8` |
| Diagonal drift bound | `2e-8` |

The input checkpoint records interval two. Both preserved replay JSONL headers
also say interval two because the diagnostic cadence setter ran after the
header was emitted. The 67 rebuilds per sweep are the authoritative evidence
for the actual interval-one execution. The GPU driver must set interval one
before writing its header and must write `green_rebuild_interval:1`.

### 2.3 Reference outcomes

The FP64 control is expected to reproduce:

- every per-sweep accepted and attempted count in `interval1_segment2.jsonl`;
- 2,680 rebuilds;
- the first drift-bound exceedance at sweep 140;
- final per-site Frobenius drift near `1.4042493413364988e-7`;
- final diagonal drift near `1.6870275665326062e-7`;
- exit status `3` after 40 completed sweeps;
- the common final checkpoint hash above.

The double-double candidate is expected to reproduce:

- every per-sweep accepted and attempted count in `wide_to140.jsonl`;
- 2,680 rebuilds;
- finite drift no greater than `2e-8` in every sweep;
- exit status `0` after 40 completed sweeps;
- the common final checkpoint hash above.

The CPU FP64 and long-double drift values are diagnostic references, not
bitwise expected GPU values. Different factorization order, FMA use, and
extended-precision representation can change those values without changing the
update stream. A difference in the first failing sweep, an update decision, or
the final checkpoint requires investigation.

## 3. Correctness semantics

Use three distinct equivalence classes.

### Exact cross-backend requirements

The following must match the preserved CPU references exactly:

- accepted and rejected update decisions;
- accepted and attempted counters after every sweep;
- Ising fields, double-precision B matrices, and host RNG state at checkpoints;
- final version-2 checkpoint bytes and sweep tag;
- rebuild cadence and rebuild count.

A statistically similar Markov chain is not a successful replay of this
checkpoint.

### Deterministic GPU requirements

For the same source, executable, input, device, CUDA libraries, and launch
configuration:

- two uninterrupted double-double runs must produce byte-identical replay
  JSONL and final checkpoints;
- a split 20+20 sweep run must produce the same post-resume update stream and
  final checkpoint as the uninterrupted run;
- no reducer may depend on atomic completion order.

### Precision-dependent numerical requirements

Green matrices, observables, and drift values need deterministic GPU behavior,
but CPU/GPU bitwise equality is not required. They must pass the existing
numerical tests and the unchanged replay drift bound. New low-level test
tolerances must be derived from the operation and conditioning and recorded
before the first full replay. They must not be tuned after inspecting the
replay outcome.

## 4. Architecture

### 4.1 Preserve the host product

Keep `dqmc_core`, `dqmc_run`, and the existing nine host tests as the default
build. Add CUDA through an explicit CMake option such as `DQMC_ENABLE_CUDA`.
The host build must remain valid on machines without a CUDA toolkit.

Proposed new components:

- a device scalar layer for FP64 and double-double;
- deterministic dense matrix and LDR kernels;
- a `GpuSolver` owning one resident chain;
- a `gpu_drift_replay` driver based on `analysis/drift_replay.cpp`;
- focused GPU scalar, linear-algebra, replay, and checkpoint tests;
- an independent replay comparison script using only the Python standard
  library.

The local toolchain probe found CUDA toolkit `13.2.51`; the local GPU probe
reported CUDA UMD `13.5` from the driver. Record the actual compiler, driver,
GPU architecture, and CMake architecture flags in the build manifest.

### 4.2 Share checkpoint I/O without changing its format

Extract the existing version-2 serialization into a shared internal checkpoint
representation used by both `Solver` and `GpuSolver`:

- `Parameters`;
- accepted, attempted, and sweep-tag counters;
- Ising fields;
- double-precision B matrices in Eigen-compatible column-major order;
- host `std::mt19937_64` state.

`Solver::save_checkpoint` and `Solver::load_checkpoint` retain their public
APIs and delegate to the shared implementation. The GPU backend uses the same
reader, writer, magic, version, native-endian layout, and FNV-1a checksum.
Green matrices, LDR factors, and replay diagnostics remain derived state and do
not enter a new checkpoint version.

The existing checkpoint tests must pass before GPU replay code is added to this
refactor.

### 4.3 Keep the host RNG authoritative

Do not reimplement `std::mt19937_64` or
`std::uniform_real_distribution<double>` on the device.

At the start of each sweep, the host generates exactly `N*M` uniforms in the
existing slice-major, site-minor order using the checkpointed RNG and the same
standard-library distribution. One contiguous buffer is copied to the GPU.
For `L=14,M=67`, this is 13,132 doubles, about 103 KiB per sweep.

The device consumes one uniform per attempted flip with the existing rejection
comparison `uniform >= weight_ratio`. The host RNG therefore advances exactly
as in the CPU solver regardless of acceptance. Checkpoint serialization uses
this host RNG state directly.

This design removes per-flip host synchronization while preserving the exact
random stream and existing checkpoint format.

### 4.4 Resident single-chain state

The GPU owns:

- fields as signed 8-bit values;
- all B matrices as FP64 column-major matrices;
- the two exponential-kinetic matrices and three field exponential factors,
  converted from their host FP64 values;
- the current Green matrix in the selected `Real` precision;
- LDR factors and reusable QR, LU, multiplication, propagation, and rank-one
  scratch;
- per-chain accepted, attempted, rebuild, finite-status, and drift state.

The initial checkpoint is uploaded once. Normal execution transfers only the
per-sweep RNG buffer to the device and a small telemetry record back to the
host. Full fields and B matrices return to the host only for checkpoints or
diagnostics. There is no per-site or per-slice Green-matrix transfer.

At interval one, every slice performs:

1. all site updates in their existing order;
2. Green propagation to the next slice;
3. a complete cyclic LDR rebuild at that slice;
4. drift evaluation against the propagated Green matrix;
5. replacement of the propagated matrix by the stabilized matrix.

At a sweep boundary, the stabilized Green matrix is already a pure function of
the stored fields and B matrices. Loading the checkpoint recomputes it through
the same GPU path.

### 4.5 One deterministic stream first

Use one CUDA stream and fixed launch geometry for the prototype. Update order
across slices and sites is serial. Parallelism is inside matrix operations,
where each output element has a fixed reduction order.

Use column-major matrices throughout. Store double-double values as an
aligned two-double `{hi,lo}` representation so matrix accesses remain
coalesced and conversion rules are explicit.

For `L=14`, all B matrices occupy about 19.6 MiB as FP64. One `196 x 196`
double-double matrix occupies about 0.59 MiB. The resident solver and its
scratch therefore require only tens of MiB, leaving substantial headroom on
the 8 GiB GPU. Record actual allocations and high-water marks in the run
manifest.

## 5. Arithmetic design

### 5.1 One algorithm path for FP64 and double-double

Template the solver and dense linear algebra on `Real`. Instantiate `Real` as
FP64 for the control and as `DoubleDouble` for the candidate. Both backends use
the same QR, LU, matrix multiplication, propagation, update, and drift kernels.

Vendor FP64 libraries may provide an additional independent check, but the
primary FP64 control must use the same algorithm path as double-double. This
keeps precision as the intended experimental variable.

The initial implementation favors simple, inspectable kernels and fixed-order
reductions. Kernel fusion, architecture-specific tuning, and batched chains
come after correctness.

### 5.2 Double-double primitives

Implement normalized double-double addition, subtraction, multiplication,
division, square root, absolute value, comparison, finite checks, and FP64
conversion using established error-free transformations:

- `TwoSum` for addition;
- `QuickTwoSum` only where operand ordering is proven;
- `TwoProd` with explicit round-to-nearest FMA;
- normalized division and square-root refinement using those primitives.

Use explicit round-to-nearest CUDA arithmetic intrinsics where contraction or
reassociation could change the algorithm. Do not enable fast-math options.
Record the exact CUDA compilation flags.

The replay needs no device exponential or logarithm. Lambda, the three field
exponential factors, kinetic exponential matrices, and B matrices are computed
by the existing host code as FP64 and converted once. Householder QR does need
scalar square root and division in `Real`.

Unit tests cover exact error-free identities, cancellation, normalization,
zero and signed values, subnormal inputs where supported, overflow and
non-finite propagation, and comparison against host long-double arithmetic.
The tests use existing C++/Eigen facilities rather than adding a new numerical
dependency.

### 5.3 Deterministic LDR operations

Port the operations in `include/dqmc/ldr.hpp` directly:

- `identity_ldr`;
- `prepend_ldr` using Householder QR;
- `pivoted_inverse` using complete-pivot LU and linear solves;
- `inverse_identity_plus` with the existing diagonal scaling;
- `inverse_inverse_plus` for the later current-response gate.

Use deterministic pivot selection with a documented lowest-flat-index tie
break. Detect zero or non-finite pivots and propagate an error instead of
emitting a partially valid matrix. Any rank-threshold behavior must be explicit
and tested against the host cases; no empirical condition cutoff is part of
this design.

Matrix multiplication uses a fixed loop order over the inner dimension.
Frobenius sums use fixed-order or deterministic tree reduction. Maximum
reductions define NaN handling before comparison and never rely on atomic
completion order.

### 5.4 Drift evaluation

At each rebuild, evaluate both propagated and stabilized matrices before the
replacement:

- accumulate the squared Frobenius difference in `Real` using the deterministic
  reducer;
- divide its square root by `N` for the per-site metric;
- compute the maximum absolute diagonal difference in `Real`;
- mark the record non-finite if either matrix or either metric is non-finite;
- update cumulative maxima only after the finite checks.

Convert final metrics to FP64 for JSONL output. These metrics use the selected
GPU precision throughout, so small differences from the CPU diagnostic values
are expected. The acceptance bound remains `2e-8` for both metrics.

## 6. Kernel-to-code map

| Existing CPU operation | GPU prototype operation |
|---|---|
| `Solver::attempt_flip` in `src/dqmc.cpp` | Sequential per-site launch consuming one pre-generated uniform; conditional rank-one update and FP64 B-column scaling |
| `Solver::propagate_to_next_slice` | Field-factor rescaling followed by deterministic `exp(-K) * G * exp(K)` multiplication |
| `detail::prepend_ldr` in `include/dqmc/ldr.hpp` | `B * L * diag(D)`, Householder QR, diagonal extraction, and scaled `R * previous.right` |
| `detail::inverse_identity_plus` | Deterministic scaled complete-pivot inverses and matrix multiplication |
| `Solver::rebuild_green` | Full cyclic LDR product, stabilized Green, drift record, then replacement |
| `Solver::save_checkpoint` / `load_checkpoint` | Shared host version-2 codec plus state upload/download |
| `analysis/drift_replay.cpp` | New GPU driver with explicit precision selection and interval-one setup |
| `Solver::current_response` | Later gate using GPU `inverse_inverse_plus` and complex-valued contraction |

The later current-response implementation reuses the same LDR primitives for
`P_l` and `Q_l`. Its complex contraction and exact-reference tests belong to
the complete numerical-suite milestone, after the bounded replay verdict.

## 7. Validation ladder

Every stage writes its own immutable artifacts. A failed stage stops the
ladder and returns the finding to the joint session.

### G0. Host preservation

After the checkpoint-codec extraction, run the default host Release build and
all nine existing tests under the 20 GiB scope. Confirm that no CUDA option is
needed and no host fixture changes.

### G1. Scalar conformance

Run host and device tests for every double-double primitive, including special
values and non-finite handling. Repeat device tests and require byte-identical
outputs.

### G2. Dense linear algebra and LDR conformance

Reproduce the existing inverse and LDR cases on the GPU:

- identity, diagonal, permutation, and well-conditioned matrices;
- the ill-conditioned nonsingular regression;
- the 40-factor reconstruction;
- `(I+A)^-1` and `(U^-1+V)^-1` identities;
- deterministic pivot ties and rejected zero/non-finite pivots.

Use the existing acceptance tests where they apply. Add residual and
finite-value checks for ill-conditioned cases rather than absolute elementwise
comparisons against an unstable inverse.

### G3. One-sweep replay smoke test

Resume the fixed checkpoint for one sweep with each backend.

Both backends must record:

- final sweep `101`;
- accepted `2,115,385`;
- attempted `3,952,732`;
- 67 rebuilds;
- finite drift below `2e-8`.

The FP64 and double-double drift values are compared diagnostically with the
first records in their respective CPU reference files. The final checkpoint
and update counters are exact gates.

### G4. Full FP64 control replay

Run at most 40 sweeps. The control must stop at sweep 140 with exit status `3`,
not earlier, and match every per-sweep update counter and the common final
checkpoint hash. An unexpected pass, an earlier crossing, or a trajectory
mismatch is a port finding that stops the experiment.

### G5. Full double-double replay

Run the same 40 sweeps. Require exit status `0`, final sweep 140, 2,680
rebuilds, finite per-site and diagonal drift no greater than `2e-8` at every
sweep, exact per-sweep update counters, and the common final checkpoint hash.

### G6. Determinism and restart

Run double-double twice from the original input into independent output paths.
Require byte-identical JSONL and final checkpoints.

Then perform a 20+20 split:

1. Run sweeps 101 through 120 and save a checkpoint.
2. Resume into new output paths through sweep 140.
3. Require the same post-resume accepted/attempted stream, raw per-sweep drift
   values, and final checkpoint bytes as the uninterrupted run.
4. Reconstruct total rebuilds and cumulative maxima from the two segments.

The GPU replay JSONL is an additive extension of the existing schema. Include
raw per-sweep maxima alongside cumulative maxima so restart comparison does not
require a checkpoint-format change or hidden diagnostic state.

### G7. Complete numerical suite after the replay verdict

If Ian accepts the bounded replay prototype, extend the backend to the complete
numerical suite:

- core and exact small-system references;
- current response, nonzero momentum, gauge, and Trotter convergence;
- checkpoint and deterministic CLI reproduction;
- the complete cadence-drift scan;
- analysis, fake-runner parallel, and real parallel gates.

All existing acceptance bounds remain unchanged. This suite and Ian's source
freeze are required before Step 4 can use the GPU candidate.

Batched independent chains are a separate follow-on. Give each chain
independent resident state and an independent host RNG stream, and retain the
bounded coordinator's immutable-attempt rules.

## 8. Driver and evidence layout

Predeclare a fresh run directory at launch, for example:

`data/runs/gpu_replay_20270101/`

Suggested layout:

```text
plan.json
input.sha256
build.json
fp64/attempt_0001/{replay.jsonl,replay.chk,driver.log,driver.exit}
dd/attempt_0001/{replay.jsonl,replay.chk,driver.log,driver.exit}
dd/repeat_0001/{replay.jsonl,replay.chk,driver.log,driver.exit}
dd/restart_0001/{first.*,resumed.*,comparison.json}
comparison.json
SHA256SUMS
```

`build.json` records:

- Git HEAD and the complete source diff hash;
- host compiler, `nvcc`, CUDA runtime, and relevant library versions;
- GPU name and compute architecture;
- build type, CUDA architectures, and all arithmetic-related compiler flags;
- executable hashes and device allocation sizes.

`plan.json` records the input and reference hashes, all replay parameters,
launch geometry, output paths, gates, and stop rules before execution.

The replay JSONL retains the existing accepted, attempted, rebuild, cumulative
drift, finite-status, and outcome fields. Add backend, precision, actual
cadence, and raw per-sweep drift fields. Keep timestamps and other run-specific
metadata in `build.json` or the driver log so repeated replay JSONL can be
compared byte-for-byte.

Driver exit codes remain:

- `0`: requested sweeps completed within the drift bound;
- `3`: drift exceeded or became non-finite;
- `1`: input, build, execution, comparison, or output error.

The independent comparison script checks the per-sweep counters, expected
crossing or completion, checkpoint hashes, repeated-run equality, and restart
equivalence. It writes `comparison.json`; a human-readable console summary is
not the sole verdict.

All driver timings are correctness-run provenance. A separate admitted
measurement session is required for throughput or CPU/GPU performance claims.

## 9. Diagnostics and stop rules

On the first update-stream mismatch, preserve the input and partial outputs and
record:

- sweep, slice, and site;
- attempted and accepted counts;
- the uniform and old field value;
- host and device determinant ratio and weight ratio where available;
- the first differing B-matrix element and field index;
- checkpoint hashes from both trajectories.

On a drift discrepancy, additionally preserve the propagated and stabilized
Green matrices at the first differing rebuild, the LDR diagonal range, pivot
indices, and finite-status flags. Add focused traces only through separately
named diagnostic outputs.

Stop on:

- input or reference hash mismatch;
- a failed preceding validation gate;
- non-finite scalar, matrix, pivot, or drift state;
- unexpected FP64 crossing behavior;
- any update-stream or final-checkpoint mismatch;
- output-path collision;
- a memory-cap kill or CUDA execution error.

Do not relax a tolerance, change a seed, increase the memory cap, overwrite an
attempt, or continue to Step 4 after a failed gate. Preserve negative results
with the same source and executable identity as successful results.

Run heavy build, test, and replay commands one at a time under
`systemd-run --user --scope -p MemoryMax=20G`. Do not change power, clock,
driver, profile, or other hardware state.

## 10. Joint implementation order

1. Review this contract, especially exact trajectory comparison, host RNG
   batching, resident state, and the FP64 failure oracle.
2. Extract and test the shared version-2 checkpoint codec.
3. Implement and test FP64 and double-double scalar primitives.
4. Implement deterministic matrix, QR, LU, and LDR tests.
5. Build the resident `GpuSolver` and pass the one-sweep smoke tests.
6. Run the full FP64 control, then the double-double candidate.
7. Run repeat and restart gates and independently compare all artifacts.
8. Review the prototype verdict with Ian before expanding to the complete
   numerical suite or Step 4.

Each stage ends with a source identity, test verdict, and preserved artifacts.
The joint session can stop at any failed gate without weakening the replay
contract.

## 11. Definition of done for the bounded replay

The bounded replay is successful when:

- the FP64 control reproduces the preserved sweep-140 failure and exact update
  trajectory;
- double-double completes all 40 sweeps within both unchanged drift bounds;
- both backends match the exact per-sweep update counters and common final
  checkpoint;
- repeated double-double runs are byte-identical;
- split/resume preserves the update trajectory and final checkpoint;
- the independent comparator accepts all evidence;
- source, executable, device, build, input, and artifact identities are
  preserved;
- Ian reviews the result and approves the next gate.

The deliverable at that point is a validated single-chain replay prototype.
Complete numerical validation, Step 4, batched execution, performance work, and
production retain their separate approvals.
