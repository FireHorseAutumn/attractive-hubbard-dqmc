# Roadmap to a reproducible critical temperature

Updated 2027-01-02.

## Target and current position

The target is one reproducible `Tc/t` estimate for the two-dimensional attractive Hubbard model at `<n>=0.5` and `U/t=-5`, with statistical, finite-size, and Trotter sensitivity reported separately. The comparison values from Fontenele et al. are `0.150 +/- 0.003` and `0.152 +/- 0.002`.

**Current position: step 3, replay G0-G4 complete; G5 halted by Ian after nine valid sweeps.** Steps 1 through 3 are complete. The long-double candidate is frozen with interval-one Green rebuilds. All nine required checks pass across the full-suite attempt and the explained CLI fixture rerun. Frozen commit `51657a0fc9c29ffb48b96093a46fa50bc3f2b363`. The frozen identity is in `step3_final_identity.txt`, and the outcome is in `docs/STEP3_VALIDATION_OUTCOME_20261231.md`.

The shared checkpoint codec is published at `2ebfe220ecd374cabdd524909f42fea0eab2065a`. Its complete Release gate passed 9/9 in 9,050.53 seconds, including version-1 readability and byte-identical version-2 re-save coverage. The default host numerical path is unchanged.

The LU replay completed all 40 sweeps with exact trajectory and checkpoint equality. All 5,362 solves were finite and full rank with exactly nonzero pivots. The simplified full-rank GPU LU contract is admitted for this host long-double trace only. The characterization tools are published at `b4d88967e301cd5c3248d64ed206823d20c22fac`.

The initial GPU replay candidate was published at `0316f2b9d616f7b048405432893fb1002bf4a49b`. CUDA 13.2.51, architecture 120, and the supported GCC 15 host compiler built `gpu_real`, `gpu_matrix`, `gpu_ldr`, and `gpu_drift_replay`. Tight DD reconstruction checks use independent 113-bit oracles without widened tolerances. FP64 G3 passed every hard gate. Profiling then showed that single-thread QR and LU dominated DD execution. Published implementation increments through `cf579a2b09bb02a204eec3709c658c45a8092709` parallelize QR, LU, pivot searches, Householder division, and reflector stages while preserving ordered arithmetic and serial failure oracles. Focused GPU tests and racecheck pass. DD G3 passed with exact counters, finite drift, and the pinned checkpoint. Full trajectory and backend selection remain pending.

**Next action:** no further GPU replay or Step 4 execution without fresh owner activation. Ian halted G5 after nine valid sweeps through sweep 109. The last boundary checkpoint and all artifacts are preserved. G6, G7, Step 4, production sizing, and the production grid are unlaunched. G4 passed in `fp64/complete_0001` with all 40 sweeps, exact counters, 2,680 rebuilds, the sweep-140 drift crossing, and the common checkpoint.

Ian activated the GPU replay and Step 4 after publication of the seven-PR x86 migration, then halted the DD replay after the remaining runtime proved unjustified. G0-G4 passed; G5 stopped after nine valid sweeps. G6, G7, and Step 4 are unlaunched. The frozen host long-double solver at `51657a0` remains the correctness baseline and fallback. Steps 5 through 8 remain gated. Production requires a valid remediated shakedown and a separate owner-approved grid plan. No production `Tc` launch or admitted performance session has occurred.

This file is the sole owner of the current plan, current position, and next action, including the order of work and its gates. `STATE.md` owns dated evidence and publication state. `HANDOFF.md` owns implementation and reproduction details.

## Completed foundation

- The determinant engine, connected current response, checkpoint/restart path, Green rebuild cadence option, bounded independent-run coordinator, and deterministic CLI passed CTest 9/9 at source `5f993cd`.
- The bounded calibration at fixed `mu=-0.692232` passed the density gate with candidate seed `20261229` and independent validation seed `20261230`.
- The first upgraded shakedown completed 1,000 finite measurements and passed all six original completeness and statistical gates. Its Green drift gate failed, so its production-sizing arithmetic is invalid.
- The original interval-two failure was reproduced exactly at sweep 182, slice 44. Interval one also failed at sweep 140, slice 45, site 38. The failing stabilized inverse had `middle_rcond=6.77905e-12`.

## 1. Localize the Green failure

**Status: complete.**

Reproduce the preserved shakedown trajectory from its segment-one checkpoint. Identify the first failing sweep, slice, and diagonal entry. Compare interval one and interval two under identical initial conditions. Measure the conditioning of the stabilized inverse.

**Gate:** the original interval-two diagonal maximum is reproduced exactly, and the interval-one failure has a specific numerical mechanism to test.

**Evidence:** `docs/GREEN_REMEDIATION_OUTCOME_20261230.md` and `data/runs/green_remediation_20261230/`.

## 2. Survive the known failure point

**Status: complete.**

Replay the long-double candidate from the same checkpoint for exactly 40 additional sweeps through sweep 140 with interval one. Keep the drift bound at `2e-8` and preserve every output. The candidate uses long double for the LDR product, Green updates, and propagation. Checkpoints retain the double-precision B-matrix format.

**Gate:** complete sweep 140 with finite drift, both cumulative drift maxima no greater than `2e-8`, and positive rebuild counts. A drift exceedance returns the work to numerical diagnosis.

**Result:** exit status zero, 40 of 40 sweeps completed, final sweep 140, and a checkpoint written. The cumulative maxima were `1.8589452914661636e-11` per site and `2.216840990290625e-11` diagonal. The run recorded 2,680 rebuilds over 40 sweeps, directly confirming 67 rebuilds per sweep at `L=14,M=67`.

**Artifacts:** `wide_to140.jsonl`, `wide_to140.log`, `wide_to140.chk`, and `wide_to140.exit` under `data/runs/green_remediation_20261230/`. The `wide_condition.*` files preserve the preliminary three-sweep run that was stopped to replace its 100-sweep bound with this exact 40-sweep bound.

**Exit:** a source and executable identity record, the replay verdict, preserved output, and a checkpoint at sweep 140 or the earlier crossing.

## 3. Validate and freeze the numerical candidate

**Status: complete.**

The fresh Release configuration and build completed. The full-suite attempt passed `core`, `current`, `current_cadence`, `checkpoint`, `cadence_drift`, `analysis`, `parallel`, and `parallel_real`. `cadence_drift` passed in 7,099.97 seconds.

The CLI failure was confined to expected changes in the final Green-drift diagnostics. Every measurement, summary value, and checkpoint byte matched the committed fixture. The fixture was deliberately updated, and the CLI rerun passed with exit status zero. All nine required checks therefore pass on the frozen candidate.

The frozen numerical source uses long double for the LDR product, Green updates, and propagation with interval-one rebuilds and double-precision B-matrix checkpoints. The source, patch, executable, fixture, and artifact hashes are recorded in `step3_final_identity.txt`, `step3_final_source.sha256`, and `step3_final_artifacts.sha256`.

**Gate met:** every required check passes with no unexplained baseline change.

**Exit:** one frozen numerical source identity and interval one as the documented cadence. Full evidence is in `docs/STEP3_VALIDATION_OUTCOME_20261231.md`.

## GPU upgrade track: bounded replay prototype



**Status: G0-G4 complete; G5 halted by Ian; GPU replay and later execution held.**

The [2027-01-01 GPU replay design](docs/GPU_REPLAY_DESIGN_20270101.md) fixes the bounded replay evidence, exact-trajectory requirements, arithmetic and residency contracts, validation ladder, and stop rules. Its input and reference hashes were rechecked against the preserved artifacts. Ian settled the LU, FP64-crossing, diagnostics, and mid-sweep-failure decisions before activation.

Ian approved this experiment on 2026-12-31. The GPU upgrade is an independent systems result, with the attractive-Hubbard `Tc` as its scientific workload. The initial platform is the RTX 5060 Laptop GPU. The scalar, matrix, QR, LU, and LDR gates are validated. Solver trajectory and checkpoint equivalence remain under test.

The original DD smoke was stopped incomplete after 3h11m with no sweep or gate verdict. Nsight Systems attributed 99.8 percent of initial kernel time to single-thread QR factorization and Q formation. Nsight Compute later confirmed one active block on 26 SMs, dominant barrier and short-scoreboard stalls, and negligible memory-bandwidth utilization. The corrective implementation at `cf579a2` uses deterministic parallel pivot searches, multi-block factorization, independent reflector terms, ordered dot sums, and parallel updates. Serial kernels remain failure-path oracles. A row-major experiment was preserved and rejected as slower. Profiling artifacts and per-attempt identities are under `data/runs/gpu_replay_20270101/profiling/`. Timing is diagnostic provenance, not an admitted backend comparison.

The first milestone reproduces the preserved 40-sweep replay through sweep 140. Use FP64 as a control and double-double arithmetic as the initial extended-precision candidate. CUDA device `long double` is only FP64, so it cannot represent the host candidate's extended precision.

The experiment asks three questions:

1. Can the GPU candidate satisfy the same finite per-site and diagonal drift bounds of `2e-8`?
2. Does keeping DQMC state resident on the GPU avoid prohibitive host-transfer costs?
3. Does batching independent chains improve throughput over the bounded multicore CPU path?

Start with the bounded replay. A correct prototype may then proceed to the complete numerical suite, resident-state execution, and batched independent chains. Preserve deterministic trajectories, checkpoint/restart equivalence, and all response, gauge, CLI, and drift gates. Performance comparisons require a separately admitted measurement session.

**Gate:** complete the replay and required numerical checks without weakening any acceptance bound. A candidate that cannot satisfy them is preserved as a failed GPU experiment and is not used for scientific measurements.

**Exit:** either a validated GPU prototype approved for resident and batched execution, or a specific failed gate that ends the GPU branch and returns execution to the CPU path. Neither outcome launches production automatically.

## 4. Revalidate density and run the remediated shakedown

**Status: held by Ian's halt order. No Step 4 launch is authorized without fresh owner activation.**

Reconfirm the fixed-mu density under the selected remediated source with the declared independent-validation procedure. If the mean falls outside `[0.48, 0.52]`, stop and use the bounded calibration protocol. Do not carry the old calibration forward silently.

Predeclare the shakedown seed, cadence, warmup, segment count, measured sweeps, checkpoints, and output directory before launch. Preserve the original six completeness and statistical gates plus the additional Green drift gate:

1. complete finite segmented measurements;
2. density mean in `[0.48, 0.52]`;
3. gauge three-standard-error interval contains zero;
4. every bounded Sokal autocorrelation window converges;
5. density and `rho_s` each have at least 30 effective samples;
6. density and `rho_s` split halves agree within three combined standard errors;
7. Green per-site Frobenius and diagonal drift are finite and no greater than `2e-8` in every segment, with positive rebuild counts.

**Gate:** independent density validation passes, then every statistical and numerical shakedown gate passes on the same frozen source.

**Exit:** a valid autocorrelation record and production-sizing arithmetic, or a preserved failed shakedown that blocks production.

## 5. Size and authorize the production grid

**Status: blocked by step 4.**

For each channel, calculate `N_i=ceil(2*tau_int_i*200)` from the valid shakedown. Use the maximum `N_i`, rounded upward to the next 100 measured sweeps per independent seed, unless a new owner-approved protocol says otherwise.

Predeclare:

- lattices `L=14,16,18`;
- density `<n>=0.5` and `U/t=-5`;
- `dtau=0.1` and a documented `dtau=0.05` subset;
- the temperature grid and independent seeds;
- the frozen source, cadence, warmup, measured sweeps, and recovery rules;
- isolated output paths, bounded concurrency, and the 100 W power limit;
- the finite-size and crossing analyses before inspecting the results.

**Gate:** a valid sizing calculation and explicit owner approval of the complete grid plan. Timing from correctness runs remains provenance unless a separate measurement session is admitted.

## 6. Execute the finite-size and Trotter grids

**Status: blocked by step 5.**

Run each lattice, temperature, `dtau`, and seed as an isolated checkpointed job. Preserve every attempt. Require complete finite records, density and gauge checks, converged statistical windows, split-half agreement, and Green drift within bounds for every accepted job. Recover failures under the coordinator's immutable-attempt rules rather than discarding inconvenient streams.

**Gate:** every planned cell is complete and accepted, or its failure is recorded as a coverage limit that prevents the affected claim.

## 7. Extract `rho_s(T)` and the KT crossing

**Status: blocked by step 6.**

For each accepted measurement, use

```text
rho_s = (minus_kinetic_x - lambda_T_qy1) / 4
```

Estimate `rho_s(T)` with autocorrelation-aware uncertainties. Combine independent seeds without hiding between-seed variation. Find the intersection with `2T/pi` using the predeclared crossing procedure.

Report statistical uncertainty, finite-size sensitivity across `L=14,16,18`, and Trotter sensitivity between `dtau=0.1` and the `dtau=0.05` subset separately. Use pair-structure estimates as secondary evidence where their uncertainties make them usable.

**Gate:** a resolved crossing with propagated uncertainties and declared finite-size sensitivity. An unresolved crossing remains unresolved.

## 8. Reproduce and report the result

**Status: blocked by step 7.**

Recompute the final tables and crossing from the raw JSONL with an independent analysis invocation. Verify source, executable, checkpoint, measurement-stream, and report hashes. Compare the result with both published values without changing temperatures, seeds, tolerances, or the analysis toward agreement.

**Definition of done:** one reproducible `Tc/t` estimate with its statistical, finite-size, and Trotter sensitivity, or a specific unresolved result with the failed gate and coverage limit preserved. The target is a defensible measurement, not a predetermined number.
