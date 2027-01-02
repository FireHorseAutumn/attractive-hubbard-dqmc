#!/usr/bin/env python3

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import compare_gpu_replay
import compare_lu_replay
import merge_gpu_replay
import dqmc_stats
import run_calibration
import run_shakedown
import shakedown_report


class StatisticsTests(unittest.TestCase):
    def test_sample_statistics(self):
        mean, sample_sd, stderr = dqmc_stats.sample_statistics([1.0, 2.0, 3.0])
        self.assertAlmostEqual(mean, 2.0)
        self.assertAlmostEqual(sample_sd, 1.0)
        self.assertAlmostEqual(stderr, 1.0 / math.sqrt(3.0))

    def test_constant_series(self):
        result = dqmc_stats.summarize([2.0] * 32)
        self.assertEqual(result["mean"], 2.0)
        self.assertEqual(result["sample_sd"], 0.0)
        self.assertEqual(result["tau_int"], 0.5)
        self.assertEqual(result["effective_samples"], 32.0)
        self.assertEqual(result["stderr_reported"], 0.0)

    def test_short_series_has_no_sokal_estimate(self):
        result = dqmc_stats.summarize([0.0, 1.0] * 4)
        self.assertIsNone(result["tau_int"])
        self.assertIsNone(result["effective_samples"])
        self.assertEqual(result["bin_size"], 1)

    def test_correlated_series_reduces_effective_samples(self):
        generator = random.Random(917)
        values = []
        value = 0.0
        for _ in range(128):
            value = 0.9 * value + generator.gauss(0.0, 1.0)
            values.append(value)
        result = dqmc_stats.summarize(values)
        self.assertGreater(result["tau_int"], 0.5)
        self.assertLess(result["effective_samples"], len(values))
        self.assertTrue(result["window_converged"])
        self.assertEqual(
            [level["bin_size"] for level in result["blocking"]],
            [2, 4, 8, 16],
        )
        self.assertEqual(result["blocking"][-1]["bins"], 8)

    def test_periodic_correlation_has_bounded_window_search(self):
        values = [float((index // 4) % 3) for index in range(128)]
        result = dqmc_stats.summarize(values)
        self.assertLessEqual(result["window"], 126)
        self.assertGreaterEqual(result["tau_int"], 0.5)

    def test_jsonl_analysis_includes_derived_channels(self):
        rows = []
        for sweep in range(1, 17):
            rows.append({
                "sweep": sweep,
                "density": 0.5,
                "energy": -10.0,
                "double_occupancy": 0.2,
                "pair_structure": 2.0,
                "minus_kinetic_x": 0.8,
                "lambda_T_qy1": 0.4,
                "lambda_L_qx1": 0.82,
            })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                stream.write('{"header":{"seed":7}}\n')
                for row in rows:
                    stream.write(json.dumps(row) + "\n")
                stream.write('{"summary":{"measurements":16}}\n')
            result = dqmc_stats.analyze_run(path)
        self.assertAlmostEqual(result["channels"]["rho_s"]["mean"], 0.1)
        self.assertAlmostEqual(result["channels"]["gauge_residual"]["mean"], 0.02)
        self.assertEqual(result["channels"]["density"]["measurements"], 16)

    def test_nonfinite_measurement_is_rejected(self):
        row = {field: 1.0 for field in dqmc_stats.MEASUREMENT_FIELDS}
        row["sweep"] = 1
        row["density"] = float("inf")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                dqmc_stats.read_run(path)

    def test_nonfinite_numerics_is_rejected(self):
        row = {field: 1.0 for field in dqmc_stats.MEASUREMENT_FIELDS}
        row["sweep"] = 1
        numerics = {
            "green_rebuilds": 1,
            "green_drift_finite": 0,
            "max_green_frobenius_drift": None,
            "max_green_frobenius_drift_per_site": None,
            "max_green_diagonal_drift": None,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad_numerics.jsonl"
            path.write_text(
                json.dumps(row) + "\n" + json.dumps({"numerics": numerics}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "nonfinite Green drift"):
                dqmc_stats.read_run(path)


class CalibrationTests(unittest.TestCase):
    def test_tolerance_is_fixed(self):
        self.assertTrue(run_calibration.within_tolerance(0.48))
        self.assertTrue(run_calibration.within_tolerance(0.52))
        self.assertFalse(run_calibration.within_tolerance(0.479999))
        self.assertFalse(run_calibration.within_tolerance(0.520001))

    def test_independent_predeclared_seeds(self):
        self.assertEqual(len({
            run_calibration.GENERATION_SEED,
            run_calibration.VALIDATION_SEED,
            run_calibration.SHAKEDOWN_SEED,
        }), 3)

    def test_initial_candidate_uses_declared_bracket(self):
        self.assertEqual(run_calibration.initial_candidate(), -0.692232)

    def test_upgraded_shakedown_uses_interval_two(self):
        job = run_shakedown.shakedown_job("build/dqmc_run")
        self.assertEqual(job["green_rebuild_interval"], 2)
        self.assertEqual(job["segments"], 10)
        self.assertEqual(job["sweeps_per_segment"], 100)
        self.assertEqual(job["warmup"], 200)
        self.assertEqual(job["seed"], 20261231)
        self.assertEqual(job["mu"], -0.692232)

    def test_secant_is_clamped_inside_bracket(self):
        candidate = run_calibration.select_candidate(
            {"mu": -1.0, "mean_density": 0.49},
            {"mu": 0.0, "mean_density": 0.9},
        )
        self.assertEqual(candidate, -0.9)

    def test_bracket_update_preserves_straddling_points(self):
        low = dict(run_calibration.PRIOR_LOW)
        high = dict(run_calibration.PRIOR_HIGH)
        new_low, new_high = run_calibration.update_bracket(
            low, high, {"mu": -0.7, "mean_density": 0.49}
        )
        self.assertEqual(new_low["mu"], -0.7)
        self.assertEqual(new_high["mu"], -0.67)
        new_low, new_high = run_calibration.update_bracket(
            new_low, new_high, {"mu": -0.69, "mean_density": 0.51}
        )
        self.assertEqual(new_low["mu"], -0.7)
        self.assertEqual(new_high["mu"], -0.69)


class ShakedownReportTests(unittest.TestCase):
    def write_segments(
        self,
        directory,
        density=0.5,
        gauge_offset=0.0,
        seed=20261231,
        green_interval=None,
        green_drift=0.0,
    ):
        paths = []
        for segment in range(2):
            path = Path(directory) / f"segment_{segment}.jsonl"
            header = {
                "lx": 14,
                "ly": 14,
                "slices": 67,
                "dtau": 0.1,
                "beta": 6.7,
                "U": 5,
                "mu": -0.692232,
                "seed": seed,
                "warmup": 200,
                "start_sweep": segment * 16,
            }
            if green_interval is not None:
                header["green_rebuild_interval"] = green_interval
                header["recompute_after_sweep"] = 1
            with path.open("w", encoding="utf-8") as stream:
                stream.write(json.dumps({"header": header}) + "\n")
                for local_sweep in range(16):
                    row = {
                        "sweep": segment * 16 + local_sweep + 1,
                        "density": density,
                        "energy": -10.0,
                        "double_occupancy": 0.2,
                        "pair_structure": 2.0,
                        "minus_kinetic_x": 0.8,
                        "lambda_T_qy1": 0.4,
                        "lambda_L_qx1": 0.8 + gauge_offset,
                    }
                    stream.write(json.dumps(row) + "\n")
                stream.write('{"summary":{"measurements":16}}\n')
                if green_interval is not None:
                    numerics = {
                        "green_rebuilds": 16,
                        "green_drift_finite": 1,
                        "max_green_frobenius_drift": green_drift * 196,
                        "max_green_frobenius_drift_per_site": green_drift,
                        "max_green_diagonal_drift": green_drift,
                    }
                    stream.write(json.dumps({"numerics": numerics}) + "\n")
            paths.append(path)
        return paths

    def report(self, paths, green_interval=None):
        return shakedown_report.build_report(
            paths,
            expected_segments=2,
            sweeps_per_segment=16,
            minimum_primary_ess=30.0,
            green_rebuild_interval=green_interval,
        )

    def test_valid_segmented_shakedown(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.report(self.write_segments(directory))
        self.assertTrue(report["valid"], report["gates"])
        self.assertTrue(report["production_sizing_authorized"])
        self.assertEqual(report["measurements"], 32)
        self.assertEqual(report["sizing"]["rho_s"]["measured_sweeps_for_target_ess"], 200)

    def test_density_gate_cannot_be_relaxed(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.report(self.write_segments(directory, density=0.53))
        self.assertFalse(report["gates"]["density_within_0p02"])
        self.assertFalse(report["valid"])

    def test_gauge_gate_requires_zero_interval(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.report(self.write_segments(directory, gauge_offset=1.0))
        self.assertFalse(report["gates"]["gauge_three_stderr_contains_zero"])
        self.assertFalse(report["valid"])

    def test_seed_is_checked_on_every_segment(self):
        with tempfile.TemporaryDirectory() as directory:
            report = self.report(self.write_segments(directory, seed=9))
        self.assertFalse(report["gates"]["complete_finite_segmented_run"])
        self.assertFalse(report["valid"])

    def test_upgraded_numerics_and_drift_gate_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_segments(directory, green_interval=2, green_drift=1e-9)
            report = self.report(paths, green_interval=2)
        self.assertTrue(report["gates"]["green_drift_within_bounds"])
        self.assertTrue(report["valid"], report["gates"])

    def test_green_drift_gate_cannot_be_relaxed(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_segments(directory, green_interval=2, green_drift=3e-8)
            report = self.report(paths, green_interval=2)
        self.assertFalse(report["gates"]["green_drift_within_bounds"])
        self.assertFalse(report["valid"])

    def test_upgraded_interval_is_checked_on_every_segment(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = self.write_segments(directory, green_interval=4, green_drift=1e-9)
            report = self.report(paths, green_interval=2)
        self.assertFalse(report["gates"]["complete_finite_segmented_run"])
        self.assertFalse(report["valid"])


class LuTraceSummaryTests(unittest.TestCase):
    def record(self):
        return {
            "call_site": "identity_middle",
            "dimension": 1,
            "rank": 1,
            "nonzero_pivots": 1,
            "exact_zero_tail": 0,
            "threshold": 1e-19,
            "max_pivot": 1.0,
            "min_nonzero_pivot_over_max": 1.0,
            "max_nonzero_pivot_over_max": 1.0,
            "solve_kind": "full",
            "input_finite": True,
            "factor_finite": True,
            "inverse_finite": True,
        }

    def test_full_rank_trace_is_admissible(self):
        report = compare_lu_replay.summarize_lu_trace([self.record()])
        self.assertTrue(report["simplified_gpu_lu_admissible_for_this_trace"])
        self.assertTrue(report["matrices_finite"])
        self.assertTrue(report["pivot_metrics_finite"])

    def test_zero_pivot_has_a_machine_readable_verdict(self):
        record = self.record()
        record.update({
            "rank": 0,
            "nonzero_pivots": 0,
            "exact_zero_tail": 1,
            "max_pivot": 0.0,
            "min_nonzero_pivot_over_max": None,
            "max_nonzero_pivot_over_max": None,
            "solve_kind": "zero",
        })
        report = compare_lu_replay.summarize_lu_trace([record])
        self.assertFalse(report["simplified_gpu_lu_admissible_for_this_trace"])
        self.assertTrue(report["matrices_finite"])
        self.assertFalse(report["pivot_metrics_finite"])
        self.assertEqual(report["solve_counts"], {"zero": 1})
        self.assertIsNone(
            report["minimum_nonzero_pivot_over_max_by_call_site"]["identity_middle"]
        )
        json.dumps(report, allow_nan=False)


class GpuReplayComparatorTests(unittest.TestCase):
    def record(self, sweep, accepted, attempted, rebuilds, raw=0.1, cumulative=None):
        if cumulative is None:
            cumulative = raw
        return {
            "sweep": sweep,
            "backend": "gpu",
            "precision": "dd",
            "green_rebuild_interval": 1,
            "accepted": accepted,
            "attempted": attempted,
            "green_rebuilds": rebuilds,
            "raw_max_green_frobenius_drift_per_site": raw,
            "raw_max_green_diagonal_drift": raw,
            "cumulative_max_green_frobenius_drift_per_site": cumulative,
            "cumulative_max_green_diagonal_drift": cumulative,
            "raw_green_drift_finite": True,
            "green_drift_finite": True,
        }

    def replay(self, records, start_sweep=100, outcome="completed"):
        return {
            "header": {
                "backend": "gpu",
                "precision": "dd",
                "lx": 14,
                "ly": 14,
                "slices": 67,
                "dtau": 0.1,
                "U": 5,
                "mu": -0.692232,
                "seed": 20261231,
                "green_rebuild_interval": 1,
                "start_sweep": start_sweep,
                "bound": 2e-8,
            },
            "records": records,
            "status": {
                "completed_sweeps": len(records),
                "final_sweep": start_sweep + len(records),
                "outcome": outcome,
            },
        }

    def reference(self, records, outcome="completed"):
        replay = self.replay(records, outcome=outcome)
        replay["header"].pop("backend")
        replay["header"].pop("precision")
        replay["header"]["green_rebuild_interval"] = 2
        for record in replay["records"]:
            for field in (
                "backend",
                "precision",
                "green_rebuild_interval",
                "raw_max_green_frobenius_drift_per_site",
                "raw_max_green_diagonal_drift",
                "raw_green_drift_finite",
            ):
                record.pop(field)
            record["green_drift_finite"] = 1
        return replay

    def small_records(self):
        return [
            self.record(101, 100, 200, 67, raw=1e-9),
            self.record(102, 200, 400, 134, raw=2e-9, cumulative=2e-9),
        ]

    def test_counter_mismatch_is_machine_readable(self):
        candidate_records = self.small_records()
        reference_records = self.small_records()
        candidate_records[1]["accepted"] += 1
        result = compare_gpu_replay.evaluate_g5(
            self.replay(candidate_records),
            self.reference(reference_records),
            exit_code=0,
        )
        self.assertEqual(result["verdict"], "hard_failure")
        self.assertFalse(result["hard_gates"]["reference_counters"]["passed"])
        self.assertEqual(result["mismatches"][0]["kind"], "counter")
        self.assertEqual(result["mismatches"][0]["sweep"], 102)
        self.assertEqual(result["mismatches"][0]["field"], "accepted")
        json.dumps(result, allow_nan=False)

    def test_restart_reconstruction_uses_raw_drift_and_segment_rebuilds(self):
        uninterrupted = [
            self.record(101, 100, 200, 67, raw=0.1, cumulative=0.1),
            self.record(102, 200, 400, 134, raw=0.4, cumulative=0.4),
            self.record(103, 300, 600, 201, raw=0.2, cumulative=0.4),
            self.record(104, 400, 800, 268, raw=0.3, cumulative=0.4),
        ]
        first = [dict(record) for record in uninterrupted[:2]]
        resumed = [dict(record) for record in uninterrupted[2:]]
        resumed[0]["green_rebuilds"] = 67
        resumed[0]["cumulative_max_green_frobenius_drift_per_site"] = 0.2
        resumed[0]["cumulative_max_green_diagonal_drift"] = 0.2
        resumed[1]["green_rebuilds"] = 134
        resumed[1]["cumulative_max_green_frobenius_drift_per_site"] = 0.3
        resumed[1]["cumulative_max_green_diagonal_drift"] = 0.3
        result = compare_gpu_replay.compare_restart(uninterrupted, first, resumed)
        self.assertTrue(result["passed"], result["mismatches"])
        self.assertEqual(result["split_summary"]["green_rebuilds"], 268)
        self.assertEqual(
            result["split_summary"]["max_raw_green_frobenius_drift_per_site"], 0.4
        )
        resumed[0]["raw_max_green_frobenius_drift_per_site"] = 0.25
        changed = compare_gpu_replay.compare_restart(uninterrupted, first, resumed)
        self.assertFalse(changed["passed"])
        self.assertTrue(any(
            mismatch["kind"] == "restart_record" and
            mismatch["field"] == "raw_max_green_frobenius_drift_per_site"
            for mismatch in changed["mismatches"]
        ))

    def test_boundary_continuation_merges_rebuilds_and_cumulative_drift(self):
        uninterrupted = [
            self.record(101, 100, 200, 67, raw=0.1, cumulative=0.1),
            self.record(102, 200, 400, 134, raw=0.4, cumulative=0.4),
            self.record(103, 300, 600, 67, raw=0.2, cumulative=0.2),
            self.record(104, 400, 800, 134, raw=0.3, cumulative=0.3),
        ]
        prefix = self.replay(uninterrupted[:2])
        prefix.pop("status")
        resumed = self.replay(uninterrupted[2:], start_sweep=102)
        combined = merge_gpu_replay.merge_replays(prefix, resumed)
        self.assertEqual(len(combined["records"]), 4)
        self.assertEqual(combined["records"][-1]["green_rebuilds"], 268)
        self.assertEqual(combined["status"]["completed_sweeps"], 4)
        self.assertEqual(combined["status"]["final_sweep"], 104)
        self.assertEqual(combined["records"][2]["accepted"], 300)
        self.assertEqual(
            combined["records"][2]["cumulative_max_green_frobenius_drift_per_site"],
            0.4,
        )
        self.assertEqual(
            combined["records"][2]["raw_max_green_frobenius_drift_per_site"],
            0.2,
        )
        resumed["header"]["start_sweep"] = 101
        with self.assertRaisesRegex(ValueError, "boundary"):
            merge_gpu_replay.merge_replays(prefix, resumed)

    def test_finite_flags_require_consistent_null_metrics(self):
        record = self.record(101, 100, 200, 67)
        record["raw_green_drift_finite"] = False
        record["green_drift_finite"] = 0
        for field in (
            "raw_max_green_frobenius_drift_per_site",
            "raw_max_green_diagonal_drift",
            "cumulative_max_green_frobenius_drift_per_site",
            "cumulative_max_green_diagonal_drift",
        ):
            record[field] = None
        compare_gpu_replay.validate_record(record, candidate=True)
        record["raw_max_green_diagonal_drift"] = 0.0
        with self.assertRaisesRegex(compare_gpu_replay.ReplayValidationError, "must be null"):
            compare_gpu_replay.validate_record(record, candidate=True)
        record["raw_max_green_diagonal_drift"] = None
        record["raw_green_drift_finite"] = True
        with self.assertRaisesRegex(compare_gpu_replay.ReplayValidationError, "must be finite"):
            compare_gpu_replay.validate_record(record, candidate=True)
        record["raw_green_drift_finite"] = False
        summary = compare_gpu_replay.reconstruct_summary([[self.record(
            101, 100, 200, 67
        )], [record]])
        self.assertFalse(summary["raw_green_drift_finite"])
        self.assertFalse(summary["green_drift_finite"])

    def test_g4_crossing_only_differences_are_inconclusive(self):
        reference_records = self.small_records()
        reference_records[-1]["cumulative_max_green_frobenius_drift_per_site"] = 3e-8
        reference_records[-1]["cumulative_max_green_diagonal_drift"] = 3e-8
        reference = self.reference(reference_records, outcome="drift_exceeded")
        earlier_records = self.small_records()[:1]
        earlier_records[-1]["cumulative_max_green_frobenius_drift_per_site"] = 3e-8
        earlier_records[-1]["cumulative_max_green_diagonal_drift"] = 3e-8
        earlier = self.replay(earlier_records, outcome="drift_exceeded")
        result = compare_gpu_replay.evaluate_g4(
            earlier, reference, exit_code=3, checkpoint_matches=False
        )
        self.assertEqual(result["verdict"], "inconclusive_crossing_review")
        self.assertTrue(all(
            gate["passed"] for gate in result["hard_gates"].values()
        ))
        self.assertFalse(result["completion_gates"]["full_sweep_count"]["passed"])

        completed_records = self.small_records()
        completed_records[-1]["cumulative_max_green_frobenius_drift_per_site"] = 3e-8
        completed_records[-1]["cumulative_max_green_diagonal_drift"] = 3e-8
        completed = self.replay(completed_records, outcome="completed")
        result = compare_gpu_replay.evaluate_g4(
            completed, reference, exit_code=0, checkpoint_matches=True
        )
        self.assertEqual(result["verdict"], "inconclusive_crossing_review")
        self.assertTrue(result["hard_gates"]["common_trajectory_counters"]["passed"])
        self.assertTrue(result["hard_gates"]["final_checkpoint_at_common_sweep"]["passed"])
        self.assertFalse(result["completion_gates"]["drift_failure_exit_code"]["passed"])


if __name__ == "__main__":
    unittest.main()
