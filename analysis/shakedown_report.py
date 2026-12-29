#!/usr/bin/env python3
"""Analyze the segmented L=14 autocorrelation shakedown and its fixed gates."""

import argparse
import json
import math
from pathlib import Path

from dqmc_stats import CHANNELS, read_run, summarize

EXPECTED_MU = -0.692232
EXPECTED_SEED = 20261231
EXPECTED_WARMUP = 200
EXPECTED_SEGMENTS = 10
SWEEPS_PER_SEGMENT = 100
MINIMUM_PRIMARY_ESS = 30.0
PRODUCTION_TARGET_ESS = 200.0
DERIVED_CHANNELS = ("rho_s", "gauge_residual")


def series_for(rows):
    series = {channel: [row[channel] for row in rows] for channel in CHANNELS}
    series["rho_s"] = [
        (row["minus_kinetic_x"] - row["lambda_T_qy1"]) / 4.0 for row in rows
    ]
    series["gauge_residual"] = [
        row["lambda_L_qx1"] - row["minus_kinetic_x"] for row in rows
    ]
    return series


def split_half_summary(values):
    if len(values) % 2:
        raise ValueError("split-half analysis requires an even measurement count")
    midpoint = len(values) // 2
    first = summarize(values[:midpoint])
    second = summarize(values[midpoint:])
    difference = second["mean"] - first["mean"]
    combined_stderr = math.sqrt(
        first["stderr_reported"] ** 2 + second["stderr_reported"] ** 2
    )
    return {
        "first_half": first,
        "second_half": second,
        "second_minus_first": difference,
        "combined_stderr": combined_stderr,
        "within_three_stderr": abs(difference) <= 3.0 * combined_stderr,
    }


def expected_header(
    header,
    segment_index,
    sweeps_per_segment=SWEEPS_PER_SEGMENT,
    green_rebuild_interval=None,
):
    expected = {
        "lx": 14,
        "ly": 14,
        "slices": 67,
        "dtau": 0.1,
        "beta": 6.7,
        "U": 5,
        "mu": EXPECTED_MU,
        "seed": EXPECTED_SEED,
        "warmup": EXPECTED_WARMUP,
        "start_sweep": segment_index * sweeps_per_segment,
    }
    if green_rebuild_interval is not None:
        expected["green_rebuild_interval"] = green_rebuild_interval
        expected["recompute_after_sweep"] = 1
    return all(
        key in header
        and math.isclose(header[key], value, rel_tol=0.0, abs_tol=1e-10)
        for key, value in expected.items()
    )


def build_report(
    paths,
    expected_segments=EXPECTED_SEGMENTS,
    sweeps_per_segment=SWEEPS_PER_SEGMENT,
    minimum_primary_ess=MINIMUM_PRIMARY_ESS,
    production_target_ess=PRODUCTION_TARGET_ESS,
    green_rebuild_interval=None,
    maximum_green_drift=2e-8,
):
    runs = [read_run(path) for path in paths]
    headers = [run["headers"] for run in runs]
    rows = [row for run in runs for row in run["measurements"]]
    series = series_for(rows)
    channels = {name: summarize(values) for name, values in series.items()}
    split_halves = {name: split_half_summary(values) for name, values in series.items()}
    expected_measurements = expected_segments * sweeps_per_segment

    headers_valid = len(runs) == expected_segments and all(
        len(segment_headers) == 1
        and expected_header(
            segment_headers[0],
            segment_index,
            sweeps_per_segment,
            green_rebuild_interval,
        )
        for segment_index, segment_headers in enumerate(headers)
    )
    expected_sweeps = list(range(1, expected_measurements + 1))
    completeness = (
        len(rows) == expected_measurements
        and [row["sweep"] for row in rows] == expected_sweeps
        and all(len(run["summaries"]) == 1 for run in runs)
        and headers_valid
    )
    density_interval_passes = 0.48 <= channels["density"]["mean"] <= 0.52
    gauge_interval = channels["gauge_residual"]["three_stderr_interval"]
    gauge_passes = gauge_interval[0] <= 0.0 <= gauge_interval[1]
    autocorrelation_converged = all(
        channel["window_converged"] is True for channel in channels.values()
    )
    primary_ess_passes = all(
        channels[name]["effective_samples"] is not None
        and channels[name]["effective_samples"] >= minimum_primary_ess
        for name in ("density", "rho_s")
    )
    stationarity_passes = all(
        split_halves[name]["within_three_stderr"] for name in ("density", "rho_s")
    )
    numerics = [run["numerics"] for run in runs]
    green_drift_passes = green_rebuild_interval is None or (
        len(runs) == expected_segments
        and all(
            len(records) == 1
            and records[0]["green_rebuilds"] > 0
            and records[0]["max_green_frobenius_drift_per_site"]
            <= maximum_green_drift
            and records[0]["max_green_diagonal_drift"] <= maximum_green_drift
            for records in numerics
        )
    )
    gates = {
        "complete_finite_segmented_run": completeness,
        "green_drift_within_bounds": green_drift_passes,
        "density_within_0p02": density_interval_passes,
        "gauge_three_stderr_contains_zero": gauge_passes,
        "all_autocorrelation_windows_converged": autocorrelation_converged,
        "density_and_rho_s_minimum_ess": primary_ess_passes,
        "density_and_rho_s_split_halves_consistent": stationarity_passes,
    }
    sizing = {}
    for name, channel in channels.items():
        tau = channel["tau_int"]
        sizing[name] = {
            "tau_int": tau,
            "measured_sweeps_for_target_ess": (
                math.ceil(2.0 * tau * production_target_ess) if tau is not None else None
            ),
        }
    return {
        "files": [str(path) for path in paths],
        "headers": headers,
        "numerics": numerics,
        "green_rebuild_interval": green_rebuild_interval,
        "maximum_green_drift": maximum_green_drift,
        "expected_segments": expected_segments,
        "sweeps_per_segment": sweeps_per_segment,
        "measurements": len(rows),
        "channels": channels,
        "split_halves": split_halves,
        "gates": gates,
        "valid": all(gates.values()),
        "production_sizing_authorized": all(gates.values()),
        "sizing_target_ess_per_channel": production_target_ess,
        "sizing": sizing,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("segments", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--green-rebuild-interval", type=int)
    args = parser.parse_args()
    report = build_report(
        args.segments, green_rebuild_interval=args.green_rebuild_interval
    )
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "valid": report["valid"],
        "gates": report["gates"],
        "density_mean": report["channels"]["density"]["mean"],
        "rho_s_mean": report["channels"]["rho_s"]["mean"],
        "rho_s_effective_samples": report["channels"]["rho_s"]["effective_samples"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
