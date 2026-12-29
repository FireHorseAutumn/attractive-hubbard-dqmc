#!/usr/bin/env python3
"""Statistical analysis for DQMC JSONL measurement streams."""

import argparse
import json
import math
from pathlib import Path

CHANNELS = (
    "density",
    "energy",
    "double_occupancy",
    "pair_structure",
    "minus_kinetic_x",
    "lambda_T_qy1",
    "lambda_L_qx1",
)
MEASUREMENT_FIELDS = {"sweep", *CHANNELS}
NUMERICS_FIELDS = {
    "green_rebuilds",
    "green_drift_finite",
    "max_green_frobenius_drift",
    "max_green_frobenius_drift_per_site",
    "max_green_diagonal_drift",
}


def validate_numerics(value, path, line_number):
    if set(value) != NUMERICS_FIELDS:
        raise ValueError(f"{path}:{line_number}: invalid numerics fields")
    rebuilds = value["green_rebuilds"]
    if isinstance(rebuilds, bool) or not isinstance(rebuilds, int) or rebuilds < 0:
        raise ValueError(f"{path}:{line_number}: invalid Green rebuild count")
    finite = value["green_drift_finite"]
    if isinstance(finite, bool) or finite not in (0, 1):
        raise ValueError(f"{path}:{line_number}: invalid drift status")
    if finite != 1:
        raise ValueError(f"{path}:{line_number}: nonfinite Green drift")
    for name in NUMERICS_FIELDS - {"green_rebuilds", "green_drift_finite"}:
        drift = value[name]
        if (
            isinstance(drift, bool)
            or not isinstance(drift, (int, float))
            or not math.isfinite(drift)
            or drift < 0.0
        ):
            raise ValueError(f"{path}:{line_number}: invalid {name}")


def sample_statistics(values):
    if not values:
        raise ValueError("a measurement series must not be empty")
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return mean, 0.0, 0.0
    sample_variance = math.fsum((value - mean) ** 2 for value in values) / (n - 1)
    sample_sd = math.sqrt(sample_variance)
    return mean, sample_sd, sample_sd / math.sqrt(n)


def autocorrelation_statistics(values, window_factor=6.0):
    n = len(values)
    if n < 2:
        raise ValueError("autocorrelation requires at least two measurements")
    mean = math.fsum(values) / n
    population_variance = math.fsum((value - mean) ** 2 for value in values) / n
    if population_variance == 0.0:
        return {
            "tau_int": 0.5,
            "window": 0,
            "window_converged": True,
            "effective_samples": float(n),
            "stderr_autocorrelation": 0.0,
        }
    if n < 16:
        return {
            "tau_int": None,
            "window": None,
            "window_converged": None,
            "effective_samples": None,
            "stderr_autocorrelation": None,
        }

    centered = [value - mean for value in values]
    rho = [1.0]
    for lag in range(1, n):
        covariance = math.fsum(
            centered[index] * centered[index + lag]
            for index in range(n - lag)
        )
        rho.append(covariance / (population_variance * n))

    cumulative = 0.0
    tau = 0.5
    window = n - 2
    converged = False
    for candidate_window in range(1, n - 1):
        cumulative += rho[candidate_window]
        candidate_tau = max(0.5, 0.5 + cumulative)
        if candidate_window >= window_factor * candidate_tau:
            tau = candidate_tau
            window = candidate_window
            converged = True
            break
    if not converged:
        tau = max(0.5, 0.5 + cumulative)
    effective_samples = n / (2.0 * tau)
    _, sample_sd, _ = sample_statistics(values)
    return {
        "tau_int": tau,
        "window": window,
        "window_converged": converged,
        "effective_samples": effective_samples,
        "stderr_autocorrelation": sample_sd / math.sqrt(effective_samples),
    }


def blocking_statistics(values, minimum_bins=8):
    if minimum_bins < 2:
        raise ValueError("minimum_bins must be at least two")
    level = list(values)
    bin_size = 1
    levels = []
    while len(level) // 2 >= minimum_bins:
        level = [
            0.5 * (level[index] + level[index + 1])
            for index in range(0, len(level) - 1, 2)
        ]
        bin_size *= 2
        _, _, stderr = sample_statistics(level)
        levels.append({"bin_size": bin_size, "bins": len(level), "stderr": stderr})
    return levels


def summarize(values):
    mean, sample_sd, stderr_naive = sample_statistics(values)
    result = {
        "measurements": len(values),
        "mean": mean,
        "sample_sd": sample_sd,
        "stderr_naive": stderr_naive,
    }
    if len(values) >= 2:
        result.update(autocorrelation_statistics(values))
    else:
        result.update({
            "tau_int": None,
            "window": None,
            "window_converged": None,
            "effective_samples": None,
            "stderr_autocorrelation": None,
        })
    levels = blocking_statistics(values)
    result["blocking"] = levels
    result["stderr_binned"] = levels[-1]["stderr"] if levels else stderr_naive
    result["bin_size"] = levels[-1]["bin_size"] if levels else 1
    estimates = [stderr_naive, result["stderr_binned"]]
    if result["stderr_autocorrelation"] is not None:
        estimates.append(result["stderr_autocorrelation"])
    result["stderr_reported"] = max(estimates)
    result["three_stderr_interval"] = [
        mean - 3.0 * result["stderr_reported"],
        mean + 3.0 * result["stderr_reported"],
    ]
    return result


def read_run(path):
    headers = []
    measurements = []
    summaries = []
    numerics = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if set(record) == {"header"}:
                headers.append(record["header"])
                continue
            if set(record) == {"summary"}:
                summaries.append(record["summary"])
                continue
            if set(record) == {"numerics"}:
                validate_numerics(record["numerics"], path, line_number)
                numerics.append(record["numerics"])
                continue
            if set(record) != MEASUREMENT_FIELDS:
                raise ValueError(f"{path}:{line_number}: invalid measurement fields")
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in record.values()
            ):
                raise ValueError(f"{path}:{line_number}: non-finite measurement")
            measurements.append(record)
    if not measurements:
        raise ValueError(f"{path}: no measurements")
    return {
        "headers": headers,
        "measurements": measurements,
        "summaries": summaries,
        "numerics": numerics,
    }


def analyze_run(path):
    run = read_run(path)
    rows = run["measurements"]
    derived = {
        "rho_s": [
            (row["minus_kinetic_x"] - row["lambda_T_qy1"]) / 4.0 for row in rows
        ],
        "gauge_residual": [
            row["lambda_L_qx1"] - row["minus_kinetic_x"] for row in rows
        ],
    }
    channels = {
        channel: summarize([row[channel] for row in rows]) for channel in CHANNELS
    }
    channels.update({name: summarize(values) for name, values in derived.items()})
    return {
        "file": str(path),
        "headers": run["headers"],
        "summary_records": len(run["summaries"]),
        "numerics": run["numerics"],
        "channels": channels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = {"runs": [analyze_run(path) for path in args.runs]}
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
