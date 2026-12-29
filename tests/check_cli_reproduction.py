#!/usr/bin/env python3

import argparse
import json
import math
import subprocess
from pathlib import Path

MEASURE_EVERY = 2
TOTAL_SWEEPS = 24
SPLIT_SWEEP = 10
MEASUREMENT_FIELDS = {
    "sweep",
    "density",
    "energy",
    "double_occupancy",
    "pair_structure",
    "minus_kinetic_x",
    "lambda_T_qy1",
    "lambda_L_qx1",
}
SUMMARY_CHANNELS = (
    "density",
    "minus_kinetic_x",
    "lambda_T_qy1",
    "lambda_L_qx1",
)


def run(executable, arguments):
    command = [str(executable), *map(str, arguments)]
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"command failed: {' '.join(command)}\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )


def close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=2e-5, abs_tol=2e-6):
        raise AssertionError(f"{label}: {actual} != {expected}")


def stderr_of_mean(values, mean):
    if len(values) < 2:
        return 0.0
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    return math.sqrt(variance / len(values))


def expected_statistics(values):
    mean = sum(values) / len(values)
    naive = stderr_of_mean(values, mean)
    binned = naive
    bin_size = 1
    level = values
    while len(level) // 2 >= 8:
        level = [
            0.5 * (level[index] + level[index + 1])
            for index in range(0, len(level) - 1, 2)
        ]
        bin_size *= 2
        binned = stderr_of_mean(level, mean)
    return mean, naive, binned, bin_size


def read_run(path, start_sweep, sweeps):
    lines = path.read_text().splitlines(keepends=True)
    if not lines or any(not line.endswith("\n") for line in lines):
        raise AssertionError(f"{path}: every record must end with a newline")
    records = [json.loads(line) for line in lines]
    if (
        set(records[0]) != {"header"}
        or set(records[-2]) != {"summary"}
        or set(records[-1]) != {"numerics"}
    ):
        raise AssertionError(f"{path}: missing header, summary, or numerics")

    expected_header = {
        "lx": 2,
        "ly": 2,
        "slices": 10,
        "dtau": 0.2,
        "beta": 2.0,
        "U": 4.0,
        "mu": 0.25,
        "seed": 20261225,
        "green_rebuild_interval": 1,
        "recompute_after_sweep": 1,
        "warmup": 4,
        "start_sweep": start_sweep,
    }
    if records[0]["header"] != expected_header:
        raise AssertionError(f"{path}: unexpected header {records[0]['header']}")

    measurement_lines = lines[1:-2]
    measurements = [json.loads(line) for line in measurement_lines]
    expected_sweeps = [
        start_sweep + index + 1
        for index in range(sweeps)
        if index % MEASURE_EVERY == 0
    ]
    if [row.get("sweep") for row in measurements] != expected_sweeps:
        raise AssertionError(f"{path}: incorrect sweep sequence")
    for row in measurements:
        if set(row) != MEASUREMENT_FIELDS:
            raise AssertionError(f"{path}: incorrect measurement fields {set(row)}")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in row.values()
        ):
            raise AssertionError(f"{path}: non-finite or non-numeric measurement {row}")
        if not 0.0 <= row["density"] <= 2.0:
            raise AssertionError(f"{path}: density out of range {row['density']}")
        if not 0.0 <= row["double_occupancy"] <= 1.0:
            raise AssertionError(
                f"{path}: double occupancy out of range {row['double_occupancy']}"
            )
        stiffness = (row["minus_kinetic_x"] - row["lambda_T_qy1"]) / 4.0
        gauge_residual = row["lambda_L_qx1"] - row["minus_kinetic_x"]
        if not math.isfinite(stiffness) or not math.isfinite(gauge_residual):
            raise AssertionError(f"{path}: non-finite derived observable")

    summary = records[-2]["summary"]
    if set(summary) != {"measurements", *SUMMARY_CHANNELS}:
        raise AssertionError(f"{path}: incorrect summary fields {set(summary)}")
    if summary["measurements"] != len(measurements):
        raise AssertionError(f"{path}: incorrect measurement count")
    for channel in SUMMARY_CHANNELS:
        statistics = summary[channel]
        if set(statistics) != {"mean", "stderr_naive", "stderr_binned", "bin_size"}:
            raise AssertionError(f"{path}: incorrect {channel} summary fields")
        mean, naive, binned, bin_size = expected_statistics(
            [row[channel] for row in measurements]
        )
        close(statistics["mean"], mean, f"{path}: {channel} mean")
        close(statistics["stderr_naive"], naive, f"{path}: {channel} naive stderr")
        close(statistics["stderr_binned"], binned, f"{path}: {channel} binned stderr")
        if statistics["bin_size"] != bin_size:
            raise AssertionError(f"{path}: incorrect {channel} bin size")
    numerics = records[-1]["numerics"]
    expected_numerics = {
        "green_rebuilds",
        "green_drift_finite",
        "max_green_frobenius_drift",
        "max_green_frobenius_drift_per_site",
        "max_green_diagonal_drift",
    }
    if set(numerics) != expected_numerics:
        raise AssertionError(f"{path}: incorrect numerics fields {set(numerics)}")
    expected_rebuilds = 10 * (sweeps + (4 if start_sweep == 0 else 0))
    if numerics["green_rebuilds"] != expected_rebuilds:
        raise AssertionError(f"{path}: incorrect Green rebuild count")
    if numerics["green_drift_finite"] != 1:
        raise AssertionError(f"{path}: nonfinite Green drift")
    for name in expected_numerics - {"green_rebuilds", "green_drift_finite"}:
        value = numerics[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AssertionError(f"{path}: non-numeric {name}")
        if not math.isfinite(value) or value < 0.0:
            raise AssertionError(f"{path}: invalid {name} {value}")
    return measurement_lines


def common_arguments():
    return [
        "--lx", "2",
        "--ly", "2",
        "--beta", "2",
        "--dtau", "0.2",
        "--U", "4",
        "--mu", "0.25",
        "--warmup", "4",
        "--seed", "20261225",
        "--measure-every", str(MEASURE_EVERY),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    executable = args.executable.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    names = (
        "full.jsonl",
        "full.chk",
        "repeat.jsonl",
        "repeat.chk",
        "split.jsonl",
        "split.chk",
        "resumed.jsonl",
        "resumed.chk",
        "extended.jsonl",
        "extended.chk",
        "legacy_resumed.jsonl",
        "legacy_resumed.chk",
    )
    for name in names:
        (args.output_dir / name).unlink(missing_ok=True)
        (args.output_dir / f"{name}.tmp").unlink(missing_ok=True)

    def path(name):
        return args.output_dir / name

    for prefix, sweeps in (("full", TOTAL_SWEEPS), ("repeat", TOTAL_SWEEPS)):
        run(executable, [
            *common_arguments(),
            "--sweeps", str(sweeps),
            "--checkpoint", path(f"{prefix}.chk"),
            "--checkpoint-every", "7",
            "--out", path(f"{prefix}.jsonl"),
        ])
    run(executable, [
        *common_arguments(),
        "--sweeps", str(SPLIT_SWEEP),
        "--checkpoint", path("split.chk"),
        "--checkpoint-every", "6",
        "--out", path("split.jsonl"),
    ])
    run(executable, [
        "--resume", path("split.chk"),
        "--sweeps", str(TOTAL_SWEEPS - SPLIT_SWEEP),
        "--warmup", "4",
        "--measure-every", str(MEASURE_EVERY),
        "--checkpoint", path("resumed.chk"),
        "--checkpoint-every", "7",
        "--out", path("resumed.jsonl"),
    ])
    run(executable, [
        *common_arguments(),
        "--sweeps", str(TOTAL_SWEEPS + 4),
        "--checkpoint", path("extended.chk"),
        "--checkpoint-every", "7",
        "--out", path("extended.jsonl"),
    ])
    if args.baseline is None:
        raise AssertionError("a baseline directory is required for version-1 continuation")
    legacy_checkpoint = args.baseline / "checkpoint_v1.bin"
    legacy_bytes = legacy_checkpoint.read_bytes()
    run(executable, [
        "--resume", legacy_checkpoint,
        "--sweeps", "4",
        "--warmup", "4",
        "--measure-every", str(MEASURE_EVERY),
        "--checkpoint", path("legacy_resumed.chk"),
        "--checkpoint-every", "3",
        "--out", path("legacy_resumed.jsonl"),
    ])
    if legacy_checkpoint.read_bytes() != legacy_bytes:
        raise AssertionError("version-1 checkpoint input was modified")

    full_measurements = read_run(path("full.jsonl"), 0, TOTAL_SWEEPS)
    repeat_measurements = read_run(path("repeat.jsonl"), 0, TOTAL_SWEEPS)
    split_measurements = read_run(path("split.jsonl"), 0, SPLIT_SWEEP)
    resumed_measurements = read_run(
        path("resumed.jsonl"), SPLIT_SWEEP, TOTAL_SWEEPS - SPLIT_SWEEP
    )
    extended_measurements = read_run(path("extended.jsonl"), 0, TOTAL_SWEEPS + 4)
    legacy_measurements = read_run(path("legacy_resumed.jsonl"), TOTAL_SWEEPS, 4)
    if full_measurements + legacy_measurements != extended_measurements:
        raise AssertionError("version-1 checkpoint continuation changed the trajectory")
    if path("extended.chk").read_bytes() != path("legacy_resumed.chk").read_bytes():
        raise AssertionError("version-1 continuation changed the final checkpoint")
    if full_measurements != repeat_measurements:
        raise AssertionError("repeated measurement records differ")
    if full_measurements != split_measurements + resumed_measurements:
        raise AssertionError("checkpoint/resume changed the measurement trajectory")
    if path("full.jsonl").read_bytes() != path("repeat.jsonl").read_bytes():
        raise AssertionError("repeated JSONL artifacts differ")
    checkpoints = [path(f"{name}.chk").read_bytes() for name in ("full", "repeat", "resumed")]
    if checkpoints[0] != checkpoints[1] or checkpoints[0] != checkpoints[2]:
        raise AssertionError("final checkpoints differ")

    if args.baseline is not None:
        baseline_jsonl = args.baseline / "trajectory.jsonl"
        baseline_checkpoint = args.baseline / "checkpoint.bin"
        legacy_trajectory = args.baseline / "trajectory_v1.jsonl"
        full_lines = path("full.jsonl").read_text().splitlines(keepends=True)
        legacy_lines = legacy_trajectory.read_text().splitlines(keepends=True)
        if full_lines[1:-1] != legacy_lines[1:]:
            raise AssertionError("default-interval measurements or summary changed")
        if path("full.jsonl").read_bytes() != baseline_jsonl.read_bytes():
            raise AssertionError(
                f"deterministic JSONL changed; review and update {baseline_jsonl} deliberately"
            )
        if path("full.chk").read_bytes() != baseline_checkpoint.read_bytes():
            raise AssertionError(
                f"checkpoint bytes changed; review and update {baseline_checkpoint} deliberately"
            )

    print("PASS JSONL schema, finite observables, and summary consistency")
    print("PASS repeated-run JSONL and checkpoint byte equality")
    print("PASS uninterrupted versus checkpoint/resumed trajectory equality")
    print("PASS version-1 checkpoint continuation and final checkpoint equality")
    if args.baseline is not None:
        print("PASS default-interval measurement and summary compatibility")
        print(f"PASS committed baseline comparison: {args.baseline}")


if __name__ == "__main__":
    main()
