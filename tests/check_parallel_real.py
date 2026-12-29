#!/usr/bin/env python3

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import dqmc_parallel
from dqmc_stats import read_run


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=Path)
    args = parser.parse_args()
    executable = args.executable.resolve()
    with tempfile.TemporaryDirectory(prefix="dqmc_parallel_real_") as directory:
        root = Path(directory)
        plan_path = root / "plan.json"
        jobs = []
        for seed in (20261225, 20261226):
            jobs.append({
                "id": f"seed{seed}",
                "lx": 2,
                "ly": 2,
                "beta": 2.0,
                "dtau": 0.2,
                "U": 4.0,
                "mu": 0.25,
                "seed": seed,
                "warmup": 4,
                "sweeps_per_segment": 2,
                "segments": 2,
                "measure_every": 1,
                "green_rebuild_interval": 2,
                "checkpoint_every": 2,
            })
        plan_path.write_text(
            json.dumps({"executable": str(executable), "jobs": jobs}),
            encoding="utf-8",
        )
        output = root / "output"
        state = dqmc_parallel.ParallelRunner(plan_path, output, 2).execute()
        require(state["status"] == "completed", f"real jobs failed: {state}")

        for seed in (20261225, 20261226):
            job_root = output / "jobs" / f"seed{seed}"
            first = job_root / "segment_0001" / "attempt_0001"
            second = job_root / "segment_0002" / "attempt_0001"
            first_started = json.loads((first / "started.json").read_text())
            second_started = json.loads((second / "started.json").read_text())
            require("--green-rebuild-interval" in first_started["argv"], "missing cadence")
            interval_index = first_started["argv"].index("--green-rebuild-interval")
            require(first_started["argv"][interval_index + 1] == "2", "wrong cadence")
            require(
                second_started["argv"][-2:] == [
                    "--resume",
                    str(first / "checkpoint.chk"),
                ],
                "second segment did not resume the first checkpoint",
            )
            for segment, attempt in enumerate((first, second)):
                run = read_run(attempt / "measurements.jsonl")
                require(len(run["headers"]) == 1, "missing header")
                require(len(run["summaries"]) == 1, "missing summary")
                require(len(run["numerics"]) == 1, "missing numerics")
                header = run["headers"][0]
                require(header["green_rebuild_interval"] == 2, "header cadence mismatch")
                require(header["start_sweep"] == segment * 2, "segment offset mismatch")
                require(len(run["measurements"]) == 2, "measurement count mismatch")
                numerics = run["numerics"][0]
                require(
                    numerics["max_green_frobenius_drift_per_site"] <= 2e-8
                    and numerics["max_green_diagonal_drift"] <= 2e-8,
                    "real driver exceeded the Green drift bound",
                )
                require((attempt / "checkpoint.chk").stat().st_size > 0, "empty checkpoint")

        artifact_paths = [
            path for path in (output / "jobs").rglob("*") if path.is_file()
        ]
        before = {path: dqmc_parallel.sha256(path) for path in artifact_paths}
        resumed = dqmc_parallel.ParallelRunner(plan_path, output, 2, resume=True).execute()
        require(resumed["status"] == "completed", "completed resume failed")
        after = {path: dqmc_parallel.sha256(path) for path in artifact_paths}
        require(before == after, "completed resume changed job artifacts")
    print("PASS two independent real-driver jobs with bounded concurrency")
    print("PASS interval-two headers and serial checkpoint-resumed second segments")
    print("PASS JSONL numerics and completed-plan artifact-preserving resume")


if __name__ == "__main__":
    main()
