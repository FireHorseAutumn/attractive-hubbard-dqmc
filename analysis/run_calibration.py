#!/usr/bin/env python3
"""Run the predeclared bounded approximate-density calibration gate."""

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from dqmc_stats import analyze_run, read_run

TARGET_DENSITY = 0.5
TOLERANCE = 0.02
GENERATION_SEED = 20261229
VALIDATION_SEED = 20261230
SHAKEDOWN_SEED = 20261231
WARMUP = 20
MEASURED_SWEEPS = 32
CANDIDATE_CAP = 4
CHECKPOINT_EVERY = 8
PRIOR_LOW = {
    "mu": -0.72,
    "mean_density": 0.4698855,
    "source": "reactivation_20261226/precal_mu_neg0p72.jsonl",
}
PRIOR_HIGH = {
    "mu": -0.67,
    "mean_density": 0.52411059375,
    "source": "overnight_20261226/validation_mu_neg0p67.jsonl",
}


def within_tolerance(mean_density):
    return TARGET_DENSITY - TOLERANCE <= mean_density <= TARGET_DENSITY + TOLERANCE


def initial_candidate():
    return select_candidate(PRIOR_LOW, PRIOR_HIGH)


def select_candidate(low, high):
    if not low["mu"] < high["mu"]:
        raise ValueError("invalid chemical-potential bracket")
    if not low["mean_density"] < TARGET_DENSITY < high["mean_density"]:
        raise ValueError("density estimates do not bracket the target")
    width = high["mu"] - low["mu"]
    density_change = high["mean_density"] - low["mean_density"]
    if density_change > 0.0:
        candidate = low["mu"] + width * (
            (TARGET_DENSITY - low["mean_density"]) / density_change
        )
    else:
        candidate = 0.5 * (low["mu"] + high["mu"])
    lower_bound = low["mu"] + 0.1 * width
    upper_bound = high["mu"] - 0.1 * width
    candidate = min(upper_bound, max(lower_bound, candidate))
    return round(candidate, 6)


def update_bracket(low, high, point):
    if point["mean_density"] < TARGET_DENSITY and point["mu"] > low["mu"]:
        low = point
    elif point["mean_density"] > TARGET_DENSITY and point["mu"] < high["mu"]:
        high = point
    return low, high


def mu_label(mu):
    return f"{mu:.6f}".replace("-", "m").replace(".", "p")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def replace_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


class Calibration:
    def __init__(self, executable, output_dir, protocol):
        self.executable = executable.resolve()
        self.output_dir = output_dir.resolve()
        self.protocol = protocol.resolve()
        self.root = Path(__file__).resolve().parents[1]
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.root, text=True
        ).strip()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.monitor_path = self.output_dir / "monitor.jsonl"
        if self.monitor_path.exists():
            raise FileExistsError(f"refusing to overwrite {self.monitor_path}")
        self.state_path = self.output_dir / "calibration_state.json"
        if self.state_path.exists():
            raise FileExistsError(f"refusing to overwrite {self.state_path}")
        self.state = {
            "protocol": str(self.protocol),
            "source_commit": source_commit,
            "executable": str(self.executable),
            "executable_sha256": sha256(self.executable),
            "target_density": TARGET_DENSITY,
            "tolerance": TOLERANCE,
            "generation_seed": GENERATION_SEED,
            "validation_seed": VALIDATION_SEED,
            "shakedown_seed_if_validated": SHAKEDOWN_SEED,
            "candidate_warmup": WARMUP,
            "candidate_measured_sweeps": MEASURED_SWEEPS,
            "candidate_cap": CANDIDATE_CAP,
            "prior_low": PRIOR_LOW,
            "prior_high": PRIOR_HIGH,
            "candidates": [],
            "validation": None,
            "selected_mu": None,
            "shakedown_authorized": False,
            "outcome": "running",
        }

    def monitor(self, event, **fields):
        record = {
            "time_utc": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        with self.monitor_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

    def save_state(self):
        replace_json(self.state_path, self.state)

    def run_stage(self, stage, mu, seed):
        prefix = f"{stage}_mu_{mu_label(mu)}"
        jsonl_path = self.output_dir / f"{prefix}.jsonl"
        log_path = self.output_dir / f"{prefix}.log"
        checkpoint_path = self.output_dir / f"{prefix}.chk"
        analysis_path = self.output_dir / f"{prefix}_analysis.json"
        for path in (jsonl_path, log_path, checkpoint_path, analysis_path):
            if path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        command = [
            "/usr/bin/time",
            "-v",
            str(self.executable),
            "--lx", "14",
            "--ly", "14",
            "--T", "0.15",
            "--dtau", "0.1",
            "--U", "5",
            "--mu", f"{mu:.6f}",
            "--warmup", str(WARMUP),
            "--sweeps", str(MEASURED_SWEEPS),
            "--seed", str(seed),
            "--measure-every", "1",
            "--checkpoint", str(checkpoint_path),
            "--checkpoint-every", str(CHECKPOINT_EVERY),
            "--out", str(jsonl_path),
        ]
        self.monitor("stage_start", stage=stage, mu=mu, seed=seed, command=command)
        with log_path.open("x", encoding="utf-8") as log:
            result = subprocess.run(
                command,
                cwd=self.root,
                stdout=log,
                stderr=log,
                check=False,
            )
        self.monitor("stage_end", stage=stage, mu=mu, returncode=result.returncode)
        if result.returncode != 0:
            self.state["outcome"] = "driver_error"
            self.state["failed_stage"] = stage
            self.state["failed_returncode"] = result.returncode
            self.save_state()
            raise RuntimeError(f"{stage} driver failed with status {result.returncode}")

        analysis = analyze_run(jsonl_path)
        headers = analysis["headers"]
        if len(headers) != 1 or analysis["summary_records"] != 1:
            raise ValueError(f"{jsonl_path}: expected one complete run segment")
        header = headers[0]
        expected = {
            "lx": 14,
            "ly": 14,
            "slices": 67,
            "dtau": 0.1,
            "U": 5,
            "mu": mu,
            "seed": seed,
            "warmup": WARMUP,
            "start_sweep": 0,
        }
        for key, value in expected.items():
            if not math.isclose(header[key], value, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"{jsonl_path}: header {key}={header[key]} != {value}")
        density = analysis["channels"]["density"]
        if density["measurements"] != MEASURED_SWEEPS:
            raise ValueError(f"{jsonl_path}: incomplete measurement count")
        rows = read_run(jsonl_path)["measurements"]
        if [row["sweep"] for row in rows] != list(range(1, MEASURED_SWEEPS + 1)):
            raise ValueError(f"{jsonl_path}: incorrect sweep sequence")
        artifacts = {
            "jsonl": {"path": str(jsonl_path), "sha256": sha256(jsonl_path)},
            "log": {"path": str(log_path), "sha256": sha256(log_path)},
            "checkpoint": {
                "path": str(checkpoint_path),
                "sha256": sha256(checkpoint_path),
            },
        }
        record = {
            "stage": stage,
            "mu": mu,
            "seed": seed,
            "command": command,
            "returncode": result.returncode,
            "within_tolerance": within_tolerance(density["mean"]),
            "density": density,
            "gauge_residual": analysis["channels"]["gauge_residual"],
            "artifacts": artifacts,
        }
        write_new_json(analysis_path, record)
        record["analysis_file"] = str(analysis_path)
        return record

    def execute(self):
        shutil.copyfile(self.protocol, self.output_dir / "PROTOCOL.md")
        write_new_json(self.output_dir / "calibration_plan.json", self.state)
        self.save_state()
        low = dict(PRIOR_LOW)
        high = dict(PRIOR_HIGH)
        selected = None
        for index in range(1, CANDIDATE_CAP + 1):
            mu = initial_candidate() if index == 1 else select_candidate(low, high)
            candidate = self.run_stage(f"candidate_{index:02d}", mu, GENERATION_SEED)
            candidate["candidate_index"] = index
            self.state["candidates"].append(candidate)
            self.save_state()
            if candidate["within_tolerance"]:
                selected = candidate
                break
            low, high = update_bracket(low, high, candidate)
            self.state["current_low"] = low
            self.state["current_high"] = high
            self.save_state()

        if selected is None:
            self.state["outcome"] = "candidate_cap_exhausted"
            self.save_state()
            self.monitor("gate_stop", outcome=self.state["outcome"])
            return

        self.state["selected_mu"] = selected["mu"]
        self.save_state()
        validation = self.run_stage("validation", selected["mu"], VALIDATION_SEED)
        self.state["validation"] = validation
        if validation["seed"] == selected["seed"]:
            raise AssertionError("validation seed must be independent")
        if validation["within_tolerance"]:
            self.state["outcome"] = "validated"
            self.state["shakedown_authorized"] = True
        else:
            self.state["outcome"] = "independent_validation_failed"
        self.save_state()
        self.monitor(
            "gate_stop",
            outcome=self.state["outcome"],
            shakedown_authorized=self.state["shakedown_authorized"],
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    args = parser.parse_args()
    calibration = Calibration(args.executable, args.output_dir, args.protocol)
    calibration.execute()
    print(json.dumps({
        "outcome": calibration.state["outcome"],
        "selected_mu": calibration.state["selected_mu"],
        "candidates": len(calibration.state["candidates"]),
        "shakedown_authorized": calibration.state["shakedown_authorized"],
    }, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"calibration stopped: {error}", file=sys.stderr)
        raise
