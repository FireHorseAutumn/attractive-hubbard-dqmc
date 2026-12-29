#!/usr/bin/env python3
"""Execute the predeclared segmented shakedown without launching production."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from shakedown_report import (
    EXPECTED_MU,
    EXPECTED_SEGMENTS,
    EXPECTED_SEED,
    EXPECTED_WARMUP,
    SWEEPS_PER_SEGMENT,
    build_report,
)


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


class Shakedown:
    def __init__(self, executable, output_dir, protocol, calibration_state):
        self.executable = executable.resolve()
        self.output_dir = output_dir.resolve()
        self.protocol = protocol.resolve()
        self.calibration_state_path = calibration_state.resolve()
        self.root = Path(__file__).resolve().parents[1]
        with self.calibration_state_path.open(encoding="utf-8") as stream:
            calibration = json.load(stream)
        if not calibration.get("shakedown_authorized"):
            raise ValueError("calibration has not authorized shakedown")
        if calibration.get("selected_mu") != EXPECTED_MU:
            raise ValueError("validated mu differs from the shakedown protocol")
        self.state_path = self.output_dir / "shakedown_state.json"
        self.monitor_path = self.output_dir / "shakedown_monitor.jsonl"
        for path in (self.state_path, self.monitor_path):
            if path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.root, text=True
        ).strip()
        self.state = {
            "protocol": str(self.protocol),
            "source_commit": source_commit,
            "executable": str(self.executable),
            "executable_sha256": sha256(self.executable),
            "calibration_state": str(self.calibration_state_path),
            "calibration_state_sha256": sha256(self.calibration_state_path),
            "mu": EXPECTED_MU,
            "seed": EXPECTED_SEED,
            "warmup": EXPECTED_WARMUP,
            "segments": [],
            "outcome": "running",
            "production_sizing_authorized": False,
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

    def run_segment(self, segment_index):
        first_sweep = segment_index * SWEEPS_PER_SEGMENT + 1
        last_sweep = (segment_index + 1) * SWEEPS_PER_SEGMENT
        stem = f"shakedown_{first_sweep:04d}_{last_sweep:04d}"
        jsonl_path = self.output_dir / f"{stem}.jsonl"
        log_path = self.output_dir / f"{stem}.log"
        checkpoint_path = self.output_dir / f"{stem}.chk"
        for path in (jsonl_path, log_path, checkpoint_path):
            if path.exists():
                raise FileExistsError(f"refusing to overwrite {path}")
        common = [
            "/usr/bin/time",
            "-v",
            str(self.executable),
            "--sweeps", str(SWEEPS_PER_SEGMENT),
            "--warmup", str(EXPECTED_WARMUP),
            "--measure-every", "1",
            "--checkpoint", str(checkpoint_path),
            "--checkpoint-every", str(SWEEPS_PER_SEGMENT),
            "--out", str(jsonl_path),
        ]
        if segment_index == 0:
            command = [
                *common,
                "--lx", "14",
                "--ly", "14",
                "--T", "0.15",
                "--dtau", "0.1",
                "--U", "5",
                "--mu", f"{EXPECTED_MU:.6f}",
                "--seed", str(EXPECTED_SEED),
            ]
        else:
            previous = self.output_dir / (
                f"shakedown_{first_sweep - SWEEPS_PER_SEGMENT:04d}_"
                f"{first_sweep - 1:04d}.chk"
            )
            command = [*common, "--resume", str(previous)]
        self.monitor("segment_start", segment=segment_index + 1, command=command)
        with log_path.open("x", encoding="utf-8") as log:
            result = subprocess.run(
                command, cwd=self.root, stdout=log, stderr=log, check=False
            )
        self.monitor(
            "segment_end", segment=segment_index + 1, returncode=result.returncode
        )
        record = {
            "segment": segment_index + 1,
            "first_sweep": first_sweep,
            "last_sweep": last_sweep,
            "command": command,
            "returncode": result.returncode,
        }
        for name, path in (
            ("jsonl", jsonl_path),
            ("log", log_path),
            ("checkpoint", checkpoint_path),
        ):
            record[name] = (
                {"path": str(path), "sha256": sha256(path)}
                if path.exists()
                else {"path": str(path), "missing": True}
            )
        self.state["segments"].append(record)
        if result.returncode != 0:
            self.state["outcome"] = "driver_error"
            self.save_state()
            raise RuntimeError(
                f"shakedown segment {segment_index + 1} failed with {result.returncode}"
            )
        if any(record[name].get("missing") for name in ("jsonl", "log", "checkpoint")):
            self.state["outcome"] = "missing_artifact"
            self.save_state()
            raise RuntimeError(f"shakedown segment {segment_index + 1} lacks an artifact")
        self.save_state()
        return jsonl_path

    def execute(self):
        shutil.copyfile(self.protocol, self.output_dir / "SHAKEDOWN_PROTOCOL.md")
        write_new_json(self.output_dir / "shakedown_plan.json", self.state)
        self.save_state()
        paths = [
            self.run_segment(segment_index)
            for segment_index in range(EXPECTED_SEGMENTS)
        ]
        analysis_path = self.output_dir / "shakedown_analysis.json"
        report = build_report(paths)
        write_new_json(analysis_path, report)
        self.state["analysis"] = str(analysis_path)
        self.state["analysis_sha256"] = sha256(analysis_path)
        self.state["outcome"] = "valid" if report["valid"] else "invalid"
        self.state["production_sizing_authorized"] = report["valid"]
        self.save_state()
        self.monitor(
            "shakedown_gate",
            outcome=self.state["outcome"],
            gates=report["gates"],
        )
        print(json.dumps({
            "outcome": self.state["outcome"],
            "production_sizing_authorized": report["valid"],
            "gates": report["gates"],
        }, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--calibration-state", required=True, type=Path)
    args = parser.parse_args()
    shakedown = Shakedown(
        args.executable, args.output_dir, args.protocol, args.calibration_state
    )
    shakedown.execute()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"shakedown stopped: {error}", file=sys.stderr)
        raise
