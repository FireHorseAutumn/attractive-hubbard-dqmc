#!/usr/bin/env python3
"""Execute the upgraded segmented shakedown without launching production."""

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from dqmc_parallel import (
    ATTEMPT_PATTERN,
    ParallelRunner,
    TerminationSignal,
    read_json,
    termination_signal_handler,
    replace_json,
    sha256,
    write_new_json,
)
from shakedown_report import (
    EXPECTED_MU,
    EXPECTED_SEGMENTS,
    EXPECTED_SEED,
    EXPECTED_WARMUP,
    SWEEPS_PER_SEGMENT,
    build_report,
)

GREEN_REBUILD_INTERVAL = 2
JOB_ID = "L14_T0p15_seed20261231"


def shakedown_job(executable):
    return {
        "id": JOB_ID,
        "lx": 14,
        "ly": 14,
        "T": 0.15,
        "dtau": 0.1,
        "U": 5.0,
        "mu": EXPECTED_MU,
        "seed": EXPECTED_SEED,
        "warmup": EXPECTED_WARMUP,
        "sweeps_per_segment": SWEEPS_PER_SEGMENT,
        "segments": EXPECTED_SEGMENTS,
        "measure_every": 1,
        "green_rebuild_interval": GREEN_REBUILD_INTERVAL,
        "checkpoint_every": SWEEPS_PER_SEGMENT,
    }


class Shakedown:
    def __init__(self, executable, output_dir, protocol, calibration_state, resume=False):
        self.executable = executable.resolve()
        self.output_dir = output_dir.resolve()
        self.protocol = protocol.resolve()
        self.calibration_state_path = calibration_state.resolve()
        self.root = Path(__file__).resolve().parents[1]
        self.resume = resume
        with self.calibration_state_path.open(encoding="utf-8") as stream:
            calibration = json.load(stream)
        if not calibration.get("shakedown_authorized"):
            raise ValueError("calibration has not authorized shakedown")
        if calibration.get("selected_mu") != EXPECTED_MU:
            raise ValueError("validated mu differs from the shakedown protocol")
        self.state_path = self.output_dir / "shakedown_state.json"
        self.monitor_path = self.output_dir / "shakedown_monitor.jsonl"
        self.plan_path = self.output_dir / "shakedown_plan.json"
        self.analysis_path = self.output_dir / "shakedown_analysis.json"
        self.protocol_copy = self.output_dir / "SHAKEDOWN_PROTOCOL.md"
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.root, text=True
        ).strip()
        expected = {
            "protocol": str(self.protocol),
            "executable": str(self.executable),
            "executable_sha256": sha256(self.executable),
            "calibration_state": str(self.calibration_state_path),
            "calibration_state_sha256": sha256(self.calibration_state_path),
            "mu": EXPECTED_MU,
            "seed": EXPECTED_SEED,
            "warmup": EXPECTED_WARMUP,
            "green_rebuild_interval": GREEN_REBUILD_INTERVAL,
        }
        if resume:
            for path in (self.state_path, self.monitor_path, self.plan_path, self.protocol_copy):
                if not path.is_file():
                    raise ValueError(f"resume state is missing {path}")
            if self.analysis_path.exists():
                raise FileExistsError(f"refusing to overwrite {self.analysis_path}")
            if self.protocol_copy.read_bytes() != self.protocol.read_bytes():
                raise ValueError("resume protocol bytes changed")
            self.state = read_json(self.state_path)
            for key, value in expected.items():
                if self.state.get(key) != value:
                    raise ValueError(f"resume state {key} mismatch")
            if self.state.get("outcome") in {"valid", "invalid"}:
                raise ValueError("shakedown already has a gate outcome")
        else:
            for path in (
                self.state_path,
                self.monitor_path,
                self.plan_path,
                self.analysis_path,
                self.protocol_copy,
            ):
                if path.exists():
                    raise FileExistsError(f"refusing to overwrite {path}")
            self.state = {
                **expected,
                "source_commit": source_commit,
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

    @staticmethod
    def select_successful_attempts(runner):
        runner.scan_attempts()
        attempts = []
        for segment in range(1, EXPECTED_SEGMENTS + 1):
            segment_dir = (
                runner.jobs_path / JOB_ID / f"segment_{segment:04d}"
            )
            numbers = runner.numbered_directories(
                segment_dir, ATTEMPT_PATTERN, "attempt"
            )
            if not numbers:
                raise ValueError(f"segment {segment} has no attempts")
            successes = []
            for number in numbers:
                attempt = segment_dir / f"attempt_{number:04d}"
                result_path = attempt / "result.json"
                if not result_path.exists():
                    continue
                result = read_json(result_path)
                if result.get("status") == "success":
                    successes.append(attempt)
            if len(successes) != 1 or successes[0] != segment_dir / f"attempt_{numbers[-1]:04d}":
                raise ValueError(f"segment {segment} lacks one latest successful attempt")
            attempts.append(successes[0])
        return attempts

    def execute(self):
        with termination_signal_handler():
            self._execute_impl()

    def _execute_impl(self):
        runner_root = self.output_dir / "runner"
        self.state["runner_root"] = str(runner_root)
        stage = "runner"
        try:
            if self.resume:
                self.monitor("shakedown_resume", green_rebuild_interval=GREEN_REBUILD_INTERVAL)
            else:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.protocol, self.protocol_copy)
                write_new_json(self.state_path, self.state)
                write_new_json(
                    self.plan_path,
                    {"executable": str(self.executable), "jobs": [shakedown_job(self.executable)]},
                )
                self.monitor("shakedown_start", green_rebuild_interval=GREEN_REBUILD_INTERVAL)
            runner = ParallelRunner(self.plan_path, runner_root, 1, resume=self.resume)
            runner_state = runner.execute()
            runner_state_path = runner_root / "state.json"
            self.state["runner_state"] = str(runner_state_path)
            if runner_state_path.exists():
                self.state["runner_state_sha256"] = sha256(runner_state_path)
            if runner_state["status"] != "completed":
                self.state["outcome"] = runner_state["status"]
                self.save_state()
                self.monitor("shakedown_driver_error", outcome=runner_state["status"])
                raise RuntimeError(f"upgraded shakedown stopped: {runner_state['status']}")

            stage = "analysis"
            attempts = self.select_successful_attempts(runner)
            report = build_report(
                [attempt / "measurements.jsonl" for attempt in attempts],
                green_rebuild_interval=GREEN_REBUILD_INTERVAL,
            )
            write_new_json(self.analysis_path, report)
            self.state["segments"] = []
            for segment, attempt in enumerate(attempts, start=1):
                self.state["segments"].append({
                    "segment": segment,
                    "attempt": str(attempt),
                    "jsonl_sha256": sha256(attempt / "measurements.jsonl"),
                    "log_sha256": sha256(attempt / "driver.log"),
                    "checkpoint_sha256": sha256(attempt / "checkpoint.chk"),
                })
            self.state["analysis"] = str(self.analysis_path)
            self.state["analysis_sha256"] = sha256(self.analysis_path)
            self.state["outcome"] = "valid" if report["valid"] else "invalid"
            self.state["production_sizing_authorized"] = report["valid"]
            self.save_state()
            self.monitor("shakedown_gate", outcome=self.state["outcome"], gates=report["gates"])
            print(json.dumps({
                "outcome": self.state["outcome"],
                "production_sizing_authorized": report["valid"],
                "gates": report["gates"],
            }, sort_keys=True))
        except (Exception, KeyboardInterrupt, TerminationSignal) as error:
            if self.state.get("outcome") == "running":
                if isinstance(error, (KeyboardInterrupt, TerminationSignal)):
                    self.state["outcome"] = "interrupted"
                else:
                    self.state["outcome"] = f"{stage}_error"
            self.state["error"] = str(error)
            self.save_state()
            self.monitor("shakedown_error", outcome=self.state["outcome"], error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--calibration-state", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    shakedown = Shakedown(
        args.executable, args.output_dir, args.protocol, args.calibration_state, args.resume
    )
    shakedown.execute()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"shakedown stopped: {error}", file=sys.stderr)
        raise
