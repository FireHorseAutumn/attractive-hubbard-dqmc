#!/usr/bin/env python3

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import dqmc_parallel
import run_shakedown


FAKE_DRIVER = r'''#!/usr/bin/env python3
import argparse
import fcntl
import json
import os
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--lx", type=int)
parser.add_argument("--ly", type=int)
parser.add_argument("--T", type=float)
parser.add_argument("--beta", type=float)
parser.add_argument("--dtau", type=float)
parser.add_argument("--U", type=float)
parser.add_argument("--mu", type=float)
parser.add_argument("--seed", type=int)
parser.add_argument("--warmup", type=int, required=True)
parser.add_argument("--sweeps", type=int, required=True)
parser.add_argument("--measure-every", type=int, required=True)
parser.add_argument("--green-rebuild-interval", type=int)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--checkpoint-every", type=int, required=True)
parser.add_argument("--resume")
parser.add_argument("--out", required=True)
args = parser.parse_args()

if args.resume:
    previous_path = Path(args.resume)
    previous_bytes = previous_path.read_bytes()
    previous = json.loads(previous_bytes)
    base = previous["base"]
    start_sweep = previous["sweep"]
else:
    previous_path = None
    previous_bytes = None
    beta = args.beta if args.beta is not None else 1.0 / args.T
    slices = int(beta / args.dtau + 0.5)
    base = {
        "lx": args.lx,
        "ly": args.ly,
        "slices": slices,
        "dtau": args.dtau,
        "beta": slices * args.dtau,
        "U": args.U,
        "mu": args.mu,
        "seed": args.seed,
        "green_rebuild_interval": args.green_rebuild_interval,
        "recompute_after_sweep": 1,
    }
    start_sweep = 0

segment = start_sweep // args.sweeps + 1
seed = base["seed"]
control_path = Path(__file__).with_name("control.json")
control = json.loads(control_path.read_text(encoding="utf-8"))
state_path = Path(__file__).with_name("process_state.json")
lock_path = Path(__file__).with_name("process.lock")


def update_state(start):
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
        else:
            state = {"active": 0, "max_active": 0, "calls": 0, "events": []}
        if start:
            state["active"] += 1
            state["calls"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
            kind = "start"
        else:
            state["active"] -= 1
            kind = "end"
        state["events"].append({
            "kind": kind,
            "seed": seed,
            "segment": segment,
            "time": time.monotonic(),
        })
        state_path.write_text(json.dumps(state), encoding="utf-8")
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def active_count():
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
        state = json.loads(state_path.read_text(encoding="utf-8"))
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return state["active"]


def save_checkpoint(end_sweep):
    Path(args.checkpoint).write_text(
        json.dumps({"base": base, "sweep": end_sweep}), encoding="utf-8"
    )


update_state(True)
try:
    if control.get("check_exclusive"):
        try:
            descriptor = os.open(args.out, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
            raise RuntimeError("output JSONL was not precreated exclusively")

    barrier = control.get("barrier", 0)
    deadline = time.monotonic() + 8.0
    while barrier and active_count() < barrier and time.monotonic() < deadline:
        time.sleep(0.02)
    time.sleep(control.get("delays", {}).get(str(seed), control.get("delay", 0.0)))
    if control.get("fail_seed") == seed:
        raise SystemExit(7)

    header = dict(base)
    header.update({"warmup": args.warmup, "start_sweep": start_sweep})
    mode = control.get("modes", {}).get(str(seed))
    if mode == "wrong_header":
        header["seed"] += 1
    rows = []
    for sweep in range(start_sweep + 1, start_sweep + args.sweeps + 1):
        rows.append({
            "sweep": sweep,
            "density": 0.5,
            "energy": -1.0,
            "double_occupancy": 0.25,
            "pair_structure": 1.0,
            "minus_kinetic_x": 0.8,
            "lambda_T_qy1": 0.4,
            "lambda_L_qx1": 0.8,
        })
    if mode == "wrong_sweeps":
        rows[0]["sweep"] += 1
    if mode == "nonfinite":
        rows[0]["density"] = float("inf")

    with Path(args.out).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"header": header}) + "\n")
        stream.flush()
        if segment == control.get("interrupt_segment"):
            time.sleep(30.0)
        if mode == "malformed":
            stream.write('{"header":' + "\n")
            save_checkpoint(start_sweep + args.sweeps)
            raise SystemExit(0)
        if mode == "truncated":
            stream.write(json.dumps(rows[0]))
            save_checkpoint(start_sweep + args.sweeps)
            raise SystemExit(0)
        for row in rows:
            stream.write(json.dumps(row) + "\n")
        if mode != "missing_summary":
            summary = {"measurements": len(rows)}
            for channel in (
                "density",
                "minus_kinetic_x",
                "lambda_T_qy1",
                "lambda_L_qx1",
            ):
                values = [row[channel] for row in rows]
                summary[channel] = {
                    "mean": sum(values) / len(values),
                    "stderr_naive": 0.0,
                    "stderr_binned": 0.0,
                    "bin_size": 1,
                }
            if mode == "wrong_summary":
                summary["density"]["mean"] += 1.0
            stream.write(json.dumps({"summary": summary}) + "\n")
        if mode != "missing_numerics":
            numerics = {
                "green_rebuilds": args.sweeps,
                "green_drift_finite": 1,
                "max_green_frobenius_drift": 0.0,
                "max_green_frobenius_drift_per_site": 0.0,
                "max_green_diagonal_drift": 0.0,
            }
            stream.write(json.dumps({"numerics": numerics}) + "\n")
    save_checkpoint(start_sweep + args.sweeps)
    if control.get("change_executable"):
        with Path(__file__).open("a", encoding="utf-8") as stream:
            stream.write("\n# changed during attempt\n")
    if previous_path is not None and previous_path.read_bytes() != previous_bytes:
        raise RuntimeError("fake driver modified its input checkpoint")
finally:
    update_state(False)
'''


class ParallelRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.executable = self.base / "fake dqmc.py"
        self.executable.write_text(FAKE_DRIVER, encoding="utf-8")
        self.executable.chmod(0o755)
        self.control_path = self.base / "control.json"
        self.control({})
        self.plan_path = self.base / "plan.json"
        self.output = self.base / "output"

    def control(self, value):
        self.control_path.write_text(json.dumps(value), encoding="utf-8")

    @staticmethod
    def job(identifier="job", seed=101, segments=1, sweeps=3, **changes):
        value = {
            "id": identifier,
            "lx": 2,
            "ly": 2,
            "beta": 2.0,
            "dtau": 0.2,
            "U": 4.0,
            "mu": 0.25,
            "seed": seed,
            "warmup": 2,
            "sweeps_per_segment": sweeps,
            "segments": segments,
            "measure_every": 1,
            "green_rebuild_interval": 1,
            "checkpoint_every": 2,
        }
        value.update(changes)
        return value

    def write_plan(self, jobs, path=None):
        path = path or self.plan_path
        path.write_text(
            json.dumps({"executable": str(self.executable), "jobs": jobs}, indent=2),
            encoding="utf-8",
        )
        return path

    def run_plan(self, output=None, max_jobs=1, resume=False):
        output = output or self.output
        return dqmc_parallel.ParallelRunner(
            self.plan_path, output, max_jobs, resume=resume
        ).execute()

    def attempt(self, job="job", segment=1, attempt=1, output=None):
        output = output or self.output
        return (
            output
            / "jobs"
            / job
            / f"segment_{segment:04d}"
            / f"attempt_{attempt:04d}"
        )

    def process_state(self):
        return json.loads((self.base / "process_state.json").read_text(encoding="utf-8"))

    def test_plan_rejects_duplicate_unsafe_and_malformed_jobs(self):
        with self.assertRaisesRegex(ValueError, "duplicate job id"):
            dqmc_parallel.validate_plan({
                "executable": "fake",
                "jobs": [self.job(), self.job(seed=102)],
            })
        with self.assertRaisesRegex(ValueError, "unsafe id"):
            dqmc_parallel.validate_plan({
                "executable": "fake",
                "jobs": [self.job(identifier="../escape")],
            })
        with self.assertRaisesRegex(ValueError, "measure_every"):
            dqmc_parallel.validate_plan({
                "executable": "fake",
                "jobs": [self.job(measure_every=2)],
            })
        with self.assertRaisesRegex(ValueError, "unknown fields"):
            dqmc_parallel.validate_plan({
                "executable": "fake",
                "jobs": [self.job(density=0.5)],
            })
        both_temperatures = self.job()
        both_temperatures["T"] = 0.5
        with self.assertRaisesRegex(ValueError, "exactly one"):
            dqmc_parallel.validate_plan({
                "executable": "fake",
                "jobs": [both_temperatures],
            })
        with self.assertRaisesRegex(ValueError, "positive integer"):
            dqmc_parallel.ParallelRunner(self.plan_path, self.output, 0)

    def test_controller_lock_excludes_another_fresh_controller(self):
        self.write_plan([self.job()])
        self.output.mkdir()
        with (self.output / dqmc_parallel.LOCK_NAME).open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError, "another controller"):
                self.run_plan()
            self.assertFalse((self.output / "plan.json").exists())

    def test_hard_concurrency_bound_has_actual_overlap(self):
        self.control({"barrier": 2, "delay": 0.1})
        self.write_plan([
            self.job("one", 101),
            self.job("two", 102),
            self.job("three", 103),
        ])
        state = self.run_plan(max_jobs=2)
        self.assertEqual(state["status"], "completed")
        process = self.process_state()
        self.assertEqual(process["calls"], 3)
        self.assertEqual(process["max_active"], 2)
        self.assertEqual(process["active"], 0)

    def test_segments_are_serial_and_resume_the_previous_checkpoint(self):
        self.control({"check_exclusive": True})
        self.write_plan([self.job(segments=3, sweeps=2)])
        state = self.run_plan()
        self.assertEqual(state["status"], "completed")
        process = self.process_state()
        starts = {
            event["segment"]: event["time"]
            for event in process["events"]
            if event["kind"] == "start"
        }
        ends = {
            event["segment"]: event["time"]
            for event in process["events"]
            if event["kind"] == "end"
        }
        self.assertEqual(set(starts), {1, 2, 3})
        for segment in (2, 3):
            self.assertGreaterEqual(starts[segment], ends[segment - 1])
            started = json.loads(
                (self.attempt(segment=segment) / "started.json").read_text(
                    encoding="utf-8"
                )
            )
            previous = self.attempt(segment=segment - 1) / "checkpoint.chk"
            self.assertEqual(started["argv"][-2:], ["--resume", str(previous)])
            self.assertNotIn("--green-rebuild-interval", started["argv"])
            self.assertEqual(
                started["input_checkpoint"]["sha256"],
                dqmc_parallel.sha256(previous),
            )
        result = json.loads(
            (self.attempt(segment=3) / "result.json").read_text(encoding="utf-8")
        )
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(
            result["plan_sha256"], hashlib.sha256(self.plan_path.read_bytes()).hexdigest()
        )
        for description in result["artifacts"].values():
            self.assertEqual(description["size"], Path(description["path"]).stat().st_size)
            self.assertEqual(
                description["sha256"], dqmc_parallel.sha256(description["path"])
            )

    def test_fresh_run_refuses_and_preserves_existing_state(self):
        self.write_plan([self.job()])
        self.output.mkdir()
        sentinel = self.output / "sentinel"
        sentinel.write_bytes(b"keep me")
        with self.assertRaises(FileExistsError):
            self.run_plan()
        self.assertEqual(sentinel.read_bytes(), b"keep me")
        self.assertFalse((self.base / "process_state.json").exists())

    def test_completed_plan_resume_launches_nothing_and_preserves_attempts(self):
        self.write_plan([self.job(segments=2, sweeps=2)])
        self.assertEqual(self.run_plan()["status"], "completed")
        calls = self.process_state()["calls"]
        paths = [
            path
            for path in (self.output / "jobs").rglob("*")
            if path.is_file()
        ]
        before = {path: path.read_bytes() for path in paths}
        resumed = self.run_plan(resume=True)
        self.assertEqual(resumed["status"], "completed")
        self.assertEqual(self.process_state()["calls"], calls)
        self.assertEqual({path: path.read_bytes() for path in paths}, before)

    def test_interrupted_segment_recovers_in_a_fresh_attempt(self):
        self.control({"interrupt_segment": 2})
        self.write_plan([self.job(segments=2, sweeps=2)])
        command = [
            sys.executable,
            str(ROOT / "analysis" / "dqmc_parallel.py"),
            "--plan",
            str(self.plan_path),
            "--output-root",
            str(self.output),
            "--max-jobs",
            "1",
        ]
        controller = subprocess.Popen(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        partial = self.attempt(segment=2) / "measurements.jsonl"
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if partial.exists() and '"header"' in partial.read_text(encoding="utf-8"):
                    break
                if controller.poll() is not None:
                    self.fail(
                        "controller exited before interruption: "
                        + controller.communicate()[1]
                    )
                time.sleep(0.05)
            else:
                self.fail("timed out waiting for the second segment")
            os.killpg(controller.pid, signal.SIGINT)
            _, stderr = controller.communicate(timeout=15)
        finally:
            if controller.poll() is None:
                os.killpg(controller.pid, signal.SIGKILL)
                controller.communicate()
        self.assertEqual(controller.returncode, 130, stderr)
        first = self.attempt(segment=2, attempt=1)
        interrupted = json.loads((first / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(interrupted["status"], "interrupted")
        partial_before = (first / "measurements.jsonl").read_bytes()
        self.assertIn(b'"header"', partial_before)

        self.control({})
        resumed = self.run_plan(resume=True)
        self.assertEqual(resumed["status"], "completed")
        second = self.attempt(segment=2, attempt=2)
        self.assertEqual(
            json.loads((second / "result.json").read_text(encoding="utf-8"))["status"],
            "success",
        )
        self.assertEqual((first / "measurements.jsonl").read_bytes(), partial_before)
        self.assertTrue((second / "checkpoint.chk").is_file())

    def test_resume_rejects_changed_plan(self):
        self.write_plan([self.job()])
        self.assertEqual(self.run_plan()["status"], "completed")
        plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        plan["jobs"][0]["mu"] = 0.5
        self.plan_path.write_text(json.dumps(plan), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "byte-identical plan"):
            self.run_plan(resume=True)

    def test_resume_rejects_changed_executable(self):
        self.write_plan([self.job()])
        self.assertEqual(self.run_plan()["status"], "completed")
        with self.executable.open("a", encoding="utf-8") as stream:
            stream.write("\n# changed\n")
        with self.assertRaisesRegex(ValueError, "executable bytes changed"):
            self.run_plan(resume=True)

    def test_resume_rejects_changed_checkpoint(self):
        self.write_plan([self.job()])
        self.assertEqual(self.run_plan()["status"], "completed")
        checkpoint = self.attempt() / "checkpoint.chk"
        original = checkpoint.read_bytes()
        checkpoint.write_bytes(original + b"changed")
        with self.assertRaisesRegex(ValueError, "artifacts or hashes changed"):
            self.run_plan(resume=True)

    def test_resume_rejects_duplicate_successes(self):
        self.write_plan([self.job()])
        self.assertEqual(self.run_plan()["status"], "completed")
        first = self.attempt(attempt=1)
        second = self.attempt(attempt=2)
        shutil.copytree(first, second)
        for name in ("started.json", "result.json"):
            path = second / name
            record = json.loads(path.read_text(encoding="utf-8"))
            record["attempt"] = 2
            record["argv"] = [
                value.replace("attempt_0001", "attempt_0002") for value in record["argv"]
            ]
            if name == "result.json":
                for description in record["artifacts"].values():
                    description["path"] = description["path"].replace(
                        "attempt_0001", "attempt_0002"
                    )
            path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicate successful attempts"):
            self.run_plan(resume=True)

    def test_invalid_streams_headers_and_sweeps_fail_the_segment(self):
        modes = (
            "malformed",
            "truncated",
            "wrong_header",
            "wrong_sweeps",
            "missing_summary",
            "missing_numerics",
            "nonfinite",
            "wrong_summary",
        )
        for mode in modes:
            with self.subTest(mode=mode):
                self.control({"modes": {"101": mode}})
                self.write_plan([self.job()])
                output = self.base / f"output_{mode}"
                state = self.run_plan(output=output)
                self.assertEqual(state["status"], "failed")
                result = json.loads(
                    (self.attempt(output=output) / "result.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(result["status"], "invalid")
                self.assertTrue(result["error"])

    def test_nonzero_failure_drains_active_and_prevents_queued_launches(self):
        self.control({"fail_seed": 101, "delays": {"102": 0.2}})
        self.write_plan([
            self.job("failed", 101),
            self.job("active", 102, segments=2),
            self.job("queued", 103),
        ])
        state = self.run_plan(max_jobs=2)
        self.assertEqual(state["status"], "failed")
        self.assertEqual(state["jobs"]["active"]["status"], "stopped")
        self.assertFalse(self.attempt(job="active", segment=2).exists())
        result = json.loads(
            (self.attempt(job="failed") / "result.json").read_text(encoding="utf-8")
        )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["returncode"], 7)
        self.assertTrue((self.attempt(job="active") / "result.json").is_file())
        self.assertFalse((self.output / "jobs" / "queued").exists())
        process = self.process_state()
        self.assertEqual(process["calls"], 2)
        self.assertEqual(process["active"], 0)

    def test_spawn_failure_prevents_queued_launches(self):
        self.write_plan([self.job("failed", 101), self.job("queued", 102)])
        runner = dqmc_parallel.ParallelRunner(self.plan_path, self.output, 1)
        with mock.patch.object(
            dqmc_parallel.subprocess, "Popen", side_effect=OSError("spawn refused")
        ):
            state = runner.execute()
        self.assertEqual(state["status"], "failed")
        result = json.loads(
            (self.attempt(job="failed") / "result.json").read_text(encoding="utf-8")
        )
        self.assertEqual(result["status"], "spawn_error")
        self.assertEqual(result["spawn_error"]["message"], "spawn refused")
        self.assertFalse((self.output / "jobs" / "queued").exists())

    def test_shell_metacharacters_in_paths_remain_literal(self):
        literal = self.base / "literal ; $(touch INJECTED) $HOME `touch INJECTED2` &"
        literal.mkdir()
        self.executable = literal / "fake ; $.py"
        self.executable.write_text(FAKE_DRIVER, encoding="utf-8")
        self.executable.chmod(0o755)
        self.control_path = literal / "control.json"
        self.control({})
        self.write_plan([self.job()])
        output = literal / "output ; $not_expanded &"
        state = self.run_plan(output=output)
        self.assertEqual(state["status"], "completed")
        started = json.loads(
            (self.attempt(output=output) / "started.json").read_text(encoding="utf-8")
        )
        self.assertIn(str(self.executable), started["argv"])
        self.assertTrue(any(str(output) in argument for argument in started["argv"]))
        self.assertFalse((self.base / "INJECTED").exists())
        self.assertFalse((self.base / "INJECTED2").exists())
        self.assertFalse((literal / "INJECTED").exists())
        self.assertFalse((literal / "INJECTED2").exists())


    def test_executable_change_during_attempt_is_invalid(self):
        self.control({"change_executable": True})
        self.write_plan([self.job()])
        state = self.run_plan()
        self.assertEqual(state["status"], "failed")
        result = json.loads(
            (self.attempt() / "result.json").read_text(encoding="utf-8")
        )
        self.assertEqual(result["status"], "invalid")
        self.assertIn("executable changed", result["error"])

    def test_controller_sigterm_terminates_children_and_recovers(self):
        self.control({"interrupt_segment": 2})
        self.write_plan([self.job(segments=2, sweeps=2)])
        output = self.base / "sigterm_output"
        command = [
            sys.executable,
            str(ROOT / "analysis" / "dqmc_parallel.py"),
            "--plan",
            str(self.plan_path),
            "--output-root",
            str(output),
            "--max-jobs",
            "1",
        ]
        controller = subprocess.Popen(
            command,
            cwd=ROOT,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        partial = self.attempt(segment=2, output=output) / "measurements.jsonl"
        try:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if partial.exists() and '"header"' in partial.read_text(encoding="utf-8"):
                    break
                if controller.poll() is not None:
                    self.fail(
                        "controller exited before SIGTERM: "
                        + controller.communicate()[1]
                    )
                time.sleep(0.05)
            else:
                self.fail("timed out waiting for the second segment")
            os.kill(controller.pid, signal.SIGTERM)
            _, stderr = controller.communicate(timeout=15)
        finally:
            if controller.poll() is None:
                os.killpg(controller.pid, signal.SIGKILL)
                controller.communicate()
        self.assertEqual(controller.returncode, 143, stderr)
        first = self.attempt(segment=2, output=output)
        interrupted = json.loads((first / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(interrupted["status"], "interrupted")
        partial_before = (first / "measurements.jsonl").read_bytes()

        self.control({})
        resumed = self.run_plan(output=output, resume=True)
        self.assertEqual(resumed["status"], "completed")
        second = self.attempt(segment=2, attempt=2, output=output)
        self.assertTrue((second / "result.json").is_file())
        self.assertEqual((first / "measurements.jsonl").read_bytes(), partial_before)

    def test_prelaunch_setup_partials_get_fresh_attempts(self):
        for kind in ("empty", "started", "started_jsonl"):
            with self.subTest(kind=kind):
                self.write_plan([self.job()])
                output = self.base / f"setup_{kind}"
                output.mkdir()
                runner = dqmc_parallel.ParallelRunner(self.plan_path, output, 1)
                with dqmc_parallel.ControllerLock(output):
                    runner.prepare_fresh()
                first = self.attempt(output=output)
                first.mkdir(parents=True)
                if kind in {"started", "started_jsonl"}:
                    (first / "started.json").write_text("{}\n", encoding="utf-8")
                if kind == "started_jsonl":
                    (first / "measurements.jsonl").write_bytes(b"")
                before = {
                    path.name: path.read_bytes()
                    for path in first.iterdir()
                }
                state = self.run_plan(output=output, resume=True)
                self.assertEqual(state["status"], "completed")
                second = self.attempt(attempt=2, output=output)
                self.assertTrue((second / "result.json").is_file())
                self.assertEqual(
                    {path.name: path.read_bytes() for path in first.iterdir()},
                    before,
                )

    def test_resume_preserves_known_state_temporary_file(self):
        self.write_plan([self.job()])
        self.assertEqual(self.run_plan()["status"], "completed")
        temporary = self.output / "state.json.tmp"
        temporary.write_bytes(b"interrupted state write\n")
        self.assertEqual(self.run_plan(resume=True)["status"], "completed")
        self.assertEqual(temporary.read_bytes(), b"interrupted state write\n")



    def test_shakedown_selects_latest_successful_recovery(self):
        self.write_plan([self.job(segments=10)])
        runner = dqmc_parallel.ParallelRunner(self.plan_path, self.output, 1)
        for segment in range(1, 11):
            for attempt in (1, 2):
                directory = (
                    runner.jobs_path
                    / run_shakedown.JOB_ID
                    / f"segment_{segment:04d}"
                    / f"attempt_{attempt:04d}"
                )
                directory.mkdir(parents=True)
                if attempt == 2:
                    (directory / "result.json").write_text(
                        json.dumps({"status": "success"}), encoding="utf-8"
                    )
        with mock.patch.object(runner, "scan_attempts", return_value={}):
            attempts = run_shakedown.Shakedown.select_successful_attempts(runner)
        self.assertEqual(len(attempts), 10)
        self.assertTrue(all(path.name == "attempt_0002" for path in attempts))

    def shakedown_adapter(self, output_name):
        protocol = self.base / f"{output_name}_protocol.md"
        protocol.write_text("test shakedown protocol\n", encoding="utf-8")
        calibration = self.base / f"{output_name}_calibration.json"
        calibration.write_text(
            json.dumps({
                "shakedown_authorized": True,
                "selected_mu": run_shakedown.EXPECTED_MU,
            }),
            encoding="utf-8",
        )
        return run_shakedown.Shakedown(
            self.executable,
            self.base / output_name,
            protocol,
            calibration,
        )

    def test_shakedown_resume_propagates_and_preserves_errors(self):
        adapter = self.shakedown_adapter("adapter")
        calls = []

        def fail_run(runner):
            calls.append(runner.resume)
            raise RuntimeError(f"injected failure {len(calls)}")

        with mock.patch.object(
            run_shakedown.ParallelRunner, "execute", autospec=True, side_effect=fail_run
        ):
            with self.assertRaisesRegex(RuntimeError, "injected failure 1"):
                adapter.execute()
            resumed = run_shakedown.Shakedown(
                adapter.executable,
                adapter.output_dir,
                adapter.protocol,
                adapter.calibration_state_path,
                resume=True,
            )
            with self.assertRaisesRegex(RuntimeError, "injected failure 2"):
                resumed.execute()
        self.assertEqual(calls, [False, True])
        state = json.loads(resumed.state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["outcome"], "runner_error")
        self.assertIn("injected failure 2", state["error"])
        monitor = resumed.monitor_path.read_text(encoding="utf-8")
        self.assertIn("shakedown_resume", monitor)
        self.assertIn("shakedown_error", monitor)

    def test_shakedown_analysis_error_is_persisted(self):
        adapter = self.shakedown_adapter("analysis_adapter")
        with (
            mock.patch.object(
                run_shakedown.ParallelRunner,
                "execute",
                return_value={"status": "completed"},
            ),
            mock.patch.object(
                run_shakedown.Shakedown,
                "select_successful_attempts",
                side_effect=ValueError("injected analysis failure"),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "injected analysis failure"):
                adapter.execute()
        state = json.loads(adapter.state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["outcome"], "analysis_error")
        self.assertIn("injected analysis failure", state["error"])
        self.assertIn("shakedown_error", adapter.monitor_path.read_text(encoding="utf-8"))


    def test_shakedown_sigterm_is_persisted(self):
        adapter = self.shakedown_adapter("signal_adapter")

        def terminate(runner):
            os.kill(os.getpid(), signal.SIGTERM)

        with mock.patch.object(
            run_shakedown.ParallelRunner, "execute", autospec=True, side_effect=terminate
        ):
            with self.assertRaises(run_shakedown.TerminationSignal):
                adapter.execute()
        state = json.loads(adapter.state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["outcome"], "interrupted")
        self.assertIn("shakedown_error", adapter.monitor_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
