#!/usr/bin/env python3
"""Run bounded independent fixed-mu DQMC jobs with immutable attempts."""

import argparse
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from dqmc_stats import read_run

SCHEMA_VERSION = 1
LOCK_NAME = ".controller.lock"
ARTIFACT_NAMES = ("driver.log", "measurements.jsonl", "checkpoint.chk")
PARTIAL_NAME = "checkpoint.chk.tmp"
SUMMARY_CHANNELS = (
    "density",
    "minus_kinetic_x",
    "lambda_T_qy1",
    "lambda_L_qx1",
)
INT_MAX = 2**31 - 1
UINT64_MAX = 2**64 - 1
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)
SEGMENT_PATTERN = re.compile(r"segment_([0-9]{4})", re.ASCII)
ATTEMPT_PATTERN = re.compile(r"attempt_([0-9]{4})", re.ASCII)


class TerminationSignal(BaseException):
    pass


@contextlib.contextmanager
def termination_signal_handler():
    previous = signal.getsignal(signal.SIGTERM)

    def raise_termination(signum, frame):
        raise TerminationSignal

    signal.signal(signal.SIGTERM, raise_termination)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_new_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def replace_json(path, value):
    temporary = path.with_suffix(
        path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp"
    )
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def reject_duplicate_keys(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key {key!r}")
        value[key] = item
    return value


def reject_json_constant(value):
    raise ValueError(f"invalid JSON numeric constant {value}")


def json_loads(text):
    return json.loads(
        text,
        object_pairs_hook=reject_duplicate_keys,
        parse_constant=reject_json_constant,
    )


def read_json(path):
    return json_loads(Path(path).read_bytes())


def artifact(path):
    path = Path(path)
    record = {"path": str(path), "present": False}
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        return record
    record["present"] = True
    record["size"] = metadata.st_size
    if not stat.S_ISREG(metadata.st_mode):
        record["error"] = "not a regular file"
        return record
    record["sha256"] = sha256(path)
    return record


def collect_artifacts(attempt_dir):
    records = {name: artifact(attempt_dir / name) for name in ARTIFACT_NAMES}
    for entry in sorted(attempt_dir.iterdir(), key=lambda path: path.name):
        if entry.name in {"started.json", "result.json"} or entry.name in records:
            continue
        records[entry.name] = artifact(entry)
    return records


def require_integer(value, name, minimum, maximum=INT_MAX):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} is outside [{minimum}, {maximum}]")
    return value


def require_float(value, name, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0.0):
        raise ValueError(f"{name} must be finite" + (" and positive" if positive else ""))
    return value


def beta_and_slices(job):
    try:
        beta = job["beta"] if "beta" in job else 1.0 / job["T"]
        scaled = beta / job["dtau"] + 0.5
        if not math.isfinite(beta) or not math.isfinite(scaled):
            raise ValueError("beta/dtau is not finite")
        slices = int(scaled)
    except OverflowError as error:
        raise ValueError("beta/dtau is outside the supported range") from error
    return slices * job["dtau"], slices


def summary_statistics(values):
    mean = sum(values) / len(values)

    def stderr(series):
        if len(series) < 2:
            return 0.0
        variance = sum((value - mean) ** 2 for value in series) / (len(series) - 1)
        return math.sqrt(variance / len(series))

    naive = stderr(values)
    binned = naive
    bin_size = 1
    level = list(values)
    while len(level) // 2 >= 8:
        level = [
            0.5 * (level[index] + level[index + 1])
            for index in range(0, len(level) - 1, 2)
        ]
        bin_size *= 2
        binned = stderr(level)
    return mean, naive, binned, bin_size


def validate_plan(plan):
    if not isinstance(plan, dict) or set(plan) != {"executable", "jobs"}:
        raise ValueError("plan must contain exactly executable and jobs")
    if not isinstance(plan["executable"], str) or not plan["executable"]:
        raise ValueError("executable must be a nonempty path")
    if "\0" in plan["executable"]:
        raise ValueError("executable contains a null byte")
    if not isinstance(plan["jobs"], list) or not plan["jobs"]:
        raise ValueError("jobs must be a nonempty list")

    required = {
        "id",
        "lx",
        "ly",
        "dtau",
        "U",
        "mu",
        "seed",
        "warmup",
        "sweeps_per_segment",
        "segments",
        "measure_every",
        "green_rebuild_interval",
    }
    optional = {"T", "beta", "checkpoint_every"}
    jobs = []
    identifiers = set()
    for index, original in enumerate(plan["jobs"], start=1):
        if not isinstance(original, dict):
            raise ValueError(f"job {index} must be an object")
        missing = required - set(original)
        unknown = set(original) - required - optional
        if missing or unknown:
            raise ValueError(
                f"job {index} has missing fields {sorted(missing)} "
                f"or unknown fields {sorted(unknown)}"
            )
        if ("T" in original) == ("beta" in original):
            raise ValueError(f"job {index} must supply exactly one of T or beta")
        job = dict(original)
        identifier = job["id"]
        if not isinstance(identifier, str) or not ID_PATTERN.fullmatch(identifier):
            raise ValueError(f"job {index} has an unsafe id")
        if identifier in identifiers:
            raise ValueError(f"duplicate job id {identifier!r}")
        identifiers.add(identifier)
        for name in ("lx", "ly", "sweeps_per_segment", "green_rebuild_interval"):
            require_integer(job[name], f"{identifier}.{name}", 1)
        require_integer(job["segments"], f"{identifier}.segments", 1, 9999)
        require_integer(job["warmup"], f"{identifier}.warmup", 0)
        require_integer(job["seed"], f"{identifier}.seed", 0, UINT64_MAX)
        require_integer(job["measure_every"], f"{identifier}.measure_every", 1, 1)
        job["checkpoint_every"] = require_integer(
            job.get("checkpoint_every", job["sweeps_per_segment"]),
            f"{identifier}.checkpoint_every",
            1,
        )
        for name in ("dtau", "U", "mu", "T", "beta"):
            if name in job:
                job[name] = require_float(job[name], f"{identifier}.{name}", name != "mu")
        if job["U"] <= 0.0:
            raise ValueError(f"{identifier}.U must be positive")
        if job["sweeps_per_segment"] * job["segments"] > UINT64_MAX:
            raise ValueError(f"{identifier} sweep tag exceeds uint64")
        _, slices = beta_and_slices(job)
        if not 1 <= slices <= INT_MAX:
            raise ValueError(f"{identifier} beta/dtau gives an invalid slice count")
        jobs.append(job)
    return jobs


class ControllerLock:
    def __init__(self, root):
        self.path = root / LOCK_NAME
        self.stream = None

    def __enter__(self):
        self.stream = self.path.open("a+b")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.stream.close()
            self.stream = None
            raise RuntimeError("another controller holds the output-root lock") from error
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()
        self.stream = None


class ParallelRunner:
    def __init__(self, plan_path, output_root, max_jobs, resume=False, source_root=None):
        if isinstance(max_jobs, bool) or not isinstance(max_jobs, int) or max_jobs <= 0:
            raise ValueError("max_jobs must be a positive integer")
        self.plan_path = Path(plan_path).resolve()
        self.output_root = Path(output_root).resolve()
        self.max_jobs = max_jobs
        self.resume = resume
        self.plan_bytes = self.plan_path.read_bytes()
        self.plan_hash = hashlib.sha256(self.plan_bytes).hexdigest()
        self.jobs = validate_plan(json_loads(self.plan_bytes))
        self.executable = Path(json_loads(self.plan_bytes)["executable"]).resolve()
        self.executable_hash = sha256(self.executable)
        self.source_root = (
            Path(source_root).resolve()
            if source_root is not None
            else Path(__file__).resolve().parents[1]
        )
        self.source_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=self.source_root,
            stdin=subprocess.DEVNULL,
            text=True,
        ).strip()
        self.plan_state_path = self.output_root / "plan.json"
        self.events_path = self.output_root / "events.jsonl"
        self.state_path = self.output_root / "state.json"
        self.jobs_path = self.output_root / "jobs"
        self.state = None
        self.active_lock = threading.Lock()
        self.active_processes = set()
        self.terminate_requested = threading.Event()
        self.failure_requested = threading.Event()

    def event(self, name, **fields):
        record = {"time_utc": utc_now(), "event": name, **fields}
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()

    def save_state(self):
        self.state["updated_utc"] = utc_now()
        replace_json(self.state_path, self.state)

    def initial_state(self, progress, status):
        return {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "created_utc": utc_now(),
            "updated_utc": utc_now(),
            "plan_sha256": self.plan_hash,
            "executable": str(self.executable),
            "executable_sha256": self.executable_hash,
            "source_commit": self.source_commit,
            "max_jobs": self.max_jobs,
            "jobs": {
                job["id"]: {
                    "completed_segments": progress[job["id"]]["completed_segments"],
                    "status": (
                        "completed"
                        if progress[job["id"]]["completed_segments"] == job["segments"]
                        else "pending"
                    ),
                    "error": None,
                }
                for job in self.jobs
            },
        }

    def prepare_fresh(self):
        existing = [path.name for path in self.output_root.iterdir() if path.name != LOCK_NAME]
        if existing:
            raise FileExistsError(f"refusing existing output-root state: {sorted(existing)}")
        with self.plan_state_path.open("xb") as stream:
            stream.write(self.plan_bytes)
        with self.events_path.open("xb"):
            pass
        self.jobs_path.mkdir()
        progress = {
            job["id"]: {"completed_segments": 0, "checkpoint": None} for job in self.jobs
        }
        self.state = self.initial_state(progress, "running")
        write_new_json(self.state_path, self.state)
        self.event("run_started", max_jobs=self.max_jobs, plan_sha256=self.plan_hash)
        return progress

    def prepare_resume(self):
        for path in (self.plan_state_path, self.events_path, self.state_path, self.jobs_path):
            if not path.exists():
                raise ValueError(f"resume state is missing {path}")
        if self.plan_state_path.read_bytes() != self.plan_bytes:
            raise ValueError("resume requires a byte-identical plan")
        stored = read_json(self.state_path)
        if stored.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported runner state schema")
        if stored.get("plan_sha256") != self.plan_hash:
            raise ValueError("stored plan hash does not match plan.json")
        if stored.get("executable") != str(self.executable):
            raise ValueError("resume executable path changed")
        if stored.get("executable_sha256") != self.executable_hash:
            raise ValueError("resume executable bytes changed")
        expected_root = {"plan.json", "events.jsonl", "state.json", "jobs", LOCK_NAME}
        actual_root = {path.name for path in self.output_root.iterdir()}
        temporary_state = {
            name
            for name in actual_root
            if name.startswith("state.json.") and name.endswith(".tmp")
        }
        if actual_root - expected_root - temporary_state:
            raise ValueError("ambiguous files in output root")
        progress = self.scan_attempts()
        complete = all(
            progress[job["id"]]["completed_segments"] == job["segments"]
            for job in self.jobs
        )
        if stored.get("status") == "completed" and not complete:
            raise ValueError("completed state has incomplete or invalid attempts")
        self.state = self.initial_state(progress, "completed" if complete else "running")
        self.state["created_utc"] = stored.get("created_utc", self.state["created_utc"])
        self.save_state()
        self.event(
            "resume_started",
            max_jobs=self.max_jobs,
            completed=complete,
            plan_sha256=self.plan_hash,
        )
        return progress

    @staticmethod
    def numbered_directories(parent, pattern, label):
        numbers = []
        for entry in parent.iterdir():
            match = pattern.fullmatch(entry.name)
            if match is None or not entry.is_dir() or entry.is_symlink():
                raise ValueError(f"ambiguous {label} entry {entry}")
            number = int(match.group(1))
            if number == 0:
                raise ValueError(f"invalid {label} directory {entry}")
            numbers.append(number)
        numbers.sort()
        if numbers != list(range(1, len(numbers) + 1)):
            raise ValueError(f"noncontiguous {label} directories in {parent}")
        return numbers

    def attempt_dir(self, job, segment, attempt):
        return (
            self.jobs_path
            / job["id"]
            / f"segment_{segment:04d}"
            / f"attempt_{attempt:04d}"
        )

    def expected_input(self, job, segment, previous_checkpoint):
        if segment == 1:
            if previous_checkpoint is not None:
                raise ValueError("segment one cannot have an input checkpoint")
            return None
        if previous_checkpoint is None:
            raise ValueError("resumed segment lacks its input checkpoint")
        expected = artifact(previous_checkpoint)
        if not expected["present"] or "sha256" not in expected or expected["size"] == 0:
            raise ValueError(f"invalid input checkpoint {previous_checkpoint}")
        return expected

    def validate_attempt_record(self, job, segment, attempt, previous_checkpoint):
        directory = self.attempt_dir(job, segment, attempt)
        started_path = directory / "started.json"
        result_path = directory / "result.json"
        started = read_json(started_path)
        result = read_json(result_path) if result_path.exists() else None
        expected_input = self.expected_input(job, segment, previous_checkpoint)
        expected_argv = self.build_argv(job, segment, directory, previous_checkpoint)
        common = {
            "schema_version": SCHEMA_VERSION,
            "job_id": job["id"],
            "segment": segment,
            "attempt": attempt,
            "argv": expected_argv,
            "cwd": str(self.source_root),
            "executable": str(self.executable),
            "executable_sha256": self.executable_hash,
            "plan_sha256": self.plan_hash,
            "input_checkpoint": expected_input,
        }
        if not isinstance(started, dict):
            raise ValueError(f"invalid started record in {directory}")
        for key, value in common.items():
            if started.get(key) != value:
                raise ValueError(f"started record {key} mismatch in {directory}")
        if not isinstance(started.get("source_commit"), str) or not started["source_commit"]:
            raise ValueError(f"missing source commit in {started_path}")
        if not isinstance(started.get("started_utc"), str):
            raise ValueError(f"missing start timestamp in {started_path}")
        if result is None:
            return None
        if not isinstance(result, dict) or result.get("status") not in {
            "success",
            "failed",
            "spawn_error",
            "interrupted",
            "invalid",
        }:
            raise ValueError(f"invalid result record in {directory}")
        for key, value in {**common, "source_commit": started["source_commit"]}.items():
            if result.get(key) != value:
                raise ValueError(f"result record {key} mismatch in {directory}")
        if result.get("started_utc") != started.get("started_utc"):
            raise ValueError(f"attempt timestamp mismatch in {directory}")
        if not isinstance(result.get("finished_utc"), str):
            raise ValueError(f"missing finish timestamp in {result_path}")
        if result.get("status") == "spawn_error":
            if not isinstance(result.get("spawn_error"), dict):
                raise ValueError(f"missing spawn error in {result_path}")
        elif isinstance(result.get("returncode"), bool) or not isinstance(
            result.get("returncode"), int
        ):
            raise ValueError(f"missing return code in {result_path}")
        actual_artifacts = collect_artifacts(directory)
        if result.get("artifacts") != actual_artifacts:
            raise ValueError(f"attempt artifacts or hashes changed in {directory}")
        if result["status"] == "success":
            if result.get("returncode") != 0 or result.get("spawn_error") is not None:
                raise ValueError(f"successful attempt has a launch error in {directory}")
            self.validate_segment_output(job, segment, directory)
        return result

    def scan_attempts(self):
        expected_jobs = {job["id"] for job in self.jobs}
        actual_jobs = {entry.name for entry in self.jobs_path.iterdir()}
        if actual_jobs - expected_jobs:
            raise ValueError("ambiguous unknown job directory")
        progress = {}
        for job in self.jobs:
            job_dir = self.jobs_path / job["id"]
            completed = 0
            previous_checkpoint = None
            if not job_dir.exists():
                progress[job["id"]] = {
                    "completed_segments": 0,
                    "checkpoint": None,
                }
                continue
            if not job_dir.is_dir() or job_dir.is_symlink():
                raise ValueError(f"invalid job directory {job_dir}")
            segments = self.numbered_directories(job_dir, SEGMENT_PATTERN, "segment")
            for segment in segments:
                if segment > job["segments"] or segment != completed + 1:
                    raise ValueError(f"ambiguous segment ordering for {job['id']}")
                segment_dir = job_dir / f"segment_{segment:04d}"
                attempts = self.numbered_directories(segment_dir, ATTEMPT_PATTERN, "attempt")
                successes = []
                for attempt in attempts:
                    directory = self.attempt_dir(job, segment, attempt)
                    allowed = {
                        "started.json",
                        "result.json",
                        PARTIAL_NAME,
                        *ARTIFACT_NAMES,
                    }
                    if {entry.name for entry in directory.iterdir()} - allowed:
                        raise ValueError(f"ambiguous attempt artifacts in {directory}")
                    started_present = (directory / "started.json").is_file()
                    log_present = (directory / "driver.log").is_file()
                    jsonl_present = (directory / "measurements.jsonl").is_file()
                    if not (started_present and log_present and jsonl_present):
                        if (
                            (directory / "result.json").exists()
                            or (not started_present and (log_present or jsonl_present))
                            or (log_present and not jsonl_present)
                        ):
                            raise ValueError(f"ambiguous attempt setup in {directory}")
                        continue
                    result = self.validate_attempt_record(
                        job, segment, attempt, previous_checkpoint
                    )
                    if result is not None and result["status"] == "success":
                        successes.append(attempt)
                if len(successes) > 1:
                    raise ValueError(f"duplicate successful attempts for {job['id']} segment {segment}")
                if successes:
                    if successes[0] != attempts[-1]:
                        raise ValueError(f"attempts exist after a success in {segment_dir}")
                    completed = segment
                    previous_checkpoint = segment_dir / f"attempt_{successes[0]:04d}" / "checkpoint.chk"
                elif segment != completed + 1 or attempts and segment < segments[-1]:
                    raise ValueError(f"unfinished segment has later segments in {job_dir}")
            progress[job["id"]] = {
                "completed_segments": completed,
                "checkpoint": previous_checkpoint,
            }
        return progress

    def build_argv(self, job, segment, directory, previous_checkpoint):
        argv = [
            "/usr/bin/time",
            "-v",
            str(self.executable),
            "--sweeps",
            str(job["sweeps_per_segment"]),
            "--warmup",
            str(job["warmup"]),
            "--measure-every",
            "1",
            "--checkpoint",
            str(directory / "checkpoint.chk"),
            "--checkpoint-every",
            str(job["checkpoint_every"]),
            "--out",
            str(directory / "measurements.jsonl"),
        ]
        if segment == 1:
            temperature = ["--beta", repr(job["beta"])] if "beta" in job else ["--T", repr(job["T"])]
            argv.extend([
                "--lx",
                str(job["lx"]),
                "--ly",
                str(job["ly"]),
                *temperature,
                "--dtau",
                repr(job["dtau"]),
                "--U",
                repr(job["U"]),
                "--mu",
                repr(job["mu"]),
                "--seed",
                str(job["seed"]),
                "--green-rebuild-interval",
                str(job["green_rebuild_interval"]),
            ])
        else:
            argv.extend(["--resume", str(previous_checkpoint)])
        return argv

    def register_process(self, process):
        with self.active_lock:
            self.active_processes.add(process)
            terminate = self.terminate_requested.is_set()
        if terminate:
            self.signal_group(process, signal.SIGTERM)

    def unregister_process(self, process):
        with self.active_lock:
            self.active_processes.discard(process)

    @staticmethod
    def signal_group(process, sig):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass

    def terminate_active(self):
        self.terminate_requested.set()
        with self.active_lock:
            processes = list(self.active_processes)
        for process in processes:
            self.signal_group(process, signal.SIGTERM)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if all(process.poll() is not None for process in processes):
                break
            time.sleep(0.05)
        with self.active_lock:
            processes = list(set(processes) | self.active_processes)
        for process in processes:
            if process.poll() is None:
                self.signal_group(process, signal.SIGKILL)
        for process in processes:
            process.wait()

    def validate_segment_output(self, job, segment, directory):
        allowed = {
            "started.json",
            "result.json",
            "driver.log",
            "measurements.jsonl",
            "checkpoint.chk",
        }
        if {entry.name for entry in directory.iterdir()} - allowed:
            raise ValueError(f"unexpected or partial artifacts in {directory}")
        for name in ARTIFACT_NAMES:
            description = artifact(directory / name)
            if not description["present"] or "sha256" not in description:
                raise ValueError(f"missing regular artifact {directory / name}")
        checkpoint = artifact(directory / "checkpoint.chk")
        if checkpoint["size"] == 0:
            raise ValueError(f"empty final checkpoint in {directory}")

        jsonl_path = directory / "measurements.jsonl"
        kinds = []
        with jsonl_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.endswith("\n"):
                    raise ValueError(f"{jsonl_path}:{line_number}: truncated final record")
                if not line.strip():
                    raise ValueError(f"{jsonl_path}:{line_number}: blank record")
                record = json_loads(line)
                if set(record) == {"header"}:
                    kinds.append("header")
                elif set(record) == {"summary"}:
                    kinds.append("summary")
                elif set(record) == {"numerics"}:
                    kinds.append("numerics")
                else:
                    kinds.append("measurement")
        sweeps = job["sweeps_per_segment"]
        expected_kinds = ["header", *(["measurement"] * sweeps), "summary", "numerics"]
        if kinds != expected_kinds:
            raise ValueError(f"{jsonl_path}: incorrect record sequence or counts")
        run = read_run(jsonl_path)
        if any(len(run[name]) != 1 for name in ("headers", "summaries", "numerics")):
            raise ValueError(f"{jsonl_path}: expected one header, summary, and numerics")

        expected_beta, slices = beta_and_slices(job)
        expected_header = {
            "lx": job["lx"],
            "ly": job["ly"],
            "slices": slices,
            "dtau": job["dtau"],
            "beta": expected_beta,
            "U": job["U"],
            "mu": job["mu"],
            "seed": job["seed"],
            "green_rebuild_interval": job["green_rebuild_interval"],
            "recompute_after_sweep": 1,
            "warmup": job["warmup"],
            "start_sweep": (segment - 1) * sweeps,
        }
        header = run["headers"][0]
        if not isinstance(header, dict) or set(header) != set(expected_header):
            raise ValueError(f"{jsonl_path}: incorrect header fields")
        for name, expected in expected_header.items():
            actual = header[name]
            if name in {"dtau", "beta", "U", "mu"}:
                if isinstance(actual, bool) or not isinstance(actual, (int, float)):
                    raise ValueError(f"{jsonl_path}: nonnumeric header {name}")
                rendered = float(format(expected, ".6g"))
                if not math.isfinite(actual) or actual not in (expected, rendered):
                    raise ValueError(f"{jsonl_path}: header {name} mismatch")
            elif isinstance(actual, bool) or not isinstance(actual, int) or actual != expected:
                raise ValueError(f"{jsonl_path}: header {name} mismatch")

        start_sweep = expected_header["start_sweep"]
        expected_sweeps = list(range(start_sweep + 1, start_sweep + sweeps + 1))
        rows = run["measurements"]
        if [row["sweep"] for row in rows] != expected_sweeps:
            raise ValueError(f"{jsonl_path}: incorrect sweep sequence")
        for row in rows:
            if not 0.0 <= row["density"] <= 2.0:
                raise ValueError(f"{jsonl_path}: density outside [0, 2]")
            if not 0.0 <= row["double_occupancy"] <= 1.0:
                raise ValueError(f"{jsonl_path}: double occupancy outside [0, 1]")
            derived = (
                (row["minus_kinetic_x"] - row["lambda_T_qy1"]) / 4.0,
                row["lambda_L_qx1"] - row["minus_kinetic_x"],
            )
            if not all(math.isfinite(value) for value in derived):
                raise ValueError(f"{jsonl_path}: nonfinite derived measurement")

        summary = run["summaries"][0]
        if not isinstance(summary, dict) or set(summary) != {"measurements", *SUMMARY_CHANNELS}:
            raise ValueError(f"{jsonl_path}: incorrect summary fields")
        if (
            isinstance(summary["measurements"], bool)
            or not isinstance(summary["measurements"], int)
            or summary["measurements"] != sweeps
        ):
            raise ValueError(f"{jsonl_path}: incorrect summary measurement count")
        for channel in SUMMARY_CHANNELS:
            statistics = summary[channel]
            if not isinstance(statistics, dict) or set(statistics) != {
                "mean",
                "stderr_naive",
                "stderr_binned",
                "bin_size",
            }:
                raise ValueError(f"{jsonl_path}: incorrect {channel} summary")
            for name in ("mean", "stderr_naive", "stderr_binned"):
                value = statistics[name]
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or (name != "mean" and value < 0.0)
                ):
                    raise ValueError(f"{jsonl_path}: invalid {channel} {name}")
            if (
                isinstance(statistics["bin_size"], bool)
                or not isinstance(statistics["bin_size"], int)
                or statistics["bin_size"] < 1
            ):
                raise ValueError(f"{jsonl_path}: invalid {channel} bin size")
            expected = summary_statistics([row[channel] for row in rows])
            for name, expected_value in zip(
                ("mean", "stderr_naive", "stderr_binned", "bin_size"), expected
            ):
                tolerance = max(2e-6, 2e-5 * abs(expected_value))
                if abs(statistics[name] - expected_value) > tolerance + 1e-12:
                    raise ValueError(
                        f"{jsonl_path}: incorrect {channel} {name}: "
                        f"actual={statistics[name]} expected={expected_value}"
                    )

    def run_attempt(self, job, segment, attempt, previous_checkpoint):
        directory = self.attempt_dir(job, segment, attempt)
        if sha256(self.executable) != self.executable_hash:
            raise ValueError("executable changed during the run")
        directory.mkdir()
        input_checkpoint = self.expected_input(job, segment, previous_checkpoint)
        argv = self.build_argv(job, segment, directory, previous_checkpoint)
        started = {
            "schema_version": SCHEMA_VERSION,
            "job_id": job["id"],
            "segment": segment,
            "attempt": attempt,
            "argv": argv,
            "cwd": str(self.source_root),
            "executable": str(self.executable),
            "executable_sha256": self.executable_hash,
            "source_commit": self.source_commit,
            "plan_sha256": self.plan_hash,
            "input_checkpoint": input_checkpoint,
            "started_utc": utc_now(),
        }
        write_new_json(directory / "started.json", started)
        with (directory / "measurements.jsonl").open("xb"):
            pass
        process = None
        returncode = None
        spawn_error = None
        with (directory / "driver.log").open("xb") as log:
            try:
                process = subprocess.Popen(
                    argv,
                    shell=False,
                    cwd=self.source_root,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            except Exception as error:
                spawn_error = {"type": type(error).__name__, "message": str(error)}
            else:
                self.register_process(process)
                try:
                    returncode = process.wait()
                finally:
                    self.unregister_process(process)

        input_changed = False
        if input_checkpoint is not None:
            input_changed = artifact(previous_checkpoint) != input_checkpoint
        try:
            executable_after_hash = sha256(self.executable)
        except OSError:
            executable_after_hash = None
        executable_changed = executable_after_hash != self.executable_hash
        artifacts = collect_artifacts(directory)
        error = None
        if spawn_error is not None:
            status = "spawn_error"
            error = spawn_error["message"]
        elif returncode != 0:
            status = "interrupted" if self.terminate_requested.is_set() else "failed"
            error = f"dqmc_run returned {returncode}"
        elif executable_changed:
            status = "invalid"
            error = "executable changed during the attempt"
        elif input_changed:
            status = "invalid"
            error = f"input checkpoint changed during {directory}"
        else:
            try:
                self.validate_segment_output(job, segment, directory)
            except Exception as validation_error:
                status = "invalid"
                error = str(validation_error)
            else:
                status = "success"
        result = {
            **started,
            "finished_utc": utc_now(),
            "returncode": returncode,
            "spawn_error": spawn_error,
            "status": status,
            "error": error,
            "artifacts": artifacts,
        }
        write_new_json(directory / "result.json", result)
        return result

    def run_job(self, job, completed_segments, previous_checkpoint):
        for segment in range(completed_segments + 1, job["segments"] + 1):
            if self.terminate_requested.is_set():
                return {
                    "job_id": job["id"],
                    "status": "interrupted",
                    "completed_segments": segment - 1,
                    "error": "controller interrupted before the next segment",
                }
            if self.failure_requested.is_set():
                return {
                    "job_id": job["id"],
                    "status": "stopped",
                    "completed_segments": segment - 1,
                    "error": "stopped after another job failed",
                }
            segment_dir = self.jobs_path / job["id"] / f"segment_{segment:04d}"
            segment_dir.mkdir(parents=True, exist_ok=True)
            attempts = self.numbered_directories(segment_dir, ATTEMPT_PATTERN, "attempt")
            attempt = attempts[-1] + 1 if attempts else 1
            if attempt > 9999:
                return {
                    "job_id": job["id"],
                    "status": "failed",
                    "completed_segments": segment - 1,
                    "error": f"no attempt directories remain for segment {segment}",
                }
            try:
                result = self.run_attempt(job, segment, attempt, previous_checkpoint)
            except Exception as error:
                return {
                    "job_id": job["id"],
                    "status": "failed",
                    "completed_segments": segment - 1,
                    "error": str(error),
                }
            if result["status"] != "success":
                return {
                    "job_id": job["id"],
                    "status": result["status"],
                    "completed_segments": segment - 1,
                    "error": result["error"],
                    "result": str(self.attempt_dir(job, segment, attempt) / "result.json"),
                }
            previous_checkpoint = self.attempt_dir(job, segment, attempt) / "checkpoint.chk"
        return {
            "job_id": job["id"],
            "status": "completed",
            "completed_segments": job["segments"],
            "error": None,
        }

    def record_job_outcome(self, outcome):
        job_state = self.state["jobs"][outcome["job_id"]]
        job_state.update({
            "completed_segments": outcome["completed_segments"],
            "status": outcome["status"],
            "error": outcome["error"],
        })
        self.event("job_finished", **outcome)
        self.save_state()

    def execute(self):
        self.output_root.mkdir(parents=True, exist_ok=True)
        with ControllerLock(self.output_root), termination_signal_handler():
            progress = self.prepare_resume() if self.resume else self.prepare_fresh()
            unfinished = [
                (job, progress[job["id"]]["completed_segments"], progress[job["id"]]["checkpoint"])
                for job in self.jobs
                if progress[job["id"]]["completed_segments"] < job["segments"]
            ]
            if not unfinished:
                self.state["status"] = "completed"
                self.save_state()
                self.event("run_finished", status="completed", launched_jobs=0)
                return self.state

            executor = concurrent.futures.ThreadPoolExecutor(max_workers=self.max_jobs)
            active = {}
            queue = list(unfinished)
            accepting = True
            interrupted = False
            interruption_returncode = None
            try:
                while queue or active:
                    while accepting and queue and len(active) < self.max_jobs:
                        job, completed, checkpoint = queue.pop(0)
                        future = executor.submit(self.run_job, job, completed, checkpoint)
                        active[future] = job["id"]
                        self.event("job_submitted", job_id=job["id"], first_segment=completed + 1)
                    if not active:
                        break
                    done, _ = concurrent.futures.wait(
                        active, return_when=concurrent.futures.FIRST_COMPLETED
                    )
                    outcomes = []
                    for future in done:
                        job_id = active.pop(future)
                        try:
                            outcome = future.result()
                        except Exception as error:
                            outcome = {
                                "job_id": job_id,
                                "status": "failed",
                                "completed_segments": progress[job_id]["completed_segments"],
                                "error": str(error),
                            }
                        outcomes.append(outcome)
                        if outcome["status"] != "completed":
                            accepting = False
                            self.failure_requested.set()
                    for outcome in outcomes:
                        self.record_job_outcome(outcome)
            except (KeyboardInterrupt, TerminationSignal) as error:
                interrupted = True
                interruption_returncode = 130 if isinstance(error, KeyboardInterrupt) else 143
                accepting = False
                self.event(
                    "controller_interrupted",
                    signal="SIGINT" if isinstance(error, KeyboardInterrupt) else "SIGTERM",
                )
                self.terminate_active()
                for future in concurrent.futures.as_completed(active):
                    try:
                        outcome = future.result()
                    except Exception as error:
                        outcome = {
                            "job_id": active[future],
                            "status": "interrupted",
                            "completed_segments": progress[active[future]]["completed_segments"],
                            "error": str(error),
                        }
                    self.record_job_outcome(outcome)
            finally:
                executor.shutdown(wait=True)

            if interrupted:
                self.state["status"] = "interrupted"
            elif accepting:
                self.state["status"] = "completed"
            else:
                self.state["status"] = "failed"
            self.state["returncode"] = (
                interruption_returncode
                if interrupted
                else 0 if self.state["status"] == "completed" else 1
            )
            self.save_state()
            self.event("run_finished", status=self.state["status"])
            return self.state


def positive_integer(value):
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed <= 0 or str(parsed) != value:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path, help="JSON run plan")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--max-jobs", required=True, type=positive_integer)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    runner = ParallelRunner(args.plan, args.output_root, args.max_jobs, args.resume)
    state = runner.execute()
    print(json.dumps({
        "status": state["status"],
        "output_root": str(runner.output_root),
        "jobs": {
            name: job["completed_segments"] for name, job in state["jobs"].items()
        },
    }, sort_keys=True))
    if state["status"] == "interrupted":
        return state.get("returncode", 130)
    return state.get("returncode", 0 if state["status"] == "completed" else 1)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(f"parallel runner stopped: {error}", file=sys.stderr)
        raise
