#!/usr/bin/env python3
"""Independently compare pinned GPU replay artifacts using the standard library."""
import argparse
import hashlib
import json
import math
from pathlib import Path


DRIFT_BOUND = 2e-8
PINNED_RESUME_SHA256 = "647c98d677ccd55fef263f411f7164292a52b4d2d2da7c3c91ec7ce2ef755e7e"
FP64_REFERENCE_SHA256 = "00e9feb11f95f9249f6e7f03b00b339ba097cb1b0097809f29f86d1c81fb2c02"
LONG_DOUBLE_REFERENCE_SHA256 = "69c9d9718eb527c6822147284133288fb0be09771c54e4c19228dd9744dcbc27"
G3_CHECKPOINT_SHA256 = "ed2dcf84b273474920fb3b95d8a68ebafbcb608dbbd5748845ad337e71d2dc50"
COMMON_CHECKPOINT_SHA256 = "e5552e7f8bf209a73953dd26f440b2a20ba5ed7136c84423d77f99b1f62692b4"

PHYSICAL_FIELDS = ("lx", "ly", "slices", "dtau", "U", "mu", "seed")
COUNTER_FIELDS = ("accepted", "attempted", "green_rebuilds")
RAW_FIELDS = (
    "raw_max_green_frobenius_drift_per_site",
    "raw_max_green_diagonal_drift",
)
CUMULATIVE_FIELDS = (
    "cumulative_max_green_frobenius_drift_per_site",
    "cumulative_max_green_diagonal_drift",
)
REBUILD_PER_SWEEP = 67


class ReplayValidationError(ValueError):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def finite_flag(value):
    if isinstance(value, bool):
        return value
    if integer(value) and value in (0, 1):
        return bool(value)
    raise ReplayValidationError("finite status must be a Boolean or 0/1")


def expected_sha256(value):
    normalized = value.lower()
    if len(normalized) != 64 or any(character not in "0123456789abcdef"
                                    for character in normalized):
        raise argparse.ArgumentTypeError("expected a 64-digit SHA-256 value")
    return normalized


def validate_metric_group(record, fields, flag_name):
    finite = finite_flag(record[flag_name])
    for field in fields:
        if field not in record:
            raise ReplayValidationError(f"missing drift field {field}")
        value = record[field]
        if finite:
            if not finite_number(value) or value < 0:
                raise ReplayValidationError(
                    f"{field} must be finite and nonnegative when {flag_name} is true"
                )
        elif value is not None:
            raise ReplayValidationError(
                f"{field} must be null when {flag_name} is false"
            )
    return finite


def validate_record(record, candidate=False):
    if not isinstance(record, dict):
        raise ReplayValidationError("sweep record is not a JSON object")
    for field in ("sweep", *COUNTER_FIELDS):
        if field not in record or not integer(record[field]) or record[field] < 0:
            raise ReplayValidationError(f"{field} must be a nonnegative integer")
    if record["accepted"] > record["attempted"]:
        raise ReplayValidationError("accepted count exceeds attempted count")
    if "green_drift_finite" not in record:
        raise ReplayValidationError("missing green_drift_finite")
    validate_metric_group(record, CUMULATIVE_FIELDS, "green_drift_finite")
    if candidate:
        if record.get("backend") != "gpu":
            raise ReplayValidationError("candidate record backend must be gpu")
        if not isinstance(record.get("precision"), str):
            raise ReplayValidationError("candidate record precision must be a string")
        if (not integer(record.get("green_rebuild_interval")) or
                record["green_rebuild_interval"] != 1):
            raise ReplayValidationError("candidate record cadence must be interval one")
        if "raw_green_drift_finite" not in record:
            raise ReplayValidationError("missing raw_green_drift_finite")
        validate_metric_group(record, RAW_FIELDS, "raw_green_drift_finite")


def reject_json_constant(value):
    raise ReplayValidationError(f"non-finite JSON constant {value} is not allowed")


def parse_replay(data, candidate=False, source="<memory>"):
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ReplayValidationError(f"{source}: not UTF-8: {error}") from error
    documents = []
    for line_number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            document = json.loads(line, parse_constant=reject_json_constant)
        except (json.JSONDecodeError, ReplayValidationError) as error:
            raise ReplayValidationError(f"{source}:{line_number}: {error}") from error
        if not isinstance(document, dict):
            raise ReplayValidationError(f"{source}:{line_number}: expected a JSON object")
        documents.append(document)
    if len(documents) < 2 or set(documents[0]) != {"header"}:
        raise ReplayValidationError(f"{source}: missing JSONL header")
    if set(documents[-1]) != {"status"}:
        raise ReplayValidationError(f"{source}: missing final JSONL status")
    if any("header" in document or "status" in document
           for document in documents[1:-1]):
        raise ReplayValidationError(f"{source}: misplaced header or status record")

    header = documents[0]["header"]
    status = documents[-1]["status"]
    records = documents[1:-1]
    if not isinstance(header, dict) or not isinstance(status, dict):
        raise ReplayValidationError(f"{source}: header and status must be objects")
    for field in PHYSICAL_FIELDS:
        if field not in header:
            raise ReplayValidationError(f"{source}: missing header field {field}")
    if not integer(header.get("start_sweep")) or header["start_sweep"] < 0:
        raise ReplayValidationError(f"{source}: invalid header start_sweep")
    if not finite_number(header.get("bound")) or header["bound"] != DRIFT_BOUND:
        raise ReplayValidationError(f"{source}: header bound must be 2e-8")
    if candidate:
        if header.get("backend") != "gpu":
            raise ReplayValidationError(f"{source}: candidate header backend must be gpu")
        if not isinstance(header.get("precision"), str):
            raise ReplayValidationError(f"{source}: candidate header precision is required")
        if (not integer(header.get("green_rebuild_interval")) or
                header["green_rebuild_interval"] != 1):
            raise ReplayValidationError(
                f"{source}: candidate header must report actual interval-one cadence"
            )

    start_sweep = header["start_sweep"]
    previous = None
    for index, record in enumerate(records):
        try:
            validate_record(record, candidate=candidate)
        except ReplayValidationError as error:
            raise ReplayValidationError(f"{source}: record {index + 1}: {error}") from error
        expected_sweep = start_sweep + index + 1
        if record["sweep"] != expected_sweep:
            raise ReplayValidationError(
                f"{source}: expected sweep {expected_sweep}, found {record['sweep']}"
            )
        if previous is not None:
            for field in COUNTER_FIELDS:
                if record[field] < previous[field]:
                    raise ReplayValidationError(
                        f"{source}: {field} decreases at sweep {record['sweep']}"
                    )
        previous = record

    completed = status.get("completed_sweeps")
    final_sweep = status.get("final_sweep")
    outcome = status.get("outcome")
    if not integer(completed) or completed != len(records):
        raise ReplayValidationError(f"{source}: completed_sweeps does not match records")
    if not integer(final_sweep) or final_sweep != start_sweep + len(records):
        raise ReplayValidationError(f"{source}: final_sweep does not match record sequence")
    if outcome not in ("completed", "drift_exceeded", "error"):
        raise ReplayValidationError(f"{source}: invalid replay outcome")
    return {"header": header, "records": records, "status": status}


def read_replay(path, candidate=False):
    return parse_replay(path.read_bytes(), candidate=candidate, source=str(path))


def validate_candidate_header(candidate, reference, precision, start_sweep=None):
    header = candidate["header"]
    reference_header = reference["header"]
    expected_start = reference_header["start_sweep"] if start_sweep is None else start_sweep
    for field in PHYSICAL_FIELDS:
        if header[field] != reference_header[field]:
            raise ReplayValidationError(f"candidate header {field} differs from reference")
    if header["start_sweep"] != expected_start:
        raise ReplayValidationError(
            f"candidate start_sweep {header['start_sweep']} != {expected_start}"
        )
    if header["precision"] != precision:
        raise ReplayValidationError(
            f"candidate precision {header['precision']} != {precision}"
        )
    for record in candidate["records"]:
        if record["precision"] != precision:
            raise ReplayValidationError(
                f"candidate record precision differs at sweep {record['sweep']}"
            )


def compare_counters(candidate_records, reference_records):
    mismatches = []
    if len(candidate_records) > len(reference_records):
        mismatches.append({
            "kind": "record_count",
            "candidate": len(candidate_records),
            "reference": len(reference_records),
        })
    for candidate, reference in zip(candidate_records, reference_records):
        for field in COUNTER_FIELDS:
            if candidate[field] != reference[field]:
                mismatches.append({
                    "kind": "counter",
                    "sweep": reference["sweep"],
                    "field": field,
                    "candidate": candidate[field],
                    "reference": reference[field],
                })
    return mismatches


def drift_mismatches(records, groups, bound=DRIFT_BOUND, strict=False):
    mismatches = []
    for record in records:
        for flag_name, fields in groups:
            finite = finite_flag(record[flag_name])
            if not finite:
                mismatches.append({
                    "kind": "drift_finite",
                    "sweep": record["sweep"],
                    "field": flag_name,
                    "actual": False,
                    "expected": True,
                })
            for field in fields:
                value = record[field]
                within_bound = (finite_number(value) and
                                (value < bound if strict else value <= bound))
                if not within_bound:
                    mismatches.append({
                        "kind": "drift_bound",
                        "sweep": record["sweep"],
                        "field": field,
                        "actual": value,
                        "bound": bound,
                        "comparison": "lt" if strict else "le",
                    })
    return mismatches


def check(passed, expected, actual):
    return {"passed": bool(passed), "expected": expected, "actual": actual}


def counter_check(mismatches):
    return {"passed": not mismatches, "mismatch_count": len(mismatches)}


def final_record(records):
    return records[-1] if records else None


def drift_diagnostic(candidate, reference):
    candidate_record = final_record(candidate["records"])
    reference_record = (reference["records"][len(candidate["records"]) - 1]
                        if candidate["records"] and
                        len(candidate["records"]) <= len(reference["records"]) else None)
    return {
        "cpu_gpu_drift_equality_required": False,
        "candidate": ({field: candidate_record[field]
                       for field in RAW_FIELDS + CUMULATIVE_FIELDS}
                      if candidate_record is not None else None),
        "reference_cumulative": ({field: reference_record[field]
                                  for field in CUMULATIVE_FIELDS}
                                 if reference_record is not None else None),
    }


def finish_evaluation(evaluation):
    hard_failed = any(not gate["passed"] for gate in evaluation["hard_gates"].values())
    crossing_failed = any(not gate["passed"]
                          for gate in evaluation["completion_gates"].values())
    if hard_failed:
        evaluation["verdict"] = "hard_failure"
        evaluation["comparator_exit_code"] = 1
    elif crossing_failed:
        evaluation["verdict"] = "inconclusive_crossing_review"
        evaluation["comparator_exit_code"] = 3
    else:
        evaluation["verdict"] = "pass"
        evaluation["comparator_exit_code"] = 0
    return evaluation


def evaluation(hard_gates, completion_gates=None, mismatches=None, diagnostics=None):
    return finish_evaluation({
        "hard_gates": hard_gates,
        "completion_gates": completion_gates or {},
        "mismatches": mismatches or [],
        "diagnostics": diagnostics or {},
    })


def evaluate_g3(candidate, reference, exit_code):
    records = candidate["records"]
    record = records[0] if len(records) == 1 else None
    counter_mismatches = (compare_counters(records, reference["records"][:1])
                          if len(records) == 1 else [{
                              "kind": "record_count", "candidate": len(records),
                              "reference": 1,
                          }])
    raw_mismatches = drift_mismatches(
        records, (("raw_green_drift_finite", RAW_FIELDS),), strict=True
    )
    status = candidate["status"]
    hard_gates = {
        "one_sweep": check(len(records) == 1, 1, len(records)),
        "final_sweep": check(status["final_sweep"] == 101, 101, status["final_sweep"]),
        "reference_first_record_counters": counter_check(counter_mismatches),
        "accepted": check(record is not None and record["accepted"] == 2115385,
                          2115385, record["accepted"] if record else None),
        "attempted": check(record is not None and record["attempted"] == 3952732,
                           3952732, record["attempted"] if record else None),
        "rebuilds": check(record is not None and record["green_rebuilds"] == REBUILD_PER_SWEEP,
                          REBUILD_PER_SWEEP, record["green_rebuilds"] if record else None),
        "raw_drift_finite_below_bound": counter_check(raw_mismatches),
        "exit_code": check(exit_code == 0, 0, exit_code),
        "completed_status": check(
            status == {"completed_sweeps": 1, "final_sweep": 101, "outcome": "completed"},
            {"completed_sweeps": 1, "final_sweep": 101, "outcome": "completed"},
            status,
        ),
    }
    return evaluation(hard_gates, mismatches=counter_mismatches + raw_mismatches,
                      diagnostics={"drift": drift_diagnostic(candidate, reference)})


def drift_failure_evidence(record):
    if record is None:
        return False
    finite = (finite_flag(record["raw_green_drift_finite"]) and
              finite_flag(record["green_drift_finite"]))
    return not finite or any(record[field] > DRIFT_BOUND for field in CUMULATIVE_FIELDS)


def evaluate_g4(candidate, reference, exit_code, checkpoint_matches, expected_sweeps=None):
    expected_sweeps = len(reference["records"]) if expected_sweeps is None else expected_sweeps
    expected_final = reference["header"]["start_sweep"] + expected_sweeps
    records = candidate["records"]
    status = candidate["status"]
    counter_mismatches = compare_counters(records, reference["records"][:expected_sweeps])
    final = final_record(records)
    rebuilds = final["green_rebuilds"] if final is not None else 0
    same_final_sweep = status["final_sweep"] == expected_final
    outcome = status["outcome"]
    consistent_branch = ((exit_code == 0 and outcome == "completed") or
                         (exit_code == 3 and outcome == "drift_exceeded"))
    hard_gates = {
        "common_trajectory_counters": counter_check(counter_mismatches),
        "candidate_execution": check(exit_code in (0, 3) and outcome != "error",
                                     "driver exit 0 or 3 with non-error status",
                                     {"exit_code": exit_code, "outcome": outcome}),
        "exit_status_consistency": check(consistent_branch,
                                         "exit 0/completed or exit 3/drift_exceeded",
                                         {"exit_code": exit_code, "outcome": outcome}),
        "final_checkpoint_at_common_sweep": {
            "passed": checkpoint_matches if same_final_sweep else True,
            "applicable": same_final_sweep,
            "expected": "common checkpoint when final sweep matches",
            "actual": "match" if checkpoint_matches else "mismatch",
        },
    }
    completion_gates = {
        "full_sweep_count": check(len(records) == expected_sweeps,
                                  expected_sweeps, len(records)),
        "final_sweep": check(status["final_sweep"] == expected_final,
                             expected_final, status["final_sweep"]),
        "total_rebuilds": check(rebuilds == REBUILD_PER_SWEEP * expected_sweeps,
                                REBUILD_PER_SWEEP * expected_sweeps, rebuilds),
        "no_earlier_drift_crossing": check(
            not any(drift_failure_evidence(record) for record in records[:-1]),
            "no raw non-finite state or cumulative crossing before the final record",
            any(drift_failure_evidence(record) for record in records[:-1]),
        ),
        "final_drift_failure_evidence": check(
            drift_failure_evidence(final),
            "raw non-finite state or cumulative drift above 2e-8",
            drift_failure_evidence(final),
        ),
        "drift_failure_exit_code": check(exit_code == 3, 3, exit_code),
        "drift_failure_status": check(
            status == {"completed_sweeps": expected_sweeps,
                       "final_sweep": expected_final, "outcome": "drift_exceeded"},
            {"completed_sweeps": expected_sweeps, "final_sweep": expected_final,
             "outcome": "drift_exceeded"},
            status,
        ),
        "common_final_checkpoint": check(checkpoint_matches, "match",
                                         "match" if checkpoint_matches else "mismatch"),
    }
    return evaluation(hard_gates, completion_gates, counter_mismatches,
                      {"drift": drift_diagnostic(candidate, reference)})


def evaluate_g5(candidate, reference, exit_code, expected_sweeps=None):
    expected_sweeps = len(reference["records"]) if expected_sweeps is None else expected_sweeps
    expected_final = reference["header"]["start_sweep"] + expected_sweeps
    records = candidate["records"]
    status = candidate["status"]
    counter_mismatches = compare_counters(records, reference["records"][:expected_sweeps])
    numerical_mismatches = drift_mismatches(records, (
        ("raw_green_drift_finite", RAW_FIELDS),
        ("green_drift_finite", CUMULATIVE_FIELDS),
    ))
    final = final_record(records)
    rebuilds = final["green_rebuilds"] if final is not None else 0
    expected_status = {"completed_sweeps": expected_sweeps,
                       "final_sweep": expected_final, "outcome": "completed"}
    hard_gates = {
        "full_sweep_count": check(len(records) == expected_sweeps,
                                  expected_sweeps, len(records)),
        "final_sweep": check(status["final_sweep"] == expected_final,
                             expected_final, status["final_sweep"]),
        "reference_counters": counter_check(counter_mismatches),
        "total_rebuilds": check(rebuilds == REBUILD_PER_SWEEP * expected_sweeps,
                                REBUILD_PER_SWEEP * expected_sweeps, rebuilds),
        "raw_and_cumulative_drift_within_bound": counter_check(numerical_mismatches),
        "exit_code": check(exit_code == 0, 0, exit_code),
        "completed_status": check(status == expected_status, expected_status, status),
    }
    return evaluation(hard_gates, mismatches=counter_mismatches + numerical_mismatches,
                      diagnostics={"drift": drift_diagnostic(candidate, reference)})


def maximum_drift(records, field):
    values = [record[field] for record in records if record[field] is not None]
    return max(values) if values else None


def reconstruct_summary(segments):
    records = [record for segment in segments for record in segment]
    return {
        "green_rebuilds": sum(segment[-1]["green_rebuilds"]
                              for segment in segments if segment),
        "max_raw_green_frobenius_drift_per_site": maximum_drift(records, RAW_FIELDS[0]),
        "max_raw_green_diagonal_drift": maximum_drift(records, RAW_FIELDS[1]),
        "max_cumulative_green_frobenius_drift_per_site": maximum_drift(
            records, CUMULATIVE_FIELDS[0]
        ),
        "max_cumulative_green_diagonal_drift": maximum_drift(
            records, CUMULATIVE_FIELDS[1]
        ),
        "raw_green_drift_finite": all(finite_flag(record["raw_green_drift_finite"])
                                      for record in records),
        "green_drift_finite": all(finite_flag(record["green_drift_finite"])
                                  for record in records),
    }


def compare_restart(uninterrupted_records, first_records, resumed_records):
    mismatches = []
    split_records = first_records + resumed_records
    if len(split_records) != len(uninterrupted_records):
        mismatches.append({
            "kind": "restart_record_count",
            "uninterrupted": len(uninterrupted_records),
            "split": len(split_records),
        })
    compared_fields = ("accepted", "attempted", *RAW_FIELDS)
    for index, (split, uninterrupted) in enumerate(zip(split_records, uninterrupted_records)):
        segment = "first" if index < len(first_records) else "resumed"
        for field in compared_fields:
            if split[field] != uninterrupted[field]:
                mismatches.append({
                    "kind": "restart_record",
                    "segment": segment,
                    "sweep": uninterrupted["sweep"],
                    "field": field,
                    "uninterrupted": uninterrupted[field],
                    "split": split[field],
                })
        split_finite = finite_flag(split["raw_green_drift_finite"])
        uninterrupted_finite = finite_flag(uninterrupted["raw_green_drift_finite"])
        if split_finite != uninterrupted_finite:
            mismatches.append({
                "kind": "restart_record",
                "segment": segment,
                "sweep": uninterrupted["sweep"],
                "field": "raw_green_drift_finite",
                "uninterrupted": uninterrupted_finite,
                "split": split_finite,
            })
    uninterrupted_summary = reconstruct_summary([uninterrupted_records])
    split_summary = reconstruct_summary([first_records, resumed_records])
    for field in uninterrupted_summary:
        if split_summary[field] != uninterrupted_summary[field]:
            mismatches.append({
                "kind": "reconstructed_summary",
                "field": field,
                "uninterrupted": uninterrupted_summary[field],
                "split": split_summary[field],
            })
    return {
        "passed": not mismatches,
        "mismatches": mismatches,
        "uninterrupted_summary": uninterrupted_summary,
        "split_summary": split_summary,
    }


def evaluate_g6(candidate, repeat, split, resumed, exit_codes,
                repeat_jsonl_identical, repeat_checkpoint_identical,
                split_checkpoint_identical, expected_sweeps=40, split_sweeps=20):
    start_sweep = candidate["header"]["start_sweep"]
    expected_final = start_sweep + expected_sweeps
    expected_split_final = start_sweep + split_sweeps
    restart = compare_restart(candidate["records"], split["records"], resumed["records"])
    expected_full_status = {"completed_sweeps": expected_sweeps,
                            "final_sweep": expected_final, "outcome": "completed"}
    expected_split_status = {"completed_sweeps": split_sweeps,
                             "final_sweep": expected_split_final, "outcome": "completed"}
    expected_resumed_status = {"completed_sweeps": expected_sweeps - split_sweeps,
                               "final_sweep": expected_final, "outcome": "completed"}
    hard_gates = {
        "candidate_exit_code": check(exit_codes["candidate"] == 0, 0,
                                     exit_codes["candidate"]),
        "repeat_exit_code": check(exit_codes["repeat"] == 0, 0, exit_codes["repeat"]),
        "split_exit_code": check(exit_codes["split"] == 0, 0, exit_codes["split"]),
        "resumed_exit_code": check(exit_codes["resumed"] == 0, 0, exit_codes["resumed"]),
        "candidate_status": check(candidate["status"] == expected_full_status,
                                  expected_full_status, candidate["status"]),
        "repeat_status": check(repeat["status"] == expected_full_status,
                               expected_full_status, repeat["status"]),
        "split_status": check(split["status"] == expected_split_status,
                              expected_split_status, split["status"]),
        "resumed_status": check(resumed["status"] == expected_resumed_status,
                                expected_resumed_status, resumed["status"]),
        "repeat_jsonl_byte_identity": check(repeat_jsonl_identical, True,
                                            repeat_jsonl_identical),
        "repeat_checkpoint_byte_identity": check(repeat_checkpoint_identical, True,
                                                 repeat_checkpoint_identical),
        "split_final_checkpoint_byte_identity": check(split_checkpoint_identical, True,
                                                      split_checkpoint_identical),
        "restart_trajectory_and_summary": {
            "passed": restart["passed"],
            "mismatch_count": len(restart["mismatches"]),
        },
    }
    return evaluation(hard_gates, mismatches=restart["mismatches"], diagnostics={
        "uninterrupted_summary": restart["uninterrupted_summary"],
        "split_reconstructed_summary": restart["split_summary"],
    })


def files_equal(first, second):
    try:
        with first.open("rb") as left, second.open("rb") as right:
            while True:
                left_chunk = left.read(1024 * 1024)
                right_chunk = right.read(1024 * 1024)
                if left_chunk != right_chunk:
                    return False
                if not left_chunk:
                    return True
    except OSError:
        return False


def add_gate(report, name, gate):
    report["hard_gates"][name] = gate


def merge_evaluation(report, result):
    report["hard_gates"].update(result["hard_gates"])
    report["completion_gates"].update(result["completion_gates"])
    report["mismatches"].extend(result["mismatches"])
    report["diagnostics"].update(result["diagnostics"])


def artifact_spec(path, expected_hash, exit_code=None):
    artifact = {
        "path": str(path),
        "expected_sha256": expected_hash,
        "sha256": None,
    }
    if exit_code is not None:
        artifact["exit_code"] = exit_code
    return artifact


def finalize_report(report):
    hard_failures = sorted(name for name, gate in report["hard_gates"].items()
                           if not gate["passed"])
    crossing_conditions = sorted(name for name, gate in report["completion_gates"].items()
                                 if not gate["passed"])
    report["hard_failures"] = hard_failures
    if hard_failures:
        report["verdict"] = "hard_failure"
        report["exit_code"] = 1
    elif crossing_conditions:
        report["verdict"] = "inconclusive_crossing_review"
        report["exit_code"] = 3
    else:
        report["verdict"] = "pass"
        report["exit_code"] = 0
    if report["gate"] == "g4":
        if hard_failures:
            explanation = "Hard gates failed; any crossing differences remain listed for review."
        elif crossing_conditions:
            explanation = ("Trajectory and applicable checkpoint hard gates passed; "
                           "the FP64 crossing or completion condition requires review.")
        else:
            explanation = "The exact trajectory, common checkpoint, and sweep-140 crossing passed."
        report["crossing_review"] = {
            "required": not hard_failures and bool(crossing_conditions),
            "conditions": crossing_conditions,
            "explanation": explanation,
        }
    return report


def run_comparison(args):
    gate = args.gate
    precision = args.precision if gate == "g3" else {"g4": "fp64", "g5": "dd", "g6": "dd"}[gate]
    specs = {
        "resume": (args.resume, args.expected_resume_sha256, None),
        "reference": (args.reference, args.expected_reference_sha256, None),
        "candidate": (args.candidate, args.expected_candidate_sha256, args.candidate_exit_code),
        "checkpoint": (args.checkpoint, args.expected_checkpoint_sha256, None),
    }
    if gate == "g6":
        specs.update({
            "repeat": (args.repeat, args.expected_repeat_sha256, args.repeat_exit_code),
            "repeat_checkpoint": (args.repeat_checkpoint,
                                  args.expected_repeat_checkpoint_sha256, None),
            "split": (args.split, args.expected_split_sha256, args.split_exit_code),
            "split_checkpoint": (args.split_checkpoint,
                                 args.expected_split_checkpoint_sha256, None),
            "resumed": (args.resumed, args.expected_resumed_sha256,
                        args.resumed_exit_code),
            "resumed_checkpoint": (args.resumed_checkpoint,
                                   args.expected_resumed_checkpoint_sha256, None),
        })
    report = {
        "gate": gate,
        "precision": precision,
        "verdict": "hard_failure",
        "exit_code": 1,
        "artifacts": {name: artifact_spec(*values) for name, values in specs.items()},
        "hard_gates": {},
        "completion_gates": {},
        "mismatches": [],
        "diagnostics": {},
        "crossing_review": None,
        "hard_failures": [],
    }
    for name, (path, expected_hash, unused_exit_code) in specs.items():
        try:
            report["artifacts"][name]["sha256"] = sha256(path)
        except OSError as error:
            report["artifacts"][name]["error"] = str(error)

    expected_reference_hash = (FP64_REFERENCE_SHA256 if precision == "fp64"
                               else LONG_DOUBLE_REFERENCE_SHA256)
    add_gate(report, "expected_resume_pin",
             check(args.expected_resume_sha256 == PINNED_RESUME_SHA256,
                   PINNED_RESUME_SHA256, args.expected_resume_sha256))
    add_gate(report, "expected_reference_pin",
             check(args.expected_reference_sha256 == expected_reference_hash,
                   expected_reference_hash, args.expected_reference_sha256))
    for name in ("resume", "reference"):
        actual = report["artifacts"][name]["sha256"]
        expected = report["artifacts"][name]["expected_sha256"]
        add_gate(report, f"{name}_identity", check(actual == expected, expected, actual))

    expected_checkpoint_hash = (G3_CHECKPOINT_SHA256 if gate == "g3"
                                else COMMON_CHECKPOINT_SHA256)
    add_gate(report, "expected_checkpoint_pin",
             check(args.expected_checkpoint_sha256 == expected_checkpoint_hash,
                   expected_checkpoint_hash, args.expected_checkpoint_sha256))
    for name in specs:
        if name in ("resume", "reference"):
            continue
        if gate == "g6" and name in ("repeat_checkpoint", "resumed_checkpoint"):
            add_gate(report, f"expected_{name}_pin",
                     check(report["artifacts"][name]["expected_sha256"] ==
                           COMMON_CHECKPOINT_SHA256,
                           COMMON_CHECKPOINT_SHA256,
                           report["artifacts"][name]["expected_sha256"]))
        actual = report["artifacts"][name]["sha256"]
        expected = report["artifacts"][name]["expected_sha256"]
        if gate == "g4" and name == "checkpoint":
            add_gate(report, "checkpoint_readable", check(actual is not None, "readable",
                                                          "readable" if actual else "unreadable"))
        else:
            add_gate(report, f"{name}_identity", check(actual == expected, expected, actual))

    reference = None
    parsed = {}
    if report["artifacts"]["reference"]["sha256"] is not None:
        try:
            reference = read_replay(args.reference, candidate=False)
            add_gate(report, "reference_schema", check(True, "valid", "valid"))
            reference_status = reference["status"]
            expected_outcome = ("drift_exceeded"
                                if gate in ("g3", "g4") and precision == "fp64"
                                else "completed")
            reference_valid = (
                reference["header"]["start_sweep"] == 100 and
                len(reference["records"]) == 40 and
                reference_status == {"completed_sweeps": 40, "final_sweep": 140,
                                     "outcome": expected_outcome}
            )
            add_gate(report, "reference_replay_shape",
                     check(reference_valid, "100 start, 40 records, final 140, " +
                           expected_outcome, reference_status))
        except (OSError, ReplayValidationError) as error:
            add_gate(report, "reference_schema", check(False, "valid", str(error)))

    candidate_names = ["candidate"] + (["repeat", "split", "resumed"] if gate == "g6" else [])
    if reference is not None:
        expected_starts = {"candidate": 100}
        if gate == "g6":
            expected_starts.update({"repeat": 100, "split": 100, "resumed": 120})
        for name in candidate_names:
            if report["artifacts"][name]["sha256"] is None:
                add_gate(report, f"{name}_schema", check(False, "valid", "unreadable"))
                continue
            try:
                path = getattr(args, name)
                replay = read_replay(path, candidate=True)
                validate_candidate_header(replay, reference, precision,
                                          start_sweep=expected_starts[name])
                parsed[name] = replay
                add_gate(report, f"{name}_schema", check(True, "valid", "valid"))
            except (OSError, ReplayValidationError) as error:
                add_gate(report, f"{name}_schema", check(False, "valid", str(error)))

    schemas_ready = reference is not None and all(name in parsed for name in candidate_names)
    if schemas_ready:
        checkpoint_matches = (report["artifacts"]["checkpoint"]["sha256"] ==
                              args.expected_checkpoint_sha256)
        if gate == "g3":
            result = evaluate_g3(parsed["candidate"], reference, args.candidate_exit_code)
        elif gate == "g4":
            result = evaluate_g4(parsed["candidate"], reference, args.candidate_exit_code,
                                 checkpoint_matches, expected_sweeps=40)
        elif gate == "g5":
            result = evaluate_g5(parsed["candidate"], reference, args.candidate_exit_code,
                                 expected_sweeps=40)
        else:
            exit_codes = {name: getattr(args, f"{name}_exit_code")
                          for name in candidate_names}
            result = evaluate_g6(
                parsed["candidate"], parsed["repeat"], parsed["split"], parsed["resumed"],
                exit_codes,
                files_equal(args.candidate, args.repeat),
                files_equal(args.checkpoint, args.repeat_checkpoint),
                files_equal(args.checkpoint, args.resumed_checkpoint),
            )
        merge_evaluation(report, result)
    return finalize_report(report)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", required=True, choices=("g3", "g4", "g5", "g6"))
    parser.add_argument("--resume", required=True, type=Path)
    parser.add_argument("--expected-resume-sha256", required=True, type=expected_sha256)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--expected-reference-sha256", required=True, type=expected_sha256)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--expected-candidate-sha256", type=expected_sha256)
    parser.add_argument("--candidate-exit-code", type=int)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--expected-checkpoint-sha256", type=expected_sha256)
    parser.add_argument("--precision", choices=("fp64", "dd"))
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--expected-repeat-sha256", type=expected_sha256)
    parser.add_argument("--repeat-exit-code", type=int)
    parser.add_argument("--repeat-checkpoint", type=Path)
    parser.add_argument("--expected-repeat-checkpoint-sha256", type=expected_sha256)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--expected-split-sha256", type=expected_sha256)
    parser.add_argument("--split-exit-code", type=int)
    parser.add_argument("--split-checkpoint", type=Path)
    parser.add_argument("--expected-split-checkpoint-sha256", type=expected_sha256)
    parser.add_argument("--resumed", type=Path)
    parser.add_argument("--expected-resumed-sha256", type=expected_sha256)
    parser.add_argument("--resumed-exit-code", type=int)
    parser.add_argument("--resumed-checkpoint", type=Path)
    parser.add_argument("--expected-resumed-checkpoint-sha256", type=expected_sha256)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def require_options(parser, args, options):
    missing = [option for option in options if getattr(args, option.replace("-", "_")) is None]
    if missing:
        parser.error(f"{args.gate} requires " + ", ".join("--" + option for option in missing))


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    common = ("candidate", "expected-candidate-sha256", "candidate-exit-code",
              "checkpoint", "expected-checkpoint-sha256")
    require_options(parser, args, common)
    if args.gate == "g3":
        require_options(parser, args, ("precision",))
    elif args.precision is not None and args.precision != {"g4": "fp64", "g5": "dd", "g6": "dd"}[args.gate]:
        parser.error(f"--precision conflicts with {args.gate}")
    if args.gate == "g6":
        require_options(parser, args, (
            "repeat", "expected-repeat-sha256", "repeat-exit-code",
            "repeat-checkpoint", "expected-repeat-checkpoint-sha256",
            "split", "expected-split-sha256", "split-exit-code",
            "split-checkpoint", "expected-split-checkpoint-sha256",
            "resumed", "expected-resumed-sha256", "resumed-exit-code",
            "resumed-checkpoint", "expected-resumed-checkpoint-sha256",
        ))
    report = run_comparison(args)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
