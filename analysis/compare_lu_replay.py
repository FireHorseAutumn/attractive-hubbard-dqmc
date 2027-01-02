#!/usr/bin/env python3
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def finite_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def summarize_lu_trace(trace):
    solve_counts = Counter(record["solve_kind"] for record in trace)
    ratios = defaultdict(list)
    call_sites = set()
    matrices_finite = True
    pivot_metrics_finite = True
    full_rank = True
    exact_nonzero = True
    for record in trace:
        call_site = record["call_site"]
        call_sites.add(call_site)
        matrices_finite &= all(record[key] for key in
                               ("input_finite", "factor_finite", "inverse_finite"))
        pivot_metrics_finite &= all(finite_number(record.get(key)) for key in
                                    ("threshold", "max_pivot",
                                     "min_nonzero_pivot_over_max",
                                     "max_nonzero_pivot_over_max"))
        full_rank &= record["rank"] == record["dimension"]
        exact_nonzero &= (record["nonzero_pivots"] == record["dimension"] and
                          record["exact_zero_tail"] == 0)
        if finite_number(record.get("min_nonzero_pivot_over_max")):
            ratios[call_site].append(record["min_nonzero_pivot_over_max"])

    simplified = (matrices_finite and pivot_metrics_finite and full_rank and
                  exact_nonzero and solve_counts["zero"] == 0)
    return {
        "precision": "host_long_double",
        "inverse_calls": len(trace),
        "dimensions": sorted({record["dimension"] for record in trace}),
        "solve_counts": dict(sorted(solve_counts.items())),
        "matrices_finite": matrices_finite,
        "pivot_metrics_finite": pivot_metrics_finite,
        "all_full_rank": full_rank,
        "all_pivots_exactly_nonzero": exact_nonzero,
        "minimum_nonzero_pivot_over_max_by_call_site": {
            key: min(ratios[key]) if ratios[key] else None
            for key in sorted(call_sites)
        },
        "simplified_gpu_lu_admissible_for_this_trace": simplified,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", required=True, type=Path)
    parser.add_argument("--expected-resume-sha256", required=True)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--expected-reference-sha256", required=True)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    resume_hash = sha256(args.resume)
    if resume_hash != args.expected_resume_sha256:
        raise ValueError("resume checkpoint is not the pinned preserved input")
    reference_hash = sha256(args.reference)
    if reference_hash != args.expected_reference_sha256:
        raise ValueError("reference JSONL is not the pinned preserved reference")

    reference_lines = args.reference.read_text(encoding="utf-8").splitlines()
    candidate_lines = args.candidate.read_text(encoding="utf-8").splitlines()
    if len(reference_lines) != 42 or len(candidate_lines) != 42:
        raise ValueError("expected a header, 40 sweep records, and a status record")
    candidate = [json.loads(line) for line in candidate_lines]
    header = candidate[0]["header"]
    reference_header = json.loads(reference_lines[0])["header"]
    if set(header) != set(reference_header):
        raise ValueError("candidate and reference header schemas differ")
    for key, value in reference_header.items():
        if key != "green_rebuild_interval" and header[key] != value:
            raise ValueError(f"candidate header {key} differs from the preserved reference")
    if header["green_rebuild_interval"] != 1 or header["start_sweep"] != 100:
        raise ValueError("candidate cadence or starting sweep is incorrect")
    if candidate[-1] != {"status": {"completed_sweeps": 40, "final_sweep": 140,
                                    "outcome": "completed"}}:
        raise ValueError("candidate did not complete the exact 40-sweep replay")
    if candidate_lines[1:] != reference_lines[1:]:
        raise ValueError("instrumentation changed the replay trajectory or drift diagnostics")

    trace = records(args.trace)
    if len(trace) != 5362:
        raise ValueError(f"expected 5362 LU records, found {len(trace)}")
    if [record["sequence"] for record in trace] != list(range(5362)):
        raise ValueError("LU trace sequence is not contiguous")
    expected_sites = ["identity_right", "identity_middle"]
    if [record["call_site"] for record in trace[:2]] != expected_sites:
        raise ValueError("checkpoint-load LU call sites are incorrect")
    if any(record["phase"] != "checkpoint_load" or record["sweep"] != 100 or
           record["slice"] != 0 for record in trace[:2]):
        raise ValueError("checkpoint-load trace identity is incorrect")

    cursor = 2
    for sweep in range(101, 141):
        for slice_index in list(range(1, 67)) + [0]:
            for call_site in expected_sites:
                record = trace[cursor]
                cursor += 1
                expected = (sweep, slice_index, call_site)
                actual = (record["sweep"], record["slice"], record["call_site"])
                if record["phase"] != "replay" or actual != expected:
                    raise ValueError(f"LU trace identity mismatch at {cursor - 1}: {actual} != {expected}")
    if any(record["dimension"] != 196 for record in trace):
        raise ValueError("unexpected LU matrix dimension")

    checkpoint_hash = sha256(args.checkpoint)
    if checkpoint_hash != args.expected_checkpoint_sha256:
        raise ValueError("final checkpoint hash differs from the preserved reference")
    summary = summarize_lu_trace(trace)
    report = {
        "resume": str(args.resume),
        "resume_sha256": resume_hash,
        "candidate": str(args.candidate),
        "candidate_sha256": sha256(args.candidate),
        "trace": str(args.trace),
        "trace_sha256": sha256(args.trace),
        "reference": str(args.reference),
        "reference_sha256": reference_hash,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        **summary,
        "coverage_limit": "This host long-double trace does not establish FP64 rank behavior or semantics for any other trajectory.",
        "trajectory_drift_and_checkpoint_match": True,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if summary["simplified_gpu_lu_admissible_for_this_trace"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
