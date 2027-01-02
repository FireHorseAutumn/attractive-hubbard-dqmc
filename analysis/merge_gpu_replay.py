#!/usr/bin/env python3
"""Combine a preserved replay prefix with a boundary-resumed segment."""

import argparse
import json
from pathlib import Path

import compare_gpu_replay


def read_prefix(path):
    documents = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    if len(documents) < 2 or set(documents[0]) != {"header"}:
        raise ValueError(f"{path}: missing replay header")
    if any("status" in document for document in documents):
        raise ValueError(f"{path}: prefix must not contain a final status")
    return {"header": documents[0]["header"], "records": documents[1:]}


def merge_replays(prefix, resumed):
    header = prefix["header"]
    prior = prefix["records"]
    continuation = resumed["records"]
    if not prior or not continuation:
        raise ValueError("both replay segments must contain sweep records")
    for field in (*compare_gpu_replay.PHYSICAL_FIELDS, "backend", "precision",
                  "green_rebuild_interval", "recompute_after_sweep", "bound"):
        if header.get(field) != resumed["header"].get(field):
            raise ValueError(f"replay header mismatch for {field}")
    last = prior[-1]
    if resumed["header"]["start_sweep"] != last["sweep"]:
        raise ValueError("resumed header does not start at the prefix boundary")
    if continuation[0]["sweep"] != last["sweep"] + 1:
        raise ValueError("resumed records are not continuous with the prefix")
    for field in ("accepted", "attempted"):
        if continuation[0][field] < last[field]:
            raise ValueError(f"resumed {field} regresses at the boundary")

    prior_rebuilds = last["green_rebuilds"]
    prior_finite = compare_gpu_replay.finite_flag(last["green_drift_finite"])
    merged = []
    for original in continuation:
        record = dict(original)
        record["green_rebuilds"] += prior_rebuilds
        finite = prior_finite and compare_gpu_replay.finite_flag(
            record["green_drift_finite"]
        )
        record["green_drift_finite"] = finite
        for field in compare_gpu_replay.CUMULATIVE_FIELDS:
            record[field] = max(last[field], record[field]) if finite else None
        merged.append(record)

    status = dict(resumed["status"])
    status["completed_sweeps"] = len(prior) + len(continuation)
    combined = {"header": header, "records": prior + merged, "status": status}
    encoded = encode_replay(combined)
    return compare_gpu_replay.parse_replay(
        encoded.encode("utf-8"), candidate=True, source="combined replay"
    )


def encode_replay(replay):
    documents = [{"header": replay["header"]}, *replay["records"],
                 {"status": replay["status"]}]
    return "".join(json.dumps(document, separators=(",", ":"), allow_nan=False) + "\n"
                   for document in documents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", required=True, type=Path)
    parser.add_argument("--resumed", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    combined = merge_replays(read_prefix(args.prefix),
                             compare_gpu_replay.read_replay(args.resumed, candidate=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(encode_replay(combined), encoding="utf-8")


if __name__ == "__main__":
    main()
