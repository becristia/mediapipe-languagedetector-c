#!/usr/bin/env python3
"""Reject any tensor-bit change introduced by observation hooks."""

import argparse
import json
import math
from pathlib import Path
import struct

from prepare_reference import MODEL_SHA256


def validate_corpus(data):
    if data["format_version"] != 1 or data["model_sha256"] != MODEL_SHA256:
        raise ValueError("unexpected golden format version or model SHA-256")
    samples = data["samples"]
    if not 48 <= len(samples) <= 100000:
        raise ValueError("expected 48 to 100000 golden samples")
    ids, inputs = set(), set()
    for sample in samples:
        name = sample["id"]
        raw = bytes.fromhex(sample["input_hex"])
        if not isinstance(name, str) or not name or name in ids:
            raise ValueError(f"empty or duplicate golden sample ID: {name!r}")
        if raw in inputs:
            raise ValueError(f"{name}: duplicate golden input")
        ids.add(name)
        inputs.add(raw)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--observed", required=True, type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    observed = json.loads(args.observed.read_text())
    validate_corpus(baseline)
    validate_corpus(observed)
    if len(baseline["samples"]) != len(observed["samples"]):
        raise ValueError("sample count mismatch")
    count = 0
    for original, traced in zip(baseline["samples"], observed["samples"]):
        if (original["id"], original["input_hex"], original["top3"]) != (traced["id"], traced["input_hex"], traced["top3"]):
            raise ValueError(f"sample identity or ranking changed: {original['id']}")
        tensors = [cp for cp in traced["checkpoints"] if cp["name"].startswith("tensor.")]
        if tensors != original["checkpoints"]:
            raise ValueError(f"official tensor bits changed: {original['id']}")
        probabilities = struct.unpack("<111f", bytes.fromhex(tensors[-1]["bits"]))
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in probabilities) or not any(x > 0 for x in probabilities):
            raise ValueError(f"invalid official probabilities: {original['id']}")
        count += len(traced["checkpoints"])
    print(f"PASS: {len(observed['samples'])} samples; {count} checkpoints; observed and unobserved tensor bits identical")


if __name__ == "__main__":
    main()
