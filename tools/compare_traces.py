#!/usr/bin/env python3
"""Compare an SDK runner against golden raw bits; no numeric tolerance exists."""

import argparse
import json
from pathlib import Path
import subprocess

from validate_benchmark import validate_corpus

def compare(expected, actual, case_id):
    for index, (left, right) in enumerate(zip(expected, actual)):
        for key in ("name", "type", "shape"):
            if left[key] != right[key]:
                raise AssertionError(f"{case_id}: checkpoint {index}, {key}: {right[key]!r} != {left[key]!r}")
        if left["bits"] != right["bits"]:
            a, b = bytes.fromhex(left["bits"]), bytes.fromhex(right["bits"])
            offset = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            width = {"f32": 4, "i32": 4, "i8": 1, "u8": 1}[left["type"]]
            start = (offset // width) * width
            raise AssertionError(f"{case_id}: {left['name']} element {offset // width}: "
                                 f"expected={a[start:start+width].hex()} actual={b[start:start+width].hex()}")
    if len(expected) != len(actual):
        raise AssertionError(f"{case_id}: checkpoint count {len(actual)} != {len(expected)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("tests/benchmark.json"))
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--tokenizer-only", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.benchmark.read_text())
    validate_corpus(data)
    count = 0
    for case in data["samples"]:
        completed = subprocess.run([str(args.runner.resolve()), case["input_hex"]],
                                   check=True, capture_output=True, text=True, timeout=10)
        expected = case["checkpoints"][:4] if args.tokenizer_only else case["checkpoints"]
        actual = json.loads(completed.stdout)["checkpoints"]
        compare(expected, actual, case["id"])
        count += len(expected)
    print(f"PASS: {len(data['samples'])} samples, {count} checkpoints, all bits identical")


if __name__ == "__main__":
    main()
