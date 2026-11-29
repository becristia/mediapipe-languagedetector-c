#!/usr/bin/env python3
"""Record unsafe official inputs separately; never invent reference probabilities."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess

from compare_traces import compare


EDGE_CASES = (
    ("truncated_two_byte", b"a\xc3", "decoder_zero_step"),
    ("truncated_three_byte", b"a\xe4\xb8", "decoder_zero_step"),
    ("truncated_four_byte", b"a\xf0\x9f\x98", "decoder_zero_step"),
    ("lone_continuation", b"\x80", "decoder_zero_step"),
    ("invalid_middle", b"ab\xffcd", "defined"),
    ("lowercase_shrink_by_two", "K".encode(), "lowercase_length_exceeds_terminator"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("tests/edge_report.json"))
    parser.add_argument("--timeout", type=float, default=0.25)
    args = parser.parse_args()
    records = []
    for case_id, raw, required in EDGE_CASES:
        sdk = subprocess.run([str(args.runner.resolve()), raw.hex()], capture_output=True,
                             text=True, timeout=5, check=True)
        actual = json.loads(sdk.stdout)["checkpoints"]
        scores = struct.unpack("<111f", bytes.fromhex(actual[-1]["bits"]))
        if not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
            raise ValueError(f"non-finite SDK result for {case_id}")
        record = {"id": case_id, "input_hex": raw.hex(),
                  "sdk_status": "returned_finite_probabilities",
                  "sdk_normalized_hex": actual[1]["bits"]}
        status = subprocess.check_output(
            [str(args.reference.resolve()), "--input-status", raw.hex()],
            text=True, timeout=args.timeout).strip()
        if status != required:
            raise ValueError(f"{case_id}: expected {required}, got {status}")
        if status == "defined":
            result = subprocess.run([str(args.reference.resolve()), str(args.model), raw.hex()],
                                    capture_output=True, text=True, check=True, timeout=args.timeout)
            prefix = []
            for point in json.loads(result.stdout)["checkpoints"]:
                if point["name"].startswith("tensor."):
                    prefix.append(point)
                    if point["name"] == "tensor.24":
                        break
            names = [f"tensor.{i}" for i in range(15, 25)]
            if [point["name"] for point in prefix] != names:
                raise ValueError("incomplete official preprocessing tensor observations")
            sdk = [point for point in actual if point["name"] in names]
            compare(prefix, sdk, case_id)
            record.update(official_status="returned", compared_through="tensor.24",
                          included_in_numeric_baseline=False, preprocessing_bits_equal=True)
        else:
            record.update(official_status=status, included_in_numeric_baseline=False)
        records.append(record)
    result = {"reference_binary_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
              "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(), "cases": records}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"PASS: {len(records)} edge cases recorded; finite SDK outputs; defined official paths compared bit-for-bit")


if __name__ == "__main__":
    main()
