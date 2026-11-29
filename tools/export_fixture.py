#!/usr/bin/env python3
"""Convert the golden JSON to an exact compact fixture read with the C++ standard library."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

from validate_benchmark import validate_corpus

def render(data, labels):
    validate_corpus(data)
    blob = bytearray(b"LGIDFX2\0")

    def u32(value):
        blob.extend(struct.pack("<I", value))

    def string(value):
        raw = value.encode() if isinstance(value, str) else value
        u32(len(raw))
        blob.extend(raw)

    provenance = data["provenance"]
    for key in ("system", "machine", "compiler", "system_build", "cpu"):
        value = provenance.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing golden environment field: {key}")
        string(value)
    u32(len(labels))
    for label in labels:
        string(label)
    descriptors = {}
    for sample in data["samples"]:
        for cp in sample["checkpoints"]:
            key = (cp["name"], cp["type"], tuple(cp["shape"]))
            if key not in descriptors:
                descriptors[key] = len(descriptors)
    u32(len(descriptors))
    for name, kind, shape in descriptors:
        string(name)
        string(kind)
        u32(len(shape))
        for dim in shape:
            u32(dim)
    u32(len(data["samples"]))
    for sample in data["samples"]:
        string(sample["id"])
        string(bytes.fromhex(sample["input_hex"]))
        u32(len(sample["checkpoints"]))
        for cp in sample["checkpoints"]:
            u32(descriptors[(cp["name"], cp["type"], tuple(cp["shape"]))])
            string(bytes.fromhex(cp["bits"]))
    return bytes(blob)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("tests/benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("tests/benchmark.fixture"))
    parser.add_argument("--labels", type=Path, default=Path("tests/labels.txt"))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = render(json.loads(args.benchmark.read_text()), args.labels.read_text().splitlines())
    if args.check:
        if args.output.read_bytes() != result:
            raise ValueError("binary fixture does not match the golden JSON")
    else:
        args.output.write_bytes(result)
    print(f"{'Verified' if args.check else 'Wrote'} {len(result)} fixture bytes; SHA-256 {hashlib.sha256(result).hexdigest()}")


if __name__ == "__main__":
    main()
