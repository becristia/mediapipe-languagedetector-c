#!/usr/bin/env python3
"""Seeded random comparison against the independent official CPU oracle."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess

from compare_traces import compare


def run(command, raw):
    result = subprocess.run(command + [raw.hex()], capture_output=True, text=True,
                            check=True, timeout=10)
    return json.loads(result.stdout)["checkpoints"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--runner", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42042)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    random_source = random.Random(args.seed)
    # These code points have width-preserving official lowercase mappings.
    # Width-changing/invalid sequences are covered separately as safety cases.
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \t\n\0!.,?-éÉñÑüÜß中文测试日本語こんにちは한국어안녕РусскийПРИВЕТالعربيةمرحباहिन्दीสวัสดี😀🚀🌍"
    reference = [str(args.reference.resolve()), str(args.model.resolve())]
    runner = [str(args.runner.resolve())]
    checkpoints = 0
    for index in range(args.count):
        text = "".join(random_source.choice(alphabet) for _ in range(random_source.randrange(181)))
        if index % 5 == 0:
            position = random_source.randrange(len(text) + 1)
            # Exactly one shrink-by-one mapping: the original tokenizer can
            # legally consume the lowercase string's terminating NUL byte.
            text = text[:position] + random_source.choice("İÅΩ") + text[position:]
        raw = text.encode("utf-8")
        expected = run(reference, raw)
        actual = run(runner, raw)
        compare(expected, actual, f"random_{index}_seed_{args.seed}_input_{raw.hex()}")
        checkpoints += len(expected)
    report = {"seed": args.seed, "samples": args.count,
              "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
              "reference_binary_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest(),
              "runner_binary_sha256": hashlib.sha256(args.runner.read_bytes()).hexdigest(),
              "checkpoints": checkpoints, "bit_mismatches": 0}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {args.count} random samples; {checkpoints} checkpoints; zero differing bits (seed {args.seed})")


if __name__ == "__main__":
    main()
