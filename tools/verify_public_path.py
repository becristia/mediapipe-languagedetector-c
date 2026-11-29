#!/usr/bin/env python3
"""Differential validation against the real release CPU path, with zero tolerance."""

import argparse
from datetime import datetime
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import platform
import random
import shlex
import struct
import subprocess
from zoneinfo import ZoneInfo

from compare_traces import compare
from prepare_reference import MODEL_SHA256
from probe_edge_cases import EDGE_CASES
from public_reference import LIBRARY_SHA256, PublicReference
from validate_benchmark import validate_corpus


def run_sdk(runner, raw):
    completed = subprocess.run([str(runner.resolve()), raw.hex()], check=True,
                               capture_output=True, text=True, timeout=10)
    return json.loads(completed.stdout)["checkpoints"]


def runner_build_info(runner):
    output = subprocess.check_output([str(runner.resolve()), "--build-info"],
                                     text=True, timeout=10)
    compiler, config, flags, *options = output.splitlines()
    if not compiler or not options:
        raise ValueError("runner lacks SDK build metadata")
    options = shlex.split(flags) + options
    return {"compiler": compiler, "sdk_build_type": config or "unspecified",
            "sdk_cmake_options": options,
            "sdk_floating_options": [o for o in options if o.startswith(
                ("-O", "-ff", "-fno-fast-math", "/O", "/fp:"))]}


def random_inputs(seed, count):
    rng = random.Random(seed)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \t\n\0!.,?-éÉñÑüÜß中文测试日本語こんにちは한국어안녕РусскийПРИВЕТالعربيةمرحباहिन्दीสวัสดี😀🚀🌍"
    for i in range(count):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(181)))
        if i % 5 == 0:
            position = rng.randrange(len(text) + 1)
            text = text[:position] + rng.choice("İÅΩ") + text[position:]
        yield f"random_{i:04d}", text.encode("utf-8")


def edge_worker(pipe, model, work_dir):
    try:
        reference = PublicReference(model, work_dir)
        try:
            pipe.send(("ready", None))
            raw = pipe.recv_bytes()
            status = reference.input_status(raw)
            points = reference.checkpoints(raw) if status == "defined" else None
        finally:
            reference.close()
        pipe.send(("result", (status, points)))
    except Exception as error:
        pipe.send(("error", str(error)))
    finally:
        pipe.close()


def receive_edge(pipe, phase, timeout, expected_kind):
    if not pipe.poll(timeout):
        raise TimeoutError(f"official {phase} timed out after {timeout:g}s")
    try:
        kind, value = pipe.recv()
    except EOFError as error:
        raise RuntimeError(f"official worker exited during {phase}") from error
    if kind != expected_kind:
        raise RuntimeError(f"official {phase} failed: {value}")
    return value


def inspect_edge(model, work_dir, raw):
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    worker = context.Process(target=edge_worker, args=(child, model, work_dir))
    with parent:
        worker.start()
        child.close()
        try:
            receive_edge(parent, "initialization", 60, "ready")
            parent.send_bytes(raw)
            result = receive_edge(parent, "input check", 2, "result")
            worker.join(5)
            if worker.exitcode != 0:
                raise RuntimeError(f"official worker did not exit cleanly: {worker.exitcode}")
            return result
        finally:
            if worker.is_alive():
                worker.terminate()
            worker.join()


def is_release_checkpoint(cp):
    return cp["name"].startswith(("tensor.", "node.7.", "node.8.", "node.9.", "node.10."))


def probe_edges(args):
    report = {"official_library_sha256": LIBRARY_SHA256, "status": "failed", "cases": []}
    for case_id, raw, required in EDGE_CASES:
        record = {"id": case_id, "input_hex": raw.hex()}
        report["cases"].append(record)
        try:
            actual = run_sdk(args.runner, raw)
            scores = struct.unpack("<111f", bytes.fromhex(actual[-1]["bits"]))
            if not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
                raise ValueError("invalid SDK probability")
            record["sdk_status"] = "returned_finite_probabilities"
            status, expected = inspect_edge(args.model, args.work_dir / "edge-reference", raw)
            if status != required:
                raise ValueError(f"expected official status {required}, got {status}")
            if status == "defined":
                observed = [cp for cp in actual if is_release_checkpoint(cp)]
                compare(expected, observed, case_id)
                record.update(official_status="returned", included_in_numeric_baseline=True, all_bits_equal=True)
            else:
                record.update(official_status=status, included_in_numeric_baseline=False)
        except Exception as error:
            record["error"] = str(error)
            args.edge_report.write_text(json.dumps(report, indent=2) + "\n")
            raise
    report["status"] = "passed"
    args.edge_report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {len(EDGE_CASES)} isolated edge probes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/language_detector.tflite"))
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--preprocessing-benchmark", type=Path, default=Path("tests/benchmark.json"))
    parser.add_argument("--benchmark-output", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42042)
    parser.add_argument("--edge-report", type=Path)
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count must be non-negative")
    frozen = json.loads(args.preprocessing_benchmark.read_text())
    validate_corpus(frozen)
    published = "official_library_sha256" in frozen["provenance"]
    if published and frozen["provenance"]["official_library_sha256"] != LIBRARY_SHA256:
        raise ValueError("frozen release library SHA-256 differs")
    build_info = runner_build_info(args.runner)
    reference = PublicReference(args.model, args.work_dir)
    if published:
        identity = {"system": platform.system(), "machine": platform.machine(), "cpu": reference.cpu,
                    "system_build": reference.system_build, "compiler": build_info["compiler"]}
        for key, actual in identity.items():
            if frozen["provenance"].get(key) != actual:
                reference.close()
                raise ValueError(f"frozen environment differs: {key}")
    checked = graph_tensors = public_checked = c_string_cases = 0
    digest = hashlib.sha256()
    samples = []
    nul_cases = []

    def validate(case_id, raw, prefix=None):
        nonlocal checked, graph_tensors, public_checked, c_string_cases
        expected = reference.checkpoints(raw)
        repeat = reference.checkpoints(raw)
        compare(expected, repeat, case_id + "_official_repeat")
        actual = run_sdk(args.runner, raw)
        if prefix is not None:
            # Preserve the independently instrumented official Unicode/token/
            # embedding observations. Validate every original tensor against
            # the release binary before reusing any earlier observations.
            old_tensors = [cp for cp in prefix if cp["name"].startswith("tensor.")]
            compare(expected[:10], old_tensors, case_id + "_preprocessing_provenance")
            golden = prefix + expected[10:]
            compare(golden, actual, case_id)
            samples.append({"id": case_id, "input_hex": raw.hex(), "checkpoints": golden,
                            "top3_indices": sorted(range(111), key=lambda i: -struct.unpack_from("<f", bytes.fromhex(expected[-1]["bits"]), i*4)[0])[:3]})
            checked += len(golden)
        else:
            observed = [cp for cp in actual if is_release_checkpoint(cp)]
            compare(expected, observed, case_id)
            checked += len(expected)
        graph_tensors += 14
        scores = bytes.fromhex(expected[-1]["bits"])
        digest.update(raw)
        digest.update(scores)
        text = raw.decode("utf-8")
        public = reference.public_scores(text)
        if public != reference.public_scores(text):
            raise AssertionError(case_id + ": public API is not repeatable")
        if b"\0" in raw:
            # The official public C wrapper receives const char* without a
            # length. Its model input ends at NUL; the SDK's explicit-length
            # contract and the native string-tensor oracle preserve all bytes.
            prefix_raw = raw.split(b"\0", 1)[0]
            if reference.original.invoke(prefix_raw) != public:
                raise AssertionError(case_id + ": unexpected public C-string semantics")
            c_string_cases += 1
            nul_cases.append({"id": case_id, "input_hex": raw.hex(),
                              "public_model_input_hex": prefix_raw.hex(),
                              "full_input_checked_against_native_string_tensor": True})
        else:
            if scores != public:
                compare([expected[-1]], [{**expected[-1], "bits": public.hex()}], case_id + "_public_api")
            public_checked += 1

    try:
        for case in frozen["samples"]:
            end = next(i for i, cp in enumerate(case["checkpoints"]) if cp["name"] == "tensor.24")
            validate(case["id"], bytes.fromhex(case["input_hex"]), case["checkpoints"][:end+1])
            if published:
                compare(case["checkpoints"], samples[-1]["checkpoints"], case["id"] + "_frozen")
                if case["top3_indices"] != samples[-1]["top3_indices"]:
                    raise ValueError(case["id"] + ": frozen Top-3 differs")
        for case_id, raw in random_inputs(args.seed, args.count):
            validate(case_id, raw)
    finally:
        reference.close()

    provenance = {
        "system": platform.system(), "machine": platform.machine(),
        "cpu": reference.cpu,
        "system_release": platform.release(),
        "system_build": reference.system_build,
        **build_info,
        "official_release_compiler_options": "not exposed by the wheel; execution and outputs measured directly",
        "official_package": "mediapipe==1.2.3", "official_library_sha256": LIBRARY_SHA256,
        "official_graph": "CPU XNNPACK; original and observed models compared on every sample",
        "observed_model_sha256": reference.observed_sha256,
        "actual_symbols": reference.symbols,
        "preprocessing_provenance": frozen["provenance"].get("preprocessing_provenance", frozen["provenance"]),
        "observed_checkpoints": "graph tensors, packed input scale/zero-point/bytes, Softmax max/exponentials/sum/reciprocal",
        "derived_audits": "exact arbitrary-precision integer dots/row sums/zero-point correction and binary32 scale product from official packed bytes and original weights; not observed GEMM registers",
    }
    if args.edge_report:
        probe_edges(args)
    if args.benchmark_output:
        args.benchmark_output.write_text(json.dumps({
            "format_version": 1, "model_sha256": MODEL_SHA256,
            "provenance": provenance, "samples": samples}, ensure_ascii=False, indent=2) + "\n")
    report = {
        "tested_at_beijing": datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M"),
        "seed": args.seed, "golden_samples": len(samples), "random_samples": args.count,
        "model_sha256": MODEL_SHA256,
        "compared_checkpoints": checked, "compared_graph_tensors": graph_tensors,
        "bit_mismatches": 0, "repeatable": True,
        "public_api_full_probability_vectors": public_checked,
        "embedded_nul_native_tensor_cases": c_string_cases,
        "c_string_boundary_cases": nul_cases,
        "result_digest": digest.hexdigest(),
        "official_library_sha256": LIBRARY_SHA256,
        "runner_binary_sha256": hashlib.sha256(args.runner.read_bytes()).hexdigest(),
        "provenance": provenance,
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"PASS: {len(samples)} golden + {args.count} random samples; {checked} checkpoints; "
          f"{public_checked} full public API vectors; zero differing bits")


if __name__ == "__main__":
    main()
