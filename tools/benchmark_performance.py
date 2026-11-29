#!/usr/bin/env python3
"""Benchmark the delivered SDK and the pinned official release in native processes."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import struct
import subprocess
import sys
import sysconfig
import urllib.request

from prepare_reference import MODEL_SHA256, MODEL_URL
from public_reference import LIBRARY_SHA256


HEADERS = {
    "mediapipe/tasks/c/text/language_detector/language_detector.h": "612e1afe122098237371cecd9cbcb45b0752a539",
    "mediapipe/tasks/c/core/base_options.h": "475105015955e9d7337c405575e9f87ca08258b4",
    "mediapipe/tasks/c/components/processors/classifier_options.h": "e9cee9594f1e00018658247a7612e02fd3a44698",
    "mediapipe/tasks/c/core/mp_status.h": "06badf8ced9cc9f80f55f8d4fe6eea8ca53cb9b3",
}
NAMES = {"sdk": "SDK 原生 C ABI", "official": "官方原生公开 C API", "interpreter": "官方 TFLite＋XNNPACK 直接执行"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(args):
    return subprocess.check_output(args, text=True).strip()


def prepare_headers(directory):
    for path, expected in HEADERS.items():
        target = directory / path
        raw = target.read_bytes().rstrip(b"\n") + b"\n" if target.exists() else None
        if raw is None:
            url = f"https://raw.githubusercontent.com/google-ai-edge/mediapipe/v1.2.3/{path}"
            with urllib.request.urlopen(url, timeout=30) as response:
                raw = response.read()
        blob_hash = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if blob_hash != expected:
            raise ValueError(f"official header differs from pinned Git blob: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)


def write_samples(source, target, seed):
    data = json.loads(source.read_text())
    samples = data["samples"][:]
    if len(samples) != 160 or not all(s["strict_match"] for s in samples):
        raise ValueError("performance inputs must come from the successful 160-case strict comparison")
    random.Random(seed).shuffle(samples)
    blob = bytearray(b"LPERF1\0\0") + struct.pack("<I", len(samples))
    for sample in samples:
        blob.extend(struct.pack("<I", sample["characters"]))
        for value in (sample["text"], sample["official"][0]["language"]):
            raw = value.encode("utf-8")
            blob.extend(struct.pack("<I", len(raw)) + raw)
        blob.extend(struct.pack("<I", int(sample["official"][0]["float32_hex"], 16)))
    target.write_bytes(blob)
    return {"samples": len(samples), "first_sample_id": samples[0]["id"],
            "characters": sorted({s["characters"] for s in samples}),
            "input_order_seed": seed, "source_sha256": digest(source), "fixture_sha256": digest(target)}


def aggregate(trials):
    output = {}
    for mode in NAMES:
        group = [t for t in trials if t["backend"] == mode]
        median = lambda values: statistics.median(values)
        saturated = {key: median(t["saturated"][key] for t in group) for key in (
            "wall_us_per_call", "cpu_us_per_call", "calls_per_second", "cpu_percent_one_core",
            "user_cpu_seconds", "system_cpu_seconds")}
        saturated["wall_us_min"] = min(t["saturated"]["wall_us_per_call"] for t in group)
        saturated["wall_us_max"] = max(t["saturated"]["wall_us_per_call"] for t in group)
        latencies = []
        for characters in sorted({row["characters"] for t in group for row in t["latency_by_characters"]}):
            rows = [row for t in group for row in t["latency_by_characters"] if row["characters"] == characters]
            latencies.append({"characters": characters, "total_calls": sum(row["calls"] for row in rows),
                              **{key: median(row[key] for row in rows) for key in ("mean_us", "p50_us", "p95_us", "p99_us")}})
        output[mode] = {
            "saturated": saturated, "latency_by_characters": latencies,
            "warm_memory": {key: median(t["warm_memory"][key] for t in group) for key in (
                "rss_bytes", "physical_footprint_bytes", "peak_rss_bytes", "threads")},
            "warm_delta_rss_bytes": median(t["warm_memory"]["rss_bytes"]-t["baseline_memory"]["rss_bytes"] for t in group),
            "warm_delta_footprint_bytes": median(t["warm_memory"]["physical_footprint_bytes"]-t["baseline_memory"]["physical_footprint_bytes"] for t in group),
            "startup": {key: median(t[key] for t in group) for key in ("library_load_ms", "create_ms", "first_call_us")},
            "paced": next(t["paced"] for t in group if t["paced"]),
            "idle_cpu_percent": next(t["idle"]["cpu_percent_one_core"] for t in group if t["idle"]),
        }
    return output


def render(report):
    summary = report["summary"]
    sdk = summary["sdk"]["saturated"]
    official = summary["official"]["saturated"]
    lines = ["# 推理性能与进程资源对比", "",
             f"北京时间：{report['tested_at_beijing']}。环境：macOS {report['environment']['macos']}，{report['environment']['cpu']}，{report['environment']['logical_cpus']} 个逻辑 CPU。", "",
             f"160 条相同输入下，SDK 的满负载平均耗时为 {sdk['wall_us_per_call']:.2f} µs／次，官方原生公开接口为 {official['wall_us_per_call']:.2f} µs／次，SDK 吞吐约为其 {official['wall_us_per_call']/sdk['wall_us_per_call']:.2f} 倍。每个独立进程计时前，160 条标签和 float32 置信度都必须逐位通过。", "",
             "## 测量口径", "",
             f"- 每种后端运行 {report['rounds']} 个独立原生进程，后端顺序按种子 {report['execution_order_seed']} 交错；吞吐、分长度延迟、内存和初始化报告各轮中位数。定频／空闲测量只在第一轮进行，原始各轮结果保存在 JSON。",
             "- 输入来自已通过精度验收的 160 条文本，覆盖 8 种语言、20 种长度、1～10,240 个 Unicode 码点，顺序固定随机打乱。UTF-8 字节和输入准备在计时外完成。",
             "- 每个进程先完成逐位预检、预热 2,000 次，再连续测量至少 1 秒吞吐；每个长度每轮测 1,024 次单次延迟。P50／P95 是各轮分位数的中位数。",
             "- SDK 使用已交付 Release 动态库的 C ABI。官方公开 C API 包含 MediaPipe 图调度、Top-1 后处理和结果释放；直接引擎使用同一官方动态库、单线程 TFLite 和默认单线程 XNNPACK，计入字符串张量复制、Invoke 和 Top-1 扫描。直接引擎作为分层诊断，不等同于公开接口。",
             "- CPU 时间来自进程 getrusage 的用户态＋内核态时间，包含其全部线程；CPU 占用＝CPU 时间／墙钟时间×100%，一个核心满载为 100%。满负载 CPU 百分比本身不表示每次推理成本，需同时看 CPU µs／次。",
             "- RSS 包含原生测试进程及共享驻留页，不是模型独占内存；另列 Mach phys_footprint 记账值和相对加载前的增量。测试进程不包含 Python。初始化为新进程、文件缓存已热，不代表磁盘冷启动。",
             "- 未固定核心或修改系统功耗配置；处于交流电供电，测试前后热状态和负载记录在 JSON。结果只代表本机，不能直接外推眼镜端 CPU。", "",
             "## 满负载吞吐与 CPU 成本", "",
             "| 路径 | 平均耗时 µs／次 | 吞吐 次／秒 | CPU µs／次 | 进程 CPU |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for mode, title in NAMES.items():
        x = summary[mode]["saturated"]
        lines.append(f"| {title} | {x['wall_us_per_call']:.2f} | {x['calls_per_second']:,.0f} | {x['cpu_us_per_call']:.2f} | {x['cpu_percent_one_core']:.1f}% |")
    engine = summary["interpreter"]["saturated"]
    lines += ["", f"SDK 对比官方直接引擎的混合输入吞吐为 {engine['wall_us_per_call']/sdk['wall_us_per_call']:.2f} 倍，差距明显小于完整接口的 {official['wall_us_per_call']/sdk['wall_us_per_call']:.2f} 倍。短文本的官方直接引擎更快，详见分长度表；完整接口层包含图调度、结果管理及线程切换等额外工作。"]
    lines += ["", "## 相同请求频率的实际 CPU 占用", "",
              "每个频率测量 3 秒，按同一输入序列处理；两次调用之间用定时休眠，不忙等。百分比包含调度／唤醒开销。", "",
              "| 路径 | 100 次／秒 | 1,000 次／秒 | 空闲时 CPU | 超过一个周期的迟到启动 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for mode, title in NAMES.items():
        x = summary[mode]
        paced = {v["target_calls_per_second"]: v for v in x["paced"]}
        lines.append(f"| {title} | {paced[100]['measurement']['cpu_percent_one_core']:.3f}% | {paced[1000]['measurement']['cpu_percent_one_core']:.3f}% | {x['idle_cpu_percent']:.3f}% | {sum(p['late_starts_over_one_period'] for p in x['paced'])} |")
    control = {p["target_calls_per_second"]: p for p in report["timer_control"]["paced"]}
    lines += [f"| 纯定时唤醒对照，无推理 | {control[100]['measurement']['cpu_percent_one_core']:.3f}% | {control[1000]['measurement']['cpu_percent_one_core']:.3f}% | {report['timer_control']['idle']['cpu_percent_one_core']:.3f}% | {sum(p['late_starts_over_one_period'] for p in control.values())} |", "",
              "固定频率的 CPU 数据是包含唤醒成本的实测值，不由满载耗时线性推算，也未直接扣除空循环对照。间歇运行时的核心分配和频率未采集，不对其具体原因作断言。", "",
              "| 路径 | 100 次／秒时的平均调用耗时 µs | 1,000 次／秒时的平均调用耗时 µs |", "| --- | ---: | ---: |"]
    for mode, title in NAMES.items():
        p = {v["target_calls_per_second"]: v for v in summary[mode]["paced"]}
        lines.append(f"| {title} | {p[100]['mean_inference_wall_us']:.2f} | {p[1000]['mean_inference_wall_us']:.2f} |")
    lines += ["", "## 预热后的原生进程内存", "",
              "单位为 MiB（1 MiB＝1,048,576 字节），增量相对同一进程加载推理库之前。线程数含空闲线程，不代表同时占满的核心数。", "",
              "| 路径 | RSS | RSS 增量 | 物理 footprint | footprint 增量 | 线程数 |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for mode, title in NAMES.items():
        x = summary[mode]; m = x["warm_memory"]; mib = 1048576
        lines.append(f"| {title} | {m['rss_bytes']/mib:.2f} | {x['warm_delta_rss_bytes']/mib:.2f} | {m['physical_footprint_bytes']/mib:.2f} | {x['warm_delta_footprint_bytes']/mib:.2f} | {m['threads']:.0f} |")
    lines += ["", "## 不同长度的延迟", "",
              "字符数按 Unicode 码点计算，每个长度均覆盖 8 种语言。每格为 P50／P95，单位 µs。", "",
              "| 字符数 | SDK | 官方公开 C API | 官方直接引擎 |", "| ---: | ---: | ---: | ---: |"]
    for index, row in enumerate(summary["sdk"]["latency_by_characters"]):
        cells = [summary[mode]["latency_by_characters"][index] for mode in NAMES]
        lines.append(f"| {row['characters']} | " + " | ".join(f"{v['p50_us']:.2f}／{v['p95_us']:.2f}" for v in cells) + " |")
    lines += ["", "## 初始化与首次推理", "",
              f"首次输入为 `{report['inputs']['first_sample_id']}`，每个后端相同；初始化和首次推理不计入稳态吞吐。", "",
              "| 路径 | 动态库加载 ms | 创建实例 ms | 首次推理 µs |", "| --- | ---: | ---: | ---: |"]
    for mode, title in NAMES.items():
        x = summary[mode]["startup"]
        lines.append(f"| {title} | {x['library_load_ms']:.3f} | {x['create_ms']:.3f} | {x['first_call_us']:.2f} |")
    lines += ["", "## 库文件体积", "",
              "| 文件 | 大小 MiB |", "| --- | ---: |",
              f"| SDK 动态库 | {report['binaries']['sdk']['size_bytes']/1048576:.2f} |",
              f"| 官方 libmediapipe.dylib | {report['binaries']['official']['size_bytes']/1048576:.2f} |", "",
              "SDK 固定为这一语言模型，官方动态库包含更多 MediaPipe 功能，打包范围不同；文件体积不等于驻留内存或模型计算成本。", "",
              "## 复现", "",
              "在仓库根目录构建、安装 SDK 并运行离线测量。", "",
              "```sh",
              "cmake -S . -B .tmp/build -DCMAKE_BUILD_TYPE=Release",
              "cmake --build .tmp/build --parallel",
              "cmake --install .tmp/build --prefix dist/macos-arm64",
              "uv venv --python 3.13 .tmp/performance-comparison/venv",
              "UV_CACHE_DIR=.tmp/performance-comparison/uv-cache uv pip install \\",
              "  --python .tmp/performance-comparison/venv/bin/python mediapipe==1.2.3",
              "PYTHONDONTWRITEBYTECODE=1 .tmp/performance-comparison/venv/bin/python tools/benchmark_performance.py",
              "```", "",
              f"将固定模型保存到 `models/language_detector.tflite`。工具核对模型摘要，并下载、校验离线测量所需的四份官方 C 头文件。[固定模型]({MODEL_URL})", "",
              "配套 JSON 报告记录 CPU 时间、上下文切换计数、内存快照、编译参数和二进制摘要。[官方 C 接口声明](https://github.com/google-ai-edge/mediapipe/blob/v1.2.3/mediapipe/tasks/c/text/language_detector/language_detector.h)", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path(".tmp/performance-comparison"))
    parser.add_argument("--sdk-library", type=Path, default=Path("dist/macos-arm64/lib/liblangid.0.1.0.dylib"))
    parser.add_argument("--official-library", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/language_detector.tflite"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--json-output", type=Path, default=Path("tests/performance_report.json"))
    parser.add_argument("--report-output", type=Path, default=Path("docs/performance.md"))
    args = parser.parse_args()
    if platform.system() != "Darwin" or args.rounds < 3:
        parser.error("this native benchmark requires macOS and at least three rounds")
    if importlib.metadata.version("mediapipe") != "1.2.3":
        raise ValueError("benchmark requires mediapipe==1.2.3")
    official = args.official_library or Path(sysconfig.get_paths()["purelib"]) / "mediapipe/tasks/c/libmediapipe.dylib"
    if digest(official) != LIBRARY_SHA256 or digest(args.model) != MODEL_SHA256:
        raise ValueError("official library or model differs from the frozen artifacts")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    headers = args.work_dir / "headers"
    prepare_headers(headers)
    executable = args.work_dir / "benchmark_native"
    compile_command = ["c++", "-std=c++17", "-O3", "-fno-fast-math", "-ffp-contract=off", "-Wall", "-Wextra", "-Wpedantic",
                       "-Iinclude", f"-I{headers}", "tools/benchmark_native.cc", "-o", str(executable)]
    subprocess.run(compile_command, check=True)
    comparison = Path("tests/public_api_comparison.json")
    if not comparison.is_file():
        comparison = args.work_dir / "public_api_comparison.json"
        subprocess.run([sys.executable, str(Path(__file__).with_name("compare_public_api.py")),
                        "--sdk-library", str(args.sdk_library), "--model", str(args.model),
                        "--json-output", str(comparison),
                        "--report-output", str(args.work_dir / "public-api-comparison.md")], check=True)
    inputs = write_samples(comparison, args.work_dir / "samples.bin", 99123)
    before_thermal = command(["pmset", "-g", "therm"])
    before_load = os.getloadavg()
    trials = []
    rng = random.Random(55267)
    for round_index in range(args.rounds):
        order = list(NAMES)
        rng.shuffle(order)
        for mode in order:
            print(f"Measuring round {round_index+1}/{args.rounds}: {mode}", flush=True)
            library = args.sdk_library if mode == "sdk" else official
            completed = subprocess.run([str(executable.resolve()), mode, str(library.resolve()), str(args.model.resolve()),
                                        str((args.work_dir / "samples.bin").resolve()), str(Path("tests/labels.txt").resolve()),
                                        "3" if round_index == 0 else "0"],
                                       check=True, capture_output=True, text=True, timeout=60)
            result = json.loads(completed.stdout)
            result.update(round=round_index+1, runtime_stderr=completed.stderr)
            trials.append(result)
    print("Measuring timer-only control", flush=True)
    completed = subprocess.run([str(executable.resolve()), "timer", str(args.sdk_library.resolve()), str(args.model.resolve()),
                                str((args.work_dir / "samples.bin").resolve()), str(Path("tests/labels.txt").resolve()), "3"],
                               check=True, capture_output=True, text=True, timeout=60)
    timer_control = json.loads(completed.stdout)
    report = {
        "format_version": 1,
        "tested_at_beijing": command(["env", "TZ=Asia/Shanghai", "date", "+%Y-%m-%d %H:%M"]),
        "environment": {"system": platform.system(), "machine": platform.machine(),
                        "macos": command(["sw_vers", "-productVersion"]), "os_build": command(["sw_vers", "-buildVersion"]),
                        "cpu": command(["sysctl", "-n", "machdep.cpu.brand_string"]), "logical_cpus": os.cpu_count(),
                        "memory_bytes": int(command(["sysctl", "-n", "hw.memsize"])),
                        "power": command(["pmset", "-g", "batt"]), "thermal_before": before_thermal,
                        "thermal_after": command(["pmset", "-g", "therm"]),
                        "load_average_before": before_load, "load_average_after": os.getloadavg(),
                        "compiler": command(["c++", "--version"]).splitlines()[0]},
        "rounds": args.rounds, "execution_order_seed": 55267, "inputs": inputs,
        "measurement": {"driver": "native C++17, no Python inside timed processes", "warmup_calls": 2000,
                        "saturated_seconds_per_round": 1, "latency_calls_per_length_per_round": 1024,
                        "paced_seconds": 3, "paced_rates": [100, 1000], "paced_rounds": 1,
                        "cpu_percent_definition": "100 * process user+system CPU seconds / wall seconds; one core=100%",
                        "clock": "std::chrono::steady_clock", "cpu_clock": "getrusage(RUSAGE_SELF), all process threads",
                        "memory": "Mach resident_size and phys_footprint; includes harness and resident shared pages",
                        "correctness": "each process verifies all 160 labels and float32 confidence bits before timing",
                        "aggregation": "median across independent rounds; latency percentiles are medians of per-round percentiles",
                        "compile_command": compile_command},
        "binaries": {"sdk": {"path": str(args.sdk_library), "sha256": digest(args.sdk_library), "size_bytes": args.sdk_library.stat().st_size},
                     "official": {"package": "mediapipe==1.2.3", "sha256": digest(official), "size_bytes": official.stat().st_size},
                     "model_sha256": digest(args.model), "benchmark_driver_sha256": digest(executable),
                     "benchmark_source_sha256": digest(Path("tools/benchmark_native.cc"))},
        "official_header_git_blobs": HEADERS,
        "summary": aggregate(trials), "trials": trials, "timer_control": timer_control,
    }
    for path in (args.json_output, args.report_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    args.report_output.write_text(render(report))
    print(json.dumps({mode: data["saturated"] for mode, data in report["summary"].items()}, ensure_ascii=False), flush=True)
    print(f"JSON: {args.json_output}; report: {args.report_output}")


if __name__ == "__main__":
    main()
