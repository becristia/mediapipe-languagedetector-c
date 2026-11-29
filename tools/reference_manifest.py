#!/usr/bin/env python3
"""Record source, dependency, compiler and system-library identities for an oracle."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess

from prepare_reference import prepare_sources


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def validate_dependencies(lock, dependencies):
    if dependencies != lock:
        wrong = [name for name in sorted(lock.keys() | dependencies.keys())
                 if lock.get(name) != dependencies.get(name)]
        raise ValueError(f"missing, unexpected or changed official dependencies: {', '.join(wrong)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path(".tmp/reference"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compiler", help="Confirm the compiler recorded in CMakeCache.txt")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    executable = work / "build/langid_reference"
    if platform.system() == "Windows":
        executable = executable.with_suffix(".exe")
    cache = {}
    for line in (work / "build/CMakeCache.txt").read_text().splitlines():
        if line.startswith("CMAKE_") and ":" in line and "=" in line:
            name, value = line.split("=", 1)
            cache[name.split(":", 1)[0]] = value
    compiler = cache.get("CMAKE_CXX_COMPILER")
    if not compiler:
        raise ValueError("cannot identify the official compiler")
    if args.compiler:
        override = Path(shutil.which(args.compiler) or args.compiler).resolve()
        if override != Path(shutil.which(compiler) or compiler).resolve():
            raise ValueError("compiler differs from the configured reference toolchain")
    compiler_version = subprocess.run(
        [compiler, "/Bv" if platform.system() == "Windows" and Path(compiler).stem.lower() == "cl" else "--version"],
        capture_output=True, text=True)
    banner = (compiler_version.stdout + compiler_version.stderr).strip().splitlines()[0]
    dependencies = {}
    for directory in sorted((work / "build").iterdir()):
        if (directory / ".git").exists():
            dirty = command(["git", "-C", str(directory), "diff", "--name-only", "HEAD", "--"]).splitlines()
            # The pinned LiteRT CMake build empties these two Eigen doc files.
            for name in dirty:
                if (directory.name != "eigen" or
                    name not in {"doc/CMakeLists.txt", "unsupported/doc/CMakeLists.txt"} or
                    (directory / name).read_bytes() != b""):
                    raise ValueError(f"modified reference dependency: {directory.name}/{name}")
            dependencies[directory.name] = command(["git", "-C", str(directory), "rev-parse", "HEAD"])
    lock = json.loads((Path(__file__).parent / "reference/dependencies.json").read_text())
    validate_dependencies(lock, dependencies)
    sources = prepare_sources(work, cached_only=True)
    result = {
        "system": platform.system(), "machine": platform.machine(),
        "system_release": platform.release(),
        "compiler": banner,
        "reference_cxx_standard": 20, "sdk_cxx_standard": 17,
        "floating_options": ["-fno-fast-math", "-ffp-contract=off"],
        "build_type": cache.get("CMAKE_BUILD_TYPE") or "unspecified", "threads": 1,
        "resolver": "tflite::ops::builtin::BuiltinRefOpResolver", "delegates": [],
        "sources": sources, "dependencies": dependencies,
        "reference_binary_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
        "floating_environment": json.loads(command([str(executable), "--environment"])),
    }
    if platform.system() == "Darwin":
        result["system_version"] = command(["sw_vers", "-productVersion"])
        result["system_build"] = command(["sw_vers", "-buildVersion"])
        result["system_libraries"] = command(["otool", "-L", str(executable)]).splitlines()[1:]
        result["sdk_version"] = command(["xcrun", "--show-sdk-version"])
    elif platform.system() == "Linux":
        result["system_libraries"] = command(["ldd", str(executable)]).splitlines()
        result["system_build"] = platform.version()
    elif platform.system() == "Windows":
        result["system_build"] = platform.version()
    observations = work / "observations.json"
    result["observations"] = json.loads(observations.read_text()) if observations.exists() else []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Recorded oracle identity in {args.output}")


if __name__ == "__main__":
    main()
