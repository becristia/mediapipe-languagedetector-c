#!/usr/bin/env python3
"""Fetch, verify and patch the pinned sources used only by the offline oracle."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


ARCHIVES = {
    "mediapipe": (
        "https://codeload.github.com/google-ai-edge/mediapipe/tar.gz/refs/tags/v1.2.3",
        "f61f5e5f1cd291489d20410e83f635e02066e2adf7e2a68e062d0e3c2d5316b5",
        "mediapipe-1.2.3",
    ),
    "litert": (
        "https://codeload.github.com/google-ai-edge/LiteRT/tar.gz/refs/tags/v2.3.0",
        "ec32db733e93501c693a8ab99e413c2d5d746dee7d452a8d6912046d7bc5c04e",
        "LiteRT-2.3.0",
    ),
    "tensorflow": (
        "https://codeload.github.com/tensorflow/tensorflow/tar.gz/5c0b7a5946f0f485e3a532b2a00e03f42a6e14c1",
        "7bf06cfd5ff9b462b1b25ca4dc3613fa5e3847fd8e291ff0a8de2ca5a812590a",
        "tensorflow-5c0b7a5946f0f485e3a532b2a00e03f42a6e14c1",
    ),
}
PATCHES = (
    "litert_rules_python_and_strict_deps.diff",
    "litert_custom_ops.diff",
    "litert_internal_fbs_fix.diff",
)
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/language_detector/language_detector/float32/1/language_detector.tflite"
MODEL_SHA256 = "7db4f23dfe1ad8966b050b419a865da451143fd43eb6b606a256aadeeb1e5417"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fetch(url, destination, expected, proxy):
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError(f"cached file digest mismatch: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = ["curl", "--fail", "--location", "--show-error", "--silent", "--max-time", "300"]
    if proxy:
        command += ["--proxy", proxy]
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        partial = Path(temp) / "download"
        subprocess.run(command + [url, "--output", str(partial)], check=True)
        if digest(partial) != expected:
            raise ValueError(f"download digest mismatch: {url}")
        partial.replace(destination)



def unpack(archive, destination):
    destination = destination.resolve()
    with tarfile.open(archive) as bundle:
        for member in bundle.getmembers():
            path = (destination / member.name).resolve()
            if os.path.commonpath([destination, path]) != str(destination):
                raise ValueError(f"unsafe archive path: {member.name}")
            if member.issym() or member.islnk():
                target = ((path.parent if member.issym() else destination) / member.linkname).resolve()
                if os.path.commonpath([destination, target]) != str(destination):
                    raise ValueError(f"unsafe archive link: {member.name}")
            elif not (member.isfile() or member.isdir()):
                raise ValueError(f"unsupported archive member: {member.name}")
        if hasattr(tarfile, "data_filter"):
            bundle.extractall(destination, filter="data")
        else:
            bundle.extractall(destination)


def source_tree(root):
    entries = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            value = ("link", os.readlink(path))
        elif path.is_dir():
            value = ("directory", "")
        elif path.is_file():
            value = ("file", digest(path))
        else:
            raise ValueError(f"unexpected source entry: {relative}")
        entries[relative] = value
    return entries


def prepare_sources(work, proxy=None, cached_only=False):
    work = work.resolve()
    downloads = work / "downloads"
    sources = work / "sources"
    records = {}
    for name, (url, expected, directory) in ARCHIVES.items():
        archive = downloads / f"{name}-pinned.tar.gz"
        if cached_only and not archive.is_file():
            raise ValueError(f"missing verified source archive: {archive}")
        fetch(url, archive, expected, proxy)
        records[name] = {"url": url, "sha256": expected, "directory": directory}
    model = downloads / "language_detector.tflite"
    if cached_only and not model.is_file():
        raise ValueError("missing reference model")
    fetch(MODEL_URL, model, MODEL_SHA256, proxy)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        staging = Path(temporary)
        clean = staging / "sources"
        for name in ARCHIVES:
            unpack(downloads / f"{name}-pinned.tar.gz", clean)
        patches = []
        for name in PATCHES:
            patch = clean / ARCHIVES["mediapipe"][2] / "third_party" / name
            subprocess.run(["patch", "-p1", "--forward", "--batch", "-i", str(patch)],
                           cwd=clean / ARCHIVES["litert"][2], check=True, stdout=subprocess.DEVNULL)
            patches.append({"file": name, "sha256": digest(patch)})
        records["patches"] = patches
        observations = work / "observations.json"
        if observations.exists():
            subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("instrument_reference.py")),
                            "--work-dir", str(staging)], check=True, stdout=subprocess.DEVNULL)
            if json.loads(observations.read_text()) != json.loads((staging / "observations.json").read_text()):
                raise ValueError("observation manifest differs from the pinned sources")
        if not sources.exists():
            if cached_only or observations.exists():
                raise ValueError("prepared source tree is missing")
            try:
                clean.rename(sources)
            except OSError:
                if not sources.is_dir():
                    raise
            else:
                return records
        expected_tree = source_tree(clean)
        actual_tree = source_tree(sources)
        if expected_tree != actual_tree:
            names = sorted(expected_tree.keys() | actual_tree.keys())
            first = next(name for name in names if expected_tree.get(name) != actual_tree.get(name))
            raise ValueError(f"cached prepared source differs from pinned archive: {first}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path(".tmp/reference"))
    parser.add_argument("--proxy", help="Optional per-command proxy")
    args = parser.parse_args()
    work = args.work_dir.resolve()
    records = prepare_sources(work, args.proxy)
    for filename, value in (("sources.json", records), ("upstream_patches.json", records["patches"])):
        with tempfile.NamedTemporaryFile(mode="w", dir=work, delete=False) as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        Path(stream.name).replace(work / filename)
    print(f"Verified official sources and model in {work}")


if __name__ == "__main__":
    main()
