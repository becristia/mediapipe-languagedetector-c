"""Regression checks for the offline acceptance tools."""
import json
import io
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import prepare_reference
from prepare_reference import MODEL_SHA256
from public_reference import PublicReference, release_identity
from reference_manifest import validate_dependencies
from validate_benchmark import validate_corpus
from verify_public_path import probe_edges, receive_edge, runner_build_info


class OfflineValidationTest(unittest.TestCase):
    def test_golden_corpus(self):
        samples = [{"id": str(i), "input_hex": bytes([i]).hex()} for i in range(48)]
        data = {"format_version": 1, "model_sha256": MODEL_SHA256, "samples": samples}
        validate_corpus(data)
        invalid = [
            {"format_version": 2}, {"model_sha256": "0" * 64},
            {"samples": []}, {"samples": samples[:47]},
            {"samples": samples[:47] + [{**samples[-1], "id": "0"}]},
            {"samples": samples[:47] + [{**samples[-1], "input_hex": "00"}]},
        ]
        for change in invalid:
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                validate_corpus({**data, **change})

    def test_public_labels(self):
        labels = [str(i) for i in range(111)]
        items = [SimpleNamespace(language_code=label, probability=0.) for label in labels]
        rows = items
        ref = SimpleNamespace(model={"labels": labels},
                              public=SimpleNamespace(detect=lambda _: SimpleNamespace(languages=rows)))
        self.assertEqual(PublicReference.public_scores(ref, ""), bytes(444))
        extra = SimpleNamespace(language_code="extra", probability=0.)
        for rows in (items[1:], items + [items[0]], items[:-1] + [items[0]], items[:-1] + [extra]):
            with self.assertRaises(ValueError):
                PublicReference.public_scores(ref, "")

    def test_timeouts_fail_acceptance(self):
        pipe = SimpleNamespace(poll=lambda _: False)
        for phase in ("initialization", "input check"):
            with self.assertRaisesRegex(TimeoutError, phase):
                receive_edge(pipe, phase, 0., "ready")
        scores = [{"name": "tensor.28", "bits": bytes(444).hex()}]
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            args = SimpleNamespace(runner=work / "runner", model=work / "model",
                                   work_dir=work, edge_report=work / "edge.json")
            with patch("verify_public_path.run_sdk", return_value=scores), \
                    patch("verify_public_path.inspect_edge", side_effect=TimeoutError("initialization timed out")):
                with self.assertRaises(TimeoutError):
                    probe_edges(args)
            self.assertEqual(json.loads(args.edge_report.read_bytes())["status"], "failed")

    def test_runner_build_info(self):
        for config, flags in (("Release", "-O3"), ("Debug", "-g")):
            output = f"example compiler\n{config}\n{flags}\n-ffp-contract=off\n"
            with patch("verify_public_path.subprocess.check_output", return_value=output):
                info = runner_build_info(Path("runner"))
            self.assertEqual(info["sdk_build_type"], config)
            self.assertEqual(info["sdk_cmake_options"], [flags, "-ffp-contract=off"])

    def test_release_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp)
            binary = package / "tasks/c/libmediapipe.dylib"
            binary.parent.mkdir(parents=True)
            binary.write_bytes(b"test release")
            mp = SimpleNamespace(__version__="1.2.3", __file__=str(package / "__init__.py"))
            with patch("public_reference.platform.system", return_value="Darwin"), \
                    patch("public_reference.platform.machine", return_value="arm64"), \
                    patch("public_reference.subprocess.check_output", side_effect=["Apple M6", "26B131"]), \
                    self.assertRaisesRegex(ValueError, "differs"):
                release_identity(mp)


    def test_cache_requires_complete_patched_tree(self):
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp)
            downloads = work / "downloads"
            downloads.mkdir()
            patch_text = b"--- a/value\n+++ b/value\n@@ -1 +1 @@\n-old\n+new\n"
            files = {"mediapipe": {"third_party/test.diff": patch_text},
                     "litert": {"value": b"old\n"},
                     "tensorflow": {"value": b"fixed\n"}}
            pins = {}
            for name, members in files.items():
                archive = downloads / f"{name}-pinned.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    for path, data in members.items():
                        item = tarfile.TarInfo(f"{name}/{path}")
                        item.size = len(data)
                        tar.addfile(item, io.BytesIO(data))
                pins[name] = ("unused", prepare_reference.digest(archive), name)
            model = downloads / "language_detector.tflite"
            model.write_bytes(b"test model")
            with patch.object(prepare_reference, "ARCHIVES", pins), \
                    patch.object(prepare_reference, "PATCHES", ("test.diff",)), \
                    patch.object(prepare_reference, "MODEL_SHA256", prepare_reference.digest(model)):
                with patch.object(prepare_reference.subprocess, "run", side_effect=RuntimeError("patch failed")):
                    with self.assertRaisesRegex(RuntimeError, "patch failed"):
                        prepare_reference.prepare_sources(work)
                self.assertFalse((work / "sources").exists())
                initial = prepare_reference.prepare_sources(work)
                self.assertEqual(initial, prepare_reference.prepare_sources(work, cached_only=True))
                target = work / "sources/litert/value"
                self.assertEqual(target.read_bytes(), b"new\n")
                for damage in (b"old\n", b"changed\n", None):
                    if damage is None:
                        target.unlink()
                    else:
                        target.write_bytes(damage)
                    with self.subTest(damage=damage), self.assertRaisesRegex(ValueError, "differs"):
                        prepare_reference.prepare_sources(work, cached_only=True)

    def test_dependency_lock(self):
        lock = {"one": "c1", "two": "c2"}
        validate_dependencies(lock, dict(lock))
        for actual in ({}, {"one": "c1"}, {**lock, "two": "wrong"}, {**lock, "other": "c3"}):
            with self.assertRaises(ValueError):
                validate_dependencies(lock, actual)


if __name__ == "__main__":
    unittest.main()
