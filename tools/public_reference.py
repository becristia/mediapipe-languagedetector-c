"""Offline oracle using the unmodified, SHA-pinned MediaPipe release library.

Only graph outputs are added to a diagnostic model copy. Numerical operations
remain in the release library, including the actual SME2 packer and Softmax.
Private symbols are called only after checking the exact library digest.
"""

import ctypes as ct
import hashlib
from pathlib import Path
import platform
import struct
import subprocess

from model_format import Table, load_model


LIBRARY_SHA256 = "8c72a14446d905d5e3f68f38e9046e2c49964e8fad791f775d6ecf6738a5feaa"
V, I, S, C = ct.c_void_p, ct.c_int, ct.c_size_t, ct.c_char_p


def release_identity(mp):
    if mp.__version__ != "1.2.3":
        raise ValueError("the release oracle requires mediapipe==1.2.3")
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("this release oracle requires macOS arm64")
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    if (cpu, build) != ("Apple M6", "26B131"):
        raise ValueError(f"unsupported release environment: {cpu} / {build}")
    path = (Path(mp.__file__).parent / "tasks/c/libmediapipe.dylib").resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != LIBRARY_SHA256:
        raise ValueError("official release library differs from the pinned binary")
    from mediapipe.tasks.python.core import mediapipe_c_bindings
    loaded = Path(mediapipe_c_bindings.load_raw_library([])._name)
    if not loaded.samefile(path):
        raise ValueError(f"public API loaded a different library: {loaded}")
    return path, cpu, build


def checkpoint(name, kind, raw, shape):
    return {"name": name, "type": kind, "shape": shape, "bits": raw.hex()}


def f32(value):
    # A binary32 product is exact in Python's binary64 before this rounding.
    return struct.pack("<f", value)


class NativeInterpreter:
    def __init__(self, library, model):
        self.lib = library
        self.model = library.TfLiteModelCreateFromFile(str(Path(model).resolve()).encode())
        if not self.model:
            raise RuntimeError("cannot load official model")
        options = library.TfLiteInterpreterOptionsCreate()
        library.TfLiteInterpreterOptionsSetNumThreads(options, 1)
        for name, symbol in (
            (b"NGramHash", "_ZN9mediapipe17tflite_operations19Register_NGRAM_HASHEv"),
            (b"KmeansEmbeddingLookup", "_ZN9mediapipe17tflite_operations30Register_KmeansEmbeddingLookupEv"),
        ):
            function = getattr(library, symbol)
            function.argtypes, function.restype = [], V
            library.TfLiteInterpreterOptionsAddCustomOp(options, name, function(), 1, 1)
        self.delegate = library.TfLiteXNNPackDelegateCreate(None)
        if not self.delegate:
            raise RuntimeError("cannot create the official CPU XNNPACK delegate")
        library.TfLiteInterpreterOptionsAddDelegate(options, self.delegate)
        self.interpreter = library.TfLiteInterpreterCreate(self.model, options)
        library.TfLiteInterpreterOptionsDelete(options)
        if not self.interpreter or library.TfLiteInterpreterAllocateTensors(self.interpreter):
            raise RuntimeError("cannot allocate the official interpreter")

    def invoke(self, raw):
        payload = struct.pack("<iii", 1, 12, 12 + len(raw)) + raw
        tensor = self.lib.TfLiteInterpreterGetInputTensor(self.interpreter, 0)
        if self.lib.TfLiteTensorRealloc(len(payload), tensor):
            raise RuntimeError("cannot resize official string tensor")
        buffer = ct.create_string_buffer(payload)
        if self.lib.TfLiteTensorCopyFromBuffer(tensor, buffer, len(payload)):
            raise RuntimeError("cannot copy official string tensor")
        if self.lib.TfLiteInterpreterInvoke(self.interpreter):
            raise RuntimeError("official invocation failed")
        return self.tensor(28)

    def tensor(self, index):
        tensor = self.lib.TfLiteInterpreterGetTensor(self.interpreter, index)
        return ct.string_at(self.lib.TfLiteTensorData(tensor), self.lib.TfLiteTensorByteSize(tensor))

    def close(self):
        self.lib.TfLiteInterpreterDelete(self.interpreter)
        self.lib.TfLiteXNNPackDelegateDelete(self.delegate)
        self.lib.TfLiteModelDelete(self.model)


class PublicReference:
    def __init__(self, model, work_dir):
        import mediapipe as mp
        self.path, self.cpu, self.system_build = release_identity(mp)
        self.model = load_model(model)
        self.lib = ct.CDLL(str(self.path))
        signatures = {
            "TfLiteModelCreateFromFile": ([C], V), "TfLiteModelDelete": ([V], None),
            "TfLiteInterpreterOptionsCreate": ([], V), "TfLiteInterpreterOptionsDelete": ([V], None),
            "TfLiteInterpreterOptionsSetNumThreads": ([V, I], None),
            "TfLiteInterpreterOptionsAddCustomOp": ([V, C, V, I, I], None),
            "TfLiteInterpreterOptionsAddDelegate": ([V, V], None),
            "TfLiteInterpreterCreate": ([V, V], V), "TfLiteInterpreterDelete": ([V], None),
            "TfLiteInterpreterAllocateTensors": ([V], I), "TfLiteInterpreterInvoke": ([V], I),
            "TfLiteInterpreterGetInputTensor": ([V, I], V), "TfLiteInterpreterGetTensor": ([V, I], V),
            "TfLiteTensorRealloc": ([S, V], I), "TfLiteTensorCopyFromBuffer": ([V, V, S], I),
            "TfLiteTensorByteSize": ([V], S), "TfLiteTensorData": ([V], V),
            "TfLiteXNNPackDelegateCreate": ([V], V), "TfLiteXNNPackDelegateDelete": ([V], None),
            "utf_charntorune": ([ct.POINTER(I), C, I], I),
            "utf_isalpharune": ([I], I), "utf_tolowerrune":([I], I),
            "utf_runetochar": ([V, ct.POINTER(I)], I),
        }
        for name, (args, result) in signatures.items():
            function = getattr(self.lib, name)
            function.argtypes, function.restype = args, result

        # Resolve local symbols from this exact Mach-O image; never patch code.
        symbols = {}
        for line in subprocess.check_output(["nm", "-a", str(self.path)], text=True).splitlines():
            fields = line.split()
            if len(fields) == 3 and fields[1] in ("t", "T"):
                symbols[fields[2][1:]] = int(fields[0], 16)
        slide = ct.cast(self.lib.TfLiteXNNPackDelegateCreate, V).value - symbols["TfLiteXNNPackDelegateCreate"]

        def local(name, result, args):
            return ct.CFUNCTYPE(result, *args)(slide + symbols[name])

        self.pack = local("xnn_x8_packq_f32qp8_ukernel__sme2", None, [S]*6 + [V, S, V])
        self.maximum = local("xnn_f32_rmax_ukernel__neon_u16_acc4", None, [S, V, V, V])
        self.exponentials = local("xnn_f32_raddstoreexpminusmax_ukernel__neonfma_rr1_lut64_p2_u16_acc2",
                                  None, [S, V, V, V, V, V])
        self.reciprocal = local("compute_reciprocal_f32", None, [V, V])
        self.symbols = {name: hex(symbols[name]) for name in (
            "xnn_compute_inline_packed_qp8gemm", "xnn_x8_packq_f32qp8_ukernel__sme2",
            "xnn_qp8_f32_qc8w_gemm_minmax_ukernel_1x64c4__neonsme2",
            "xnn_f32_raddstoreexpminusmax_ukernel__neonfma_rr1_lut64_p2_u16_acc2")}

        # Append outputs; preserve the original operators, tensors and weights.
        original = Path(model).read_bytes()
        graph = Table(original, struct.unpack_from("<I", original)[0]).vector(2)[0]
        modified = bytearray(original)
        modified.extend(b"\0" * (-len(modified) % 4))
        offset = len(modified)
        modified.extend(struct.pack("<I14i", 14, *range(15, 29)))
        field = graph.field(2)
        struct.pack_into("<I", modified, field, offset - field)
        observed_path = Path(work_dir) / "observed_outputs.tflite"
        observed_path.parent.mkdir(parents=True, exist_ok=True)
        observed_path.write_bytes(modified)
        self.observed_sha256 = hashlib.sha256(modified).hexdigest()
        self.original = NativeInterpreter(self.lib, model)
        self.observed = NativeInterpreter(self.lib, observed_path)
        base = mp.tasks.BaseOptions(model_asset_path=str(Path(model).resolve()),
                                    delegate=mp.tasks.BaseOptions.Delegate.CPU)
        options = mp.tasks.text.LanguageDetectorOptions(
            base_options=base, max_results=-1, score_threshold=float.fromhex("0x1p-126"))
        self.public = mp.tasks.text.LanguageDetector.create_from_options(options)

    def input_status(self, raw):
        # Inspect individual published UTF operations before invoking the graph.
        rune = I()
        encoded = ct.create_string_buffer(4)
        offset = lowered_size = count = 0
        while offset < len(raw):
            step = self.lib.utf_charntorune(ct.byref(rune), raw[offset:], len(raw) - offset)
            if step == 0:
                return "decoder_zero_step"
            if self.lib.utf_isalpharune(rune.value):
                rune.value = self.lib.utf_tolowerrune(rune.value)
            lowered_size += self.lib.utf_runetochar(encoded, ct.byref(rune))
            offset += step
            count += 1
        # After 125 body runes, the terminating NUL fills the last token slot.
        if count < 125 and len(raw) > lowered_size + 1:
            return "lowercase_length_exceeds_terminator"
        return "defined"

    def public_scores(self, text):
        predictions = self.public.detect(text).languages
        labels = self.model["labels"]
        scores = {item.language_code: item.probability for item in predictions}
        if len(predictions) != 111 or len(scores) != 111 or scores.keys() != set(labels):
            raise ValueError("incomplete, duplicate or unexpected public labels")
        return struct.pack("<111f", *(scores[label] for label in labels))

    def checkpoints(self, raw):
        output = self.original.invoke(raw)
        if self.observed.invoke(raw) != output:
            raise AssertionError("adding observed outputs changed the official probability tensor")
        tensors = {i: self.observed.tensor(i) for i in range(15, 29)}
        result = []
        for i in range(15, 25):
            width = len(tensors[16]) // 4
            shape = [1, 4, width] if i == 15 else [1, width] if i < 20 else [1, 96 if i == 24 else 24]
            result.append(checkpoint(f"tensor.{i}", "i32" if i < 20 else "f32", tensors[i], shape))
        for layer in range(3):
            prefix = f"node.{7+layer}.fc."
            weight = self.model["tensors"][12 + layer]
            units, size = weight["shape"]
            source = ct.create_string_buffer(tensors[24 + layer] + b"\0" * 16)
            padded = (size + 31) & -32
            packed = ct.create_string_buffer(padded + 8)
            self.pack(1, size, 1, 4, 1, 0, source, size * 4, packed)
            qbytes = packed.raw[:size]
            offset_raw = packed.raw[padded:padded+4]
            zero = -struct.unpack("<i", offset_raw)[0]
            scale_raw = packed.raw[padded+4:padded+8]
            scale = struct.unpack("<f", scale_raw)[0]
            result += [checkpoint(prefix + "input_scale", "f32", scale_raw, [1]),
                       checkpoint(prefix + "zero_point", "i32", struct.pack("<i", zero), [1]),
                       checkpoint(prefix + "quantized", "i8", qbytes, [size]),
                       checkpoint(prefix + "combined_scale", "f32", f32(scale * weight["scales"][0]), [1])]
            # Exact integer audit of the real packed bytes, using arbitrary-
            # precision integers. These are derived checks, not observed GEMM registers.
            quantized = struct.unpack(f"<{size}b", qbytes)
            weights = struct.unpack(f"<{units*size}b", weight["data"])
            for row in range(units):
                values = weights[row*size:(row+1)*size]
                dot = sum(a*b for a, b in zip(values, quantized))
                row_sum = sum(values)
                for suffix, value in (("integer_dot.scalar", dot), ("row_sum.scalar", row_sum),
                                      ("corrected_dot.scalar", dot - row_sum * zero)):
                    result.append(checkpoint(prefix + suffix, "i32", struct.pack("<i", value), [1]))
            result.append(checkpoint(f"tensor.{25+layer}", "f32", tensors[25+layer], [1, units]))
        logits = ct.create_string_buffer(tensors[27] + b"\0" * 16)
        maximum = ct.c_float(-float("inf"))
        params = ct.create_string_buffer(16)
        self.maximum(111*4, logits, ct.byref(maximum), params)
        exponentials = ct.create_string_buffer(111*4 + 16)
        total, reciprocal = ct.c_float(), ct.c_float()
        self.exponentials(111*4, logits, ct.byref(maximum), exponentials, ct.byref(total), params)
        self.reciprocal(ct.byref(total), ct.byref(reciprocal))
        result.append(checkpoint("node.10.softmax.max", "f32", bytes(maximum), [1]))
        for i in range(111):
            result.append(checkpoint("node.10.softmax.exponential", "f32", exponentials.raw[i*4:(i+1)*4], [1]))
        result += [checkpoint("node.10.softmax.sum", "f32", bytes(total), [1]),
                   checkpoint("node.10.softmax.reciprocal", "f32", bytes(reciprocal), [1]),
                   checkpoint("tensor.28", "f32", output, [1, 111])]
        return result

    def close(self):
        self.public.close()
        self.observed.close()
        self.original.close()


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("input_hex")
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    reference = PublicReference(args.model, args.work_dir)
    try:
        print(json.dumps({"checkpoints": reference.checkpoints(bytes.fromhex(args.input_hex))}))
    finally:
        reference.close()
