"""Small offline reader for the SHA-256-pinned TFLite artifact, not an SDK dependency."""

import hashlib
import io
import struct
import zipfile
from pathlib import Path

from prepare_reference import MODEL_SHA256


class Table:
    def __init__(self, data, offset):
        self.data, self.offset = data, offset

    def read(self, offset, fmt="<I"):
        if offset < 0 or offset + struct.calcsize(fmt) > len(self.data):
            raise ValueError("FlatBuffer read outside model")
        return struct.unpack_from(fmt, self.data, offset)[0]

    def field(self, index):
        vtable = self.offset - self.read(self.offset, "<i")
        entry = vtable + 4 + 2 * index
        if entry + 2 > vtable + self.read(vtable, "<H"):
            return None
        relative = self.read(entry, "<H")
        return self.offset + relative if relative else None

    def scalar(self, index, fmt="<I", default=0):
        position = self.field(index)
        return self.read(position, fmt) if position is not None else default

    def table(self, index):
        position = self.field(index)
        return Table(self.data, position + self.read(position)) if position is not None else None

    def vector(self, index, fmt=None):
        position = self.field(index)
        if position is None:
            return []
        start = position + self.read(position)
        count = self.read(start)
        start += 4
        width = struct.calcsize(fmt) if fmt else 4
        if start + count * width > len(self.data):
            raise ValueError("FlatBuffer vector outside model")
        if fmt:
            return [self.read(start + width * i, fmt) for i in range(count)]
        return [Table(self.data, start + 4 * i + self.read(start + 4 * i)) for i in range(count)]

    def bytes(self, index):
        position = self.field(index)
        if position is None:
            return b""
        start = position + self.read(position)
        count = self.read(start)
        start += 4
        if start + count > len(self.data):
            raise ValueError("FlatBuffer bytes outside model")
        return self.data[start:start + count]

    def string(self, index):
        return self.bytes(index).decode("utf-8")


def load_model(path):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256 or data[4:8] != b"TFL3":
        raise ValueError("only the pinned, unmodified official model is accepted")
    model = Table(data, struct.unpack_from("<I", data)[0])
    if model.scalar(0) != 3:
        raise ValueError("unexpected model schema version")
    graphs = model.vector(2)
    if len(graphs) != 1:
        raise ValueError("expected one subgraph")
    graph = graphs[0]
    buffers = [table.bytes(0) for table in model.vector(4)]
    tensors = []
    for index, table in enumerate(graph.vector(0)):
        quant = table.table(4)
        buffer_index = table.scalar(2)
        tensors.append({
            "index": index, "name": table.string(3),
            "shape": table.vector(0, "<i"), "type": table.scalar(1, "<b"),
            "data": buffers[buffer_index],
            "scales": quant.vector(2, "<f") if quant else [],
            "zero_points": quant.vector(3, "<q") if quant else [],
        })
    codes = []
    for table in model.vector(1):
        codes.append({"builtin": table.scalar(3, "<i", table.scalar(0, "<b")),
                      "custom": table.string(1), "version": table.scalar(2, "<i", 1)})
    operators = []
    for table in graph.vector(3):
        options = table.table(4)
        operators.append({
            **codes[table.scalar(0)],
            "inputs": table.vector(1, "<i"), "outputs": table.vector(2, "<i"),
            "custom_options_hex": table.bytes(5).hex(),
            "activation": options.scalar(0, "<b") if table.scalar(3, "<B") == 8 else None,
            "asymmetric_quantize_inputs": bool(options.scalar(3, "<B")) if table.scalar(3, "<B") == 8 else None,
        })
    expected = ["NGramHash", 88] + ["KmeansEmbeddingLookup"] * 4 + [2, 9, 9, 9, 25]
    actual = [op["custom"] or op["builtin"] for op in operators]
    if actual != expected or graph.vector(1, "<i") != [0] or graph.vector(2, "<i") != [28]:
        raise ValueError("unexpected model topology")
    for index, shape in [(12, [160, 96]), (13, [200, 160]), (14, [111, 200])]:
        tensor = tensors[index]
        if tensor["shape"] != shape or tensor["type"] != 9 or tensor["zero_points"] != [0] or len(tensor["scales"]) != 1:
            raise ValueError("unexpected dense tensor contract")
    if any(not op["asymmetric_quantize_inputs"] for op in operators[7:10]):
        raise ValueError("expected dynamic asymmetric quantization")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        labels_bytes = archive.read("labels.txt")
    labels = labels_bytes.decode("utf-8").splitlines()
    if len(labels) != 111 or labels[0] != "unknown":
        raise ValueError("unexpected labels")
    return {"tensors": tensors, "operators": operators, "labels": labels, "labels_bytes": labels_bytes}
