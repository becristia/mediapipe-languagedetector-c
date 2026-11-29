#!/usr/bin/env python3
"""Validate the frozen model and export its structural manifest and labels."""

import argparse
import hashlib
import json
from pathlib import Path

from model_format import load_model
from prepare_reference import MODEL_SHA256, MODEL_URL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("tests"))
    args = parser.parse_args()
    model = load_model(args.model)
    tensors = []
    for tensor in model["tensors"]:
        data = tensor["data"]
        tensors.append({key: value for key, value in tensor.items() if key != "data"})
        tensors[-1].update({"byte_count": len(data), "data_sha256": hashlib.sha256(data).hexdigest()})
    output = {"model_url": MODEL_URL, "model_sha256": MODEL_SHA256,
              "label_sha256": hashlib.sha256(model["labels_bytes"]).hexdigest(),
              "labels": model["labels"], "operators": model["operators"], "tensors": tensors}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "model_manifest.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "labels.txt").write_bytes(model["labels_bytes"])
    print(f"Validated {len(tensors)} tensors, {len(model['operators'])} operators, {len(model['labels'])} labels")


if __name__ == "__main__":
    main()
