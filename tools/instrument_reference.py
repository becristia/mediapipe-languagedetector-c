#!/usr/bin/env python3
"""Add observations to pinned source files without replacing official arithmetic."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path(".tmp/reference"))
    args = parser.parse_args()
    work = args.work_dir.resolve()
    marker = work / "observations.json"
    existing = json.loads(marker.read_text()) if marker.exists() else []
    if existing:
        for item in existing:
            path = work / "sources" / item["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["after_sha256"]:
                raise ValueError(f"observed source was changed: {path}")
    records = list(existing)
    existing_paths = {item["path"] for item in existing}
    pending = []

    def edit(relative, replacements):
        if relative in existing_paths:
            return
        path = work / "sources" / relative
        original = path.read_text()
        updated = original
        for old, new in replacements:
            if updated.count(old) != 1:
                raise ValueError(f"expected one observation anchor in {relative}: {old[:100]!r}")
            updated = updated.replace(old, new, 1)
        updated = '#include "reference_trace.h"\n' + updated
        pending.append((path, updated))
        records.append({"path": relative,
                        "before_sha256": hashlib.sha256(original.encode()).hexdigest(),
                        "after_sha256": hashlib.sha256(updated.encode()).hexdigest()})

    custom = "mediapipe-1.2.3/mediapipe/tasks/cc/text/language_detector/custom_ops/"
    edit(custom + "ngram_hash.cc", [
        ("      LowercaseUnicodeStr(inputref.str, inputref.len, &lower_cased_str);",
         "      LowercaseUnicodeStr(inputref.str, inputref.len, &lower_cased_str);\n"
         '      LangidReferenceRecord("ngram.lowercase", "u8", lower_cased_str.data(), lower_cased_str.size(), 1);'),
        ("    return kTfLiteOk;\n  }\n  uint64_t GetSeed()",
         '    LangidReferenceRecord("ngram.normalized", "u8", tokenized_output_.str.data(), tokenized_output_.str.size(), 1);\n'
         "    std::vector<int32_t> trace_tokens;\n"
         "    for (const auto& token : tokenized_output_.tokens) {\n"
         "      trace_tokens.push_back(static_cast<int32_t>(token.first));\n"
         "      trace_tokens.push_back(static_cast<int32_t>(token.second));\n"
         "    }\n"
         '    LangidReferenceRecord("ngram.tokens", "i32", trace_tokens.data(), trace_tokens.size(), 4);\n'
         "    return kTfLiteOk;\n  }\n  uint64_t GetSeed()"),
    ])
    edit(custom + "kmeans_embedding_lookup.cc", [
        ("  }\n\n  // Compute the mean of the embeddings.",
         '    LangidReferenceRecord("embedding.accumulation", "f32", final_embedding.data(), output_embedding_size, 4);\n'
         "  }\n\n  // Compute the mean of the embeddings."),
    ])
    lite = "LiteRT-2.3.0/tflite/"
    edit(lite + "kernels/fully_connected.cc", [
        ("      input_offset_ptr, params->asymmetric_quantize_inputs);",
         "      input_offset_ptr, params->asymmetric_quantize_inputs);\n"
         '  LangidReferenceRecord("fc.input_scale", "f32", scaling_factors_ptr, batch_size, 4);\n'
         '  LangidReferenceRecord("fc.zero_point", "i32", input_offset_ptr, batch_size, 4);\n'
         '  LangidReferenceRecord("fc.quantized", "i8", quant_data, batch_size * input_size, 1);'),
        ("  // Compute output += weight * quantized_input\n  int32_t* scratch = GetTensorData<int32_t>(accum_scratch);",
         '  LangidReferenceRecord("fc.combined_scale", "f32", scaling_factors_ptr, batch_size, 4);\n'
         "  // Compute output += weight * quantized_input\n  int32_t* scratch = GetTensorData<int32_t>(accum_scratch);"),
        ("      CpuBackendContext::GetFromContext(context));\n\n  // Apply activation function to floats.",
         "      CpuBackendContext::GetFromContext(context));\n"
         '  LangidReferenceRecord("fc.pre_activation", "f32", GetTensorData<float>(output), batch_size * num_units, 4);\n'
         "\n  // Apply activation function to floats."),
    ])
    edit(lite + "kernels/internal/reference/softmax.h", [
        ("    float sum = 0.f;\n", '    LangidReferenceRecord("softmax.max", "f32", &max, 1, sizeof(T));\n    float sum = 0.f;\n'),
        ("      sum += exp_c;\n", "      sum += exp_c;\n"
         '      LangidReferenceRecord("softmax.exponential", "f32", &exp_c, 1, 4);\n'
         '      LangidReferenceRecord("softmax.running_sum", "f32", &sum, 1, 4);\n'),
    ])
    # Record the actually selected ARM implementation, including its GEMM path.
    edit(lite + "kernels/internal/optimized/neon_tensor_utils.cc", [
        ("      NeonCpuBackendGemm(vectors, bias, matrix, n_batch, m_cols, m_rows, 0,\n                         scratch, context);",
         "      NeonCpuBackendGemm(vectors, bias, matrix, n_batch, m_cols, m_rows, 0,\n                         scratch, context);\n"
         '      LangidReferenceRecord("fc.integer_dot", "i32", scratch, n_batch * m_rows, 4);\n'
         '      LangidReferenceRecord("fc.row_sums", "i32", row_sums, m_rows, 4);'),
        ("      dotprod -= row_sums_ptr[row] * batch_input_offset;\n      *result += dotprod * scale;",
         '      LangidReferenceRecord("fc.integer_dot.scalar", "i32", &dotprod, 1, 4);\n'
         '      LangidReferenceRecord("fc.row_sum.scalar", "i32", &row_sums_ptr[row], 1, 4);\n'
         "      dotprod -= row_sums_ptr[row] * batch_input_offset;\n"
         '      LangidReferenceRecord("fc.corrected_dot.scalar", "i32", &dotprod, 1, 4);\n'
         "      *result += dotprod * scale;"),
    ])
    edit(lite + "kernels/internal/reference/portable_tensor_utils.cc", [
        ("      dotprod -= row_sums[row] * batch_offset;\n      *result += dotprod * scale;",
         '      LangidReferenceRecord("fc.integer_dot.scalar", "i32", &dotprod, 1, 4);\n'
         '      LangidReferenceRecord("fc.row_sum.scalar", "i32", &row_sums[row], 1, 4);\n'
         "      dotprod -= row_sums[row] * batch_offset;\n"
         '      LangidReferenceRecord("fc.corrected_dot.scalar", "i32", &dotprod, 1, 4);\n'
         "      *result += dotprod * scale;"),
    ])
    for path, updated in pending:
        path.write_text(updated)
    marker.write_text(json.dumps(records, indent=2) + "\n")
    print(f"Added observation-only hooks to {len(records)} official source files")


if __name__ == "__main__":
    main()
