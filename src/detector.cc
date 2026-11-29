// Arithmetic derived from the pinned MediaPipe/LiteRT, XNNPACK and KleidiAI implementations.
// Copyright 2023 The MediaPipe Authors; Copyright 2017 The TensorFlow Authors.
// Copyright 2019-2025 Google LLC; Copyright 2024-2026 Arm Limited and/or its affiliates.
// Apache-2.0 and BSD-3-Clause; see THIRD-PARTY-NOTICES.txt.
// Changes: fixed model, standard-library arithmetic, stack buffers and observations.
#include "detector_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>

#include "langid.hpp"
#include "ngram_tokenizer.h"

namespace langid::internal {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "This model requires IEEE-754 binary32");

#include "langid_weights.inc"

static_assert(std::size(model_weights::labels) == kLanguageCount, "unexpected label table size");
static_assert(std::size(model_weights::tensor_1) == 256 * 4, "unexpected codebook 1 size");
static_assert(std::size(model_weights::tensor_2) == 5501 * 6, "unexpected encoding 1 size");
static_assert(std::size(model_weights::tensor_3) == 256 * 4, "unexpected codebook 2 size");
static_assert(std::size(model_weights::tensor_4) == 5501 * 6, "unexpected encoding 2 size");
static_assert(std::size(model_weights::tensor_5) == 256 * 4, "unexpected codebook 3 size");
static_assert(std::size(model_weights::tensor_6) == 13001 * 6, "unexpected encoding 3 size");
static_assert(std::size(model_weights::tensor_7) == 256 * 4, "unexpected codebook 4 size");
static_assert(std::size(model_weights::tensor_8) == 13001 * 6, "unexpected encoding 4 size");
static_assert(std::size(model_weights::tensor_9) == 160, "unexpected bias 1 size");
static_assert(std::size(model_weights::tensor_10) == 200, "unexpected bias 2 size");
static_assert(std::size(model_weights::tensor_11) == kLanguageCount, "unexpected bias 3 size");
static_assert(std::size(model_weights::tensor_12) == 160 * 96, "unexpected weight 1 size");
static_assert(std::size(model_weights::tensor_13) == 200 * 160, "unexpected weight 2 size");
static_assert(std::size(model_weights::tensor_14) == kLanguageCount * 200, "unexpected weight 3 size");

struct EmbeddingTable {
  const std::uint8_t* encoding;
  const float* codebook;
};

constexpr EmbeddingTable embeddings[] = {
    {model_weights::tensor_2, model_weights::tensor_1},
    {model_weights::tensor_4, model_weights::tensor_3},
    {model_weights::tensor_6, model_weights::tensor_5},
    {model_weights::tensor_8, model_weights::tensor_7},
};

void Quantize(const float* values, int size, std::int8_t* quantized,
              float& multiplier, float& scaling_factor, std::int32_t& offset) noexcept {
  const auto extrema = std::minmax_element(values, values + size);
  const float minimum = std::min(0.0f, *extrema.first);
  const float maximum = std::max(0.0f, *extrema.second);
  // The published SME2 packer computes the reciprocal in float32 first.
  // Replacing this with (maximum - minimum) / 255 changes the raw bits.
  multiplier = minimum == maximum ? 1.0f : 255.0f / (maximum - minimum);
  scaling_factor = multiplier ? 1.0f / multiplier : 0.0f;
  if (!std::isfinite(multiplier)) {
    // Avoid 0 * infinity before computing the zero-point for a tiny range.
    offset = maximum == 0.0f ? 127 : -128;
    for (int i = 0; i < size; ++i) {
      quantized[i] = values[i] == 0.0f ? static_cast<std::int8_t>(offset)
                                       : (values[i] > 0.0f ? std::int8_t{127} : std::int8_t{-128});
    }
    return;
  }
  const float descaled_min = minimum * multiplier;
  const float descaled_max = maximum * multiplier;
  const float min_error = -128.0f + descaled_min;
  const float max_error = 127.0f + descaled_max;
  const float zero_point = min_error + max_error > 0.0f
                              ? -128.0f - descaled_min : 127.0f - descaled_max;
  offset = static_cast<std::int32_t>(std::nearbyint(std::clamp(zero_point, -128.0f, 127.0f)));
  for (int i = 0; i < size; ++i) {
    // FCVTAS rounds input ties away from zero; FCVTNS rounds the zero-point
    // ties to even. They are deliberately different operations.
    const auto value = static_cast<std::int32_t>(std::round(values[i] * multiplier)) + offset;
    quantized[i] = static_cast<std::int8_t>(std::min(127, std::max(-128, value)));
  }
}

struct DenseTraceNames {
  const char* scale;
  const char* zero_point;
  const char* quantized;
  const char* combined_scale;
  const char* dot;
  const char* row_sum;
  const char* corrected_dot;
  const char* output;
};

constexpr DenseTraceNames dense_names[] = {
    {"node.7.fc.input_scale", "node.7.fc.zero_point", "node.7.fc.quantized",
     "node.7.fc.combined_scale", "node.7.fc.integer_dot.scalar", "node.7.fc.row_sum.scalar",
     "node.7.fc.corrected_dot.scalar", "tensor.25"},
    {"node.8.fc.input_scale", "node.8.fc.zero_point", "node.8.fc.quantized",
     "node.8.fc.combined_scale", "node.8.fc.integer_dot.scalar", "node.8.fc.row_sum.scalar",
     "node.8.fc.corrected_dot.scalar", "tensor.26"},
    {"node.9.fc.input_scale", "node.9.fc.zero_point", "node.9.fc.quantized",
     "node.9.fc.combined_scale", "node.9.fc.integer_dot.scalar", "node.9.fc.row_sum.scalar",
     "node.9.fc.corrected_dot.scalar", "tensor.27"},
};

void Dense(const float* input, int input_size, const std::int8_t* weights,
           const float* bias, float weight_scale, float* output, int units,
           bool relu, const DenseTraceNames& names, TraceSink* trace) noexcept {
  {
    std::array<std::int8_t, 200> quantized;
    float multiplier, scale;
    std::int32_t offset;
    Quantize(input, input_size, quantized.data(), multiplier, scale, offset);
    Record(trace, names.scale, "f32", &scale, sizeof(scale), {1});
    Record(trace, names.zero_point, "i32", &offset, sizeof(offset), {1});
    Record(trace, names.quantized, "i8", quantized.data(), input_size, {input_size});
    scale *= weight_scale;
    Record(trace, names.combined_scale, "f32", &scale, sizeof(scale), {1});
    for (int row = 0; row < units; ++row) {
      const std::int8_t* weight = weights + row * input_size;
      std::int32_t dot = 0;
      std::int32_t row_sum = 0;
      for (int column = 0; column < input_size; ++column) {
        dot += weight[column] * quantized[column];
        row_sum += weight[column];
      }
      Record(trace, names.dot, "i32", &dot, sizeof(dot), {1});
      Record(trace, names.row_sum, "i32", &row_sum, sizeof(row_sum), {1});
      dot -= row_sum * offset;
      Record(trace, names.corrected_dot, "i32", &dot, sizeof(dot), {1});
      // KleidiAI combines the scales first, then performs one fused operation.
      output[row] = std::fma(static_cast<float>(dot), scale, bias[row]);
    }
  }
  if (relu) {
    for (int row = 0; row < units; ++row) output[row] = std::max(0.0f, output[row]);
  }
  Record(trace, names.output, "f32", output, units * sizeof(float), {1, units});
}

// XNNPACK exp2 table, Copyright 2019 Google LLC (BSD-3-Clause).
constexpr float exp2_table[] = {
  0x1.000000p+0f, 0x1.02C9A4p+0f, 0x1.059B0Ep+0f, 0x1.087452p+0f,
  0x1.0B5586p+0f, 0x1.0E3EC4p+0f, 0x1.11301Ep+0f, 0x1.1429AAp+0f,
  0x1.172B84p+0f, 0x1.1A35BEp+0f, 0x1.1D4874p+0f, 0x1.2063B8p+0f,
  0x1.2387A6p+0f, 0x1.26B456p+0f, 0x1.29E9E0p+0f, 0x1.2D285Ap+0f,
  0x1.306FE0p+0f, 0x1.33C08Cp+0f, 0x1.371A74p+0f, 0x1.3A7DB4p+0f,
  0x1.3DEA64p+0f, 0x1.4160A2p+0f, 0x1.44E086p+0f, 0x1.486A2Cp+0f,
  0x1.4BFDAEp+0f, 0x1.4F9B28p+0f, 0x1.5342B6p+0f, 0x1.56F474p+0f,
  0x1.5AB07Ep+0f, 0x1.5E76F2p+0f, 0x1.6247ECp+0f, 0x1.662388p+0f,
  0x1.6A09E6p+0f, 0x1.6DFB24p+0f, 0x1.71F75Ep+0f, 0x1.75FEB6p+0f,
  0x1.7A1148p+0f, 0x1.7E2F34p+0f, 0x1.82589Ap+0f, 0x1.868D9Ap+0f,
  0x1.8ACE54p+0f, 0x1.8F1AEAp+0f, 0x1.93737Cp+0f, 0x1.97D82Ap+0f,
  0x1.9C4918p+0f, 0x1.A0C668p+0f, 0x1.A5503Cp+0f, 0x1.A9E6B6p+0f,
  0x1.AE89FAp+0f, 0x1.B33A2Cp+0f, 0x1.B7F770p+0f, 0x1.BCC1EAp+0f,
  0x1.C199BEp+0f, 0x1.C67F12p+0f, 0x1.CB720Ep+0f, 0x1.D072D4p+0f,
  0x1.D5818Ep+0f, 0x1.DA9E60p+0f, 0x1.DFC974p+0f, 0x1.E502EEp+0f,
  0x1.EA4AFAp+0f, 0x1.EFA1BEp+0f, 0x1.F50766p+0f, 0x1.FA7C18p+0f,
};

float Exponential(float value) noexcept {
  // Preserve each float32 instruction in neonfma_rr1_lut64_p2.
  const float rounded = std::fma(value, 0x1.715476p+0f, 0x1.800000p17f);
  std::uint32_t bits;
  std::memcpy(&bits, &rounded, sizeof(bits));
  const std::uint32_t exponent = (bits & ~std::uint32_t{63}) << 17;
  const float table = exp2_table[bits & 63];
  std::memcpy(&bits, &table, sizeof(bits));
  bits += exponent;
  float scale;
  std::memcpy(&scale, &bits, sizeof(scale));
  const float n = rounded - 0x1.800000p17f;
  const float remainder = std::fma(n, -0x1.62E430p-1f, value);
  const float polynomial = std::fma(remainder, remainder * 0x1.FFFF0Ap-2f, remainder);
  const float result = std::fma(scale, polynomial, scale);
  return value < -0x1.5D589Ep6f ? 0.0f : result;
}

}  // namespace

void Forward(std::string_view text, std::array<float, kLanguageCount>& scores,
             TraceSink* trace) noexcept {
  NgramFeatures features;
  Tokenize(text, features, trace);
  constexpr const char* unpack_names[] = {"tensor.16", "tensor.17", "tensor.18", "tensor.19"};
  for (int group = 0; group < 4; ++group) {
    Record(trace, unpack_names[group], "i32", features.indices.data() + group * features.count,
           features.count * sizeof(std::int32_t), {1, features.count});
  }
  constexpr const char* accumulation_names[] = {
      "node.2.embedding.accumulation", "node.3.embedding.accumulation",
      "node.4.embedding.accumulation", "node.5.embedding.accumulation"};
  constexpr const char* embedding_names[] = {"tensor.20", "tensor.21", "tensor.22", "tensor.23"};
  std::array<float, 96> concatenated{};
  for (int group = 0; group < 4; ++group) {
    std::array<float, 24> sum{};
    int count = 0;
    for (int token = 0; token < features.count; ++token) {
      const int index = features.indices[group * features.count + token];
      if (index == 0) break;
      ++count;
      for (int encoding = 0; encoding < 6; ++encoding) {
        const int code = embeddings[group].encoding[index * 6 + encoding];
        for (int block = 0; block < 4; ++block) {
          sum[encoding * 4 + block] += embeddings[group].codebook[code * 4 + block];
        }
      }
      Record(trace, accumulation_names[group], "f32", sum.data(), 24 * sizeof(float), {24});
    }
    for (int dim = 0; dim < 24; ++dim) concatenated[group * 24 + dim] = sum[dim] / std::max(count, 1);
    Record(trace, embedding_names[group], "f32", concatenated.data() + group * 24,
           24 * sizeof(float), {1, 24});
  }
  Record(trace, "tensor.24", "f32", concatenated.data(), 96 * sizeof(float), {1, 96});
  std::array<float, 160> hidden1;
  std::array<float, 200> hidden2;
  std::array<float, 111> logits;
  Dense(concatenated.data(), 96, model_weights::tensor_12, model_weights::tensor_9,
        model_weights::scale_12, hidden1.data(), 160, true, dense_names[0], trace);
  Dense(hidden1.data(), 160, model_weights::tensor_13, model_weights::tensor_10,
        model_weights::scale_13, hidden2.data(), 200, true, dense_names[1], trace);
  Dense(hidden2.data(), 200, model_weights::tensor_14, model_weights::tensor_11,
        model_weights::scale_14, logits.data(), 111, false, dense_names[2], trace);
  float maximum = std::numeric_limits<float>::lowest();
  for (float value : logits) maximum = std::max(maximum, value);
  Record(trace, "node.10.softmax.max", "f32", &maximum, sizeof(float), {1});
  std::array<float, 4> partial{};
  for (int i = 0; i < 111; ++i) {
    const float exponential = Exponential(logits[i] - maximum);
    scores[i] = exponential;
    Record(trace, "node.10.softmax.exponential", "f32", &exponential, sizeof(float), {1});
    if (i < 108) {
      partial[i % 4] += exponential;
    }
  }
  // ARM64 FADDV pairs adjacent lanes; the three-element tail is reduced later.
  float sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
  sum += scores[108] + scores[109];
  sum += scores[110];
  Record(trace, "node.10.softmax.sum", "f32", &sum, sizeof(sum), {1});
  const float reciprocal = 1.0f / sum;
  Record(trace, "node.10.softmax.reciprocal", "f32", &reciprocal, sizeof(reciprocal), {1});
  for (float& score : scores) score *= reciprocal;
  Record(trace, "tensor.28", "f32", scores.data(), 111 * sizeof(float), {1, 111});
}

std::string_view Label(int index) noexcept {
  return model_weights::labels[index];
}

}  // namespace langid::internal

namespace langid {

Detector::Detector(float threshold) noexcept
    : threshold_(std::isfinite(threshold) && threshold >= 0.f && threshold <= 1.f
                     ? threshold : 0.5f) {}

Result Detector::Detect(std::string_view utf8_text) const noexcept {
  std::array<float, internal::kLanguageCount> scores;
  internal::Forward(utf8_text, scores);
  const int index = static_cast<int>(std::max_element(scores.begin(), scores.end()) - scores.begin());
  return {internal::Label(index), scores[index], index != 0 && scores[index] >= threshold_};
}

}  // namespace langid
