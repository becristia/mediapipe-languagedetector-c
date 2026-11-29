#include <algorithm>
#include <cfenv>
#include <climits>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mediapipe/tasks/cc/text/language_detector/custom_ops/kmeans_embedding_lookup.h"
#include "mediapipe/tasks/cc/text/language_detector/custom_ops/ngram_hash.h"
#include "mediapipe/tasks/cc/text/language_detector/custom_ops/utils/utf/utf.h"
#include "tflite/core/api/profiler.h"
#include "tflite/interpreter.h"
#include "tflite/interpreter_builder.h"
#include "tflite/interpreter_options.h"
#include "tflite/kernels/register_ref.h"
#include "tflite/model_builder.h"
#include "tflite/string_util.h"
#include "reference_trace.h"

namespace {

struct Checkpoint {
  std::string name;
  std::string type;
  std::vector<int> shape;
  std::vector<unsigned char> bytes;
};

std::vector<Checkpoint> checkpoints;
int current_node = 0;

void CaptureTensor(const std::string& name, const TfLiteTensor* tensor) {
  Checkpoint cp;
  cp.name = name;
  switch (tensor->type) {
    case kTfLiteFloat32: cp.type = "f32"; break;
    case kTfLiteInt32: cp.type = "i32"; break;
    case kTfLiteInt8: cp.type = "i8"; break;
    case kTfLiteUInt8: cp.type = "u8"; break;
    default: throw std::runtime_error("unexpected checkpoint tensor type");
  }
  for (int i = 0; i < tensor->dims->size; ++i) {
    cp.shape.push_back(tensor->dims->data[i]);
  }
  const auto* p = reinterpret_cast<const unsigned char*>(tensor->data.raw);
  cp.bytes.assign(p, p + tensor->bytes);
  checkpoints.push_back(std::move(cp));
}

class Observer final : public tflite::Profiler {
 public:
  explicit Observer(tflite::Interpreter* interpreter) : interpreter_(interpreter) {}
  uint32_t BeginEvent(const char*, EventType type, int64_t node,
                      int64_t) override {
    if (type == EventType::OPERATOR_INVOKE_EVENT) {
      current_node = static_cast<int>(node);
      return static_cast<uint32_t>(node + 1);
    }
    return 0;
  }
  void EndEvent(uint32_t handle) override {
    if (!handle) return;
    const int index = static_cast<int>(handle - 1);
    const auto& node = interpreter_->node_and_registration(index)->first;
    for (int j = 0; j < node.outputs->size; ++j) {
      const int tensor_index = node.outputs->data[j];
      CaptureTensor("tensor." + std::to_string(tensor_index),
                    interpreter_->tensor(tensor_index));
    }
  }

 private:
  tflite::Interpreter* interpreter_;
};

std::string DecodeHex(const std::string& hex) {
  if (hex.size() % 2) throw std::runtime_error("odd hex input length");
  std::string raw;
  for (std::size_t i = 0; i < hex.size(); i += 2) {
    const auto pair = hex.substr(i, 2);
    std::size_t consumed = 0;
    const auto byte = std::stoul(pair, &consumed, 16);
    if (consumed != 2 || byte > 255) throw std::runtime_error("invalid hex input");
    raw.push_back(static_cast<char>(byte));
  }
  return raw;
}

const char* InputStatus(const std::string& raw) {
  if (raw.size() > INT_MAX) throw std::runtime_error("reference input is too large");
  std::size_t offset = 0, lowered = 0, runes = 0;
  while (offset < raw.size()) {
    Rune rune;
    const int step = utf_charntorune(&rune, raw.data() + offset,
                                     static_cast<int>(raw.size() - offset));
    if (step == 0) return "decoder_zero_step";
    if (utf_isalpharune(rune)) rune = utf_tolowerrune(rune);
    char encoded[UTFmax];
    lowered += utf_runetochar(encoded, &rune);
    offset += step;
    ++runes;
  }
  // At 125 runes the terminating NUL fills the final body slot.
  return runes < 125 && raw.size() > lowered + 1
             ? "lowercase_length_exceeds_terminator" : "defined";
}

void WriteOutput(const float* probabilities) {
  std::cout << "{\"checkpoints\":[";
  for (std::size_t i = 0; i < checkpoints.size(); ++i) {
    const auto& cp = checkpoints[i];
    if (i) std::cout << ',';
    std::cout << "{\"name\":\"" << cp.name << "\",\"type\":\"" << cp.type
              << "\",\"shape\":[";
    for (std::size_t j = 0; j < cp.shape.size(); ++j) {
      if (j) std::cout << ',';
      std::cout << cp.shape[j];
    }
    std::cout << "],\"bits\":\"";
    for (unsigned char byte : cp.bytes) {
      std::cout << std::hex << std::setw(2) << std::setfill('0')
                << static_cast<unsigned int>(byte);
    }
    std::cout << std::dec << "\"}";
  }
  std::vector<int> indices(111);
  for (int i = 0; i < 111; ++i) indices[i] = i;
  std::stable_sort(indices.begin(), indices.end(), [=](int a, int b) {
    return probabilities[a] > probabilities[b];
  });
  std::cout << "],\"top3\":[" << indices[0] << ',' << indices[1] << ','
            << indices[2] << "]}\n";
}

}  // namespace

void LangidReferenceRecord(const char* name, const char* type, const void* data,
                           std::size_t count, std::size_t width) {
  Checkpoint cp;
  cp.name = "node." + std::to_string(current_node) + "." + name;
  cp.type = type;
  cp.shape = {static_cast<int>(count)};
  if (count) {
    const auto* p = static_cast<const unsigned char*>(data);
    cp.bytes.assign(p, p + count * width);
  }
  checkpoints.push_back(std::move(cp));
}

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string(argv[1]) == "--input-status") {
      std::cout << InputStatus(DecodeHex(argv[2])) << '\n';
      return 0;
    }
    if (argc == 2 && std::string(argv[1]) == "--environment") {
      const std::uint16_t endian = 1;
      std::cout << "{\"rounding_mode\":" << std::fegetround()
                << ",\"float_bytes\":" << sizeof(float)
                << ",\"double_bytes\":" << sizeof(double)
                << ",\"little_endian\":"
                << (*reinterpret_cast<const unsigned char*>(&endian) ? "true" : "false");
#if defined(__aarch64__)
      std::uint64_t fpcr;
      __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
      std::cout << ",\"fpcr\":" << fpcr;
#endif
      std::cout << "}\n";
      return 0;
    }
    if (argc != 3) throw std::runtime_error("usage: langid_reference MODEL INPUT_HEX");
    const auto raw = DecodeHex(argv[2]);
    auto model = tflite::FlatBufferModel::BuildFromFile(argv[1]);
    if (!model) throw std::runtime_error("model load failed");
    tflite::ops::builtin::BuiltinRefOpResolver resolver;
    resolver.AddCustom("NGramHash", mediapipe::tflite_operations::Register_NGRAM_HASH());
    resolver.AddCustom("KmeansEmbeddingLookup",
                       mediapipe::tflite_operations::Register_KmeansEmbeddingLookup());
    std::unique_ptr<tflite::Interpreter> interpreter;
    if (tflite::InterpreterBuilder(*model, resolver)(&interpreter) != kTfLiteOk) {
      throw std::runtime_error("interpreter construction failed");
    }
    interpreter->SetNumThreads(1);
    tflite::InterpreterOptions options;
    options.SetPreserveAllTensors();
    interpreter->ApplyOptions(&options);
    if (interpreter->AllocateTensors() != kTfLiteOk) {
      throw std::runtime_error("tensor allocation failed");
    }
    tflite::DynamicBuffer input;
    input.AddString(raw.data(), raw.size());
    input.WriteToTensorAsVector(interpreter->input_tensor(0));
    Observer observer(interpreter.get());
    interpreter->SetProfiler(&observer);
    if (interpreter->Invoke() != kTfLiteOk) throw std::runtime_error("invoke failed");
    interpreter->SetProfiler(static_cast<tflite::Profiler*>(nullptr));
    WriteOutput(interpreter->typed_output_tensor<float>(0));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
