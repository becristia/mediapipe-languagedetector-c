#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include "detector_internal.h"
#include "trace_collector.h"
#include "langid.hpp"
#include "langid_c_api.h"

namespace {
class Reader {
 public:
  explicit Reader(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open golden fixture");
    bytes_ = {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    if (bytes_.size() < 8 || std::string(bytes_.begin(), bytes_.begin() + 8) != std::string("LGIDFX2\0", 8)) {
      throw std::runtime_error("invalid fixture magic/version");
    }
    position_ = 8;
  }
  std::uint32_t U32() {
    if (bytes_.size() - position_ < 4) throw std::runtime_error("truncated fixture integer");
    std::uint32_t result = 0;
    for (int i = 0; i < 4; ++i) result |= std::uint32_t(bytes_[position_++]) << (8 * i);
    return result;
  }
  std::vector<unsigned char> Bytes() {
    const auto count = U32();
    if (count > bytes_.size() - position_) throw std::runtime_error("truncated fixture bytes");
    std::vector<unsigned char> result(bytes_.begin() + position_, bytes_.begin() + position_ + count);
    position_ += count;
    return result;
  }
  std::string String() {
    const auto bytes = Bytes();
    return {bytes.begin(), bytes.end()};
  }
  bool Finished() const { return position_ == bytes_.size(); }
 private:
  std::vector<unsigned char> bytes_;
  std::size_t position_ = 0;
};

void Require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
}

int main(int argc, char** argv) {
  try {
    Require(argc == 2, "usage: test_accuracy FIXTURE");
    Reader reader(argv[1]);
    const auto system = reader.String();
    const auto machine = reader.String();
    const auto compiler = reader.String();
    const auto system_build = reader.String();
    const auto cpu = reader.String();
    Require(!system.empty() && !machine.empty() && !compiler.empty() &&
            !system_build.empty() && !cpu.empty(), "missing golden environment identity");
#if defined(__APPLE__)
    constexpr const char* current_system = "Darwin";
#elif defined(_WIN32)
    constexpr const char* current_system = "Windows";
#elif defined(__linux__)
    constexpr const char* current_system = "Linux";
#else
    constexpr const char* current_system = "unsupported";
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    const bool matching_machine = machine == "arm64" || machine == "aarch64" || machine == "ARM64";
#elif defined(__x86_64__) || defined(_M_X64)
    const bool matching_machine = machine == "x86_64" || machine == "AMD64";
#else
    const bool matching_machine = false;
#endif
    if (system != current_system || !matching_machine) {
      std::cerr << "SKIP: the bundled fixture is for " << system << '/' << machine
                << "; this target requires its own official baseline\n";
      return 77;
    }
#if defined(__APPLE__)
    char current_cpu[128];
    std::size_t size = sizeof(current_cpu);
    Require(sysctlbyname("machdep.cpu.brand_string", current_cpu, &size, nullptr, 0) == 0, "cannot identify CPU execution path");
    if (cpu != current_cpu) {
      std::cerr << "SKIP: the official fixture uses " << cpu << "; this CPU requires its own release-path oracle\n";
      return 77;
    }
    char current_build[128];
    size = sizeof(current_build);
    Require(sysctlbyname("kern.osversion", current_build, &size, nullptr, 0) == 0, "cannot identify system math-library environment");
    Require(system_build == current_build, "OS build differs from oracle; regenerate the native golden fixture");
#else
    std::cerr << "SKIP: runtime CPU and OS build verification is unavailable on this target\n";
    return 77;
#endif
    const auto label_count = reader.U32();
    Require(label_count == 111, "unexpected label count");
    std::vector<std::string> labels;
    for (std::uint32_t i = 0; i < label_count; ++i) labels.push_back(reader.String());
#ifdef LANGID_COMPILER_DESCRIPTION
    Require(compiler == LANGID_COMPILER_DESCRIPTION, "compiler identity differs from the oracle");
#endif
    const auto descriptor_count = reader.U32();
    Require(descriptor_count <= 100000, "invalid descriptor count");
    std::vector<Checkpoint> descriptors;
    for (std::uint32_t i = 0; i < descriptor_count; ++i) {
      Checkpoint cp;
      cp.name = reader.String();
      cp.type = reader.String();
      const auto rank = reader.U32();
      Require(rank <= 8, "invalid checkpoint rank");
      for (std::uint32_t j = 0; j < rank; ++j) cp.shape.push_back(static_cast<int>(reader.U32()));
      descriptors.push_back(std::move(cp));
    }
    const auto sample_count = reader.U32();
    Require(sample_count >= 48 && sample_count <= 100000, "invalid sample count");
    std::size_t checked = 0;
    std::size_t public_checked = 0;
    std::set<std::string> ids, inputs;
    langid::Detector detector;
    std::unique_ptr<LangIdHandle, decltype(&langid_destroy)> handle(langid_create(0.5f), &langid_destroy);
    Require(handle != nullptr, "cannot create C handle");
    for (std::uint32_t sample = 0; sample < sample_count; ++sample) {
      const auto id = reader.String();
      const auto text = reader.String();
      Require(!id.empty() && ids.insert(id).second, "empty or duplicate golden sample ID");
      Require(inputs.insert(text).second, id + ": duplicate golden input");
      const auto count = reader.U32();
      bool has_probability = false;
      TraceCollector actual;
#ifndef LANGID_PUBLIC_ONLY
      std::array<float, langid::internal::kLanguageCount> scores;
      langid::internal::Forward(text, scores, &actual);
      std::array<float, langid::internal::kLanguageCount> plain_scores;
      langid::internal::Forward(text, plain_scores);
      Require(std::memcmp(scores.data(), plain_scores.data(), scores.size() * sizeof(float)) == 0,
              id + ": enabling tracing changed the probability vector");
#endif
      for (std::uint32_t i = 0; i < count; ++i) {
        const auto descriptor = reader.U32();
        Require(descriptor < descriptors.size(), "invalid checkpoint descriptor");
        const auto& expected = descriptors[descriptor];
        const auto bits = reader.Bytes();
        if (expected.name == "tensor.28") {
          Require(!has_probability, id + ": duplicate probability checkpoint");
          Require(expected.type == "f32" && expected.shape == std::vector<int>{1, 111},
                  id + ": invalid probability descriptor");
          Require(bits.size() == 111 * sizeof(float), id + ": invalid probability tensor");
          has_probability = true;
        }
#ifndef LANGID_PUBLIC_ONLY
        Require(i < actual.checkpoints.size(), id + ": missing checkpoint " + expected.name);
        const auto& got = actual.checkpoints[i];
        Require(expected.name == got.name && expected.type == got.type && expected.shape == got.shape,
                id + ": checkpoint descriptor mismatch at " + std::to_string(i));
        if (bits != got.bytes) {
          std::size_t offset = 0;
          while (offset < bits.size() && offset < got.bytes.size() && bits[offset] == got.bytes[offset]) ++offset;
          const std::size_t width = expected.type == "f32" || expected.type == "i32" ? 4 : 1;
          std::cerr << id << ": " << got.name << " element " << offset / width
                    << " first mismatching byte " << offset << " expected=";
          const auto start = offset / width * width;
          for (auto j = start; j < start + width && j < bits.size(); ++j) {
            std::cerr << std::hex << std::setw(2) << std::setfill('0') << unsigned(bits[j]);
          }
          std::cerr << " actual=";
          for (auto j = start; j < start + width && j < got.bytes.size(); ++j) {
            std::cerr << std::hex << std::setw(2) << std::setfill('0') << unsigned(got.bytes[j]);
          }
          std::cerr << std::dec << '\n';
          throw std::runtime_error("bit-exact comparison failed; no tolerance is permitted");
        }
        ++checked;
#endif
        if (expected.name == "tensor.28") {
          std::array<float, 111> reference_scores;
          std::memcpy(reference_scores.data(), bits.data(), bits.size());
          const auto top = std::max_element(reference_scores.begin(), reference_scores.end()) - reference_scores.begin();
          const auto cpp = detector.Detect(text);
          const auto c = langid_detect(handle.get(), text.data(), text.size());
          const bool reliable = top != 0 && reference_scores[top] >= 0.5f;
          Require(cpp.language == labels[top] && !std::memcmp(&cpp.confidence, &reference_scores[top], sizeof(float)) && cpp.is_reliable == reliable,
                  id + ": C++ API differs from official result bits");
          Require(c.language == labels[top] && !std::memcmp(&c.confidence, &reference_scores[top], sizeof(float)) && c.is_reliable == reliable,
                  id + ": C API differs from official result bits");
          ++public_checked;
        }
      }
      Require(has_probability, id + ": missing probability checkpoint");
#ifndef LANGID_PUBLIC_ONLY
      Require(actual.checkpoints.size() == count, id + ": unexpected trailing checkpoints");
#endif
    }
    Require(public_checked == sample_count, "public result comparison count mismatch");
    Require(reader.Finished(), "trailing fixture bytes");
    std::cout << "PASS: " << public_checked << " C++/C public results and " << checked << " internal checkpoints; all compared bits identical\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
