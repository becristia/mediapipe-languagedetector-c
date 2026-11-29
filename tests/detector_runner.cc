#include <array>
#include <iostream>
#include <string_view>

#include "detector_internal.h"
#include "trace_collector.h"
#include "sdk_build_info.h"

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--build-info") {
      std::cout << kSdkBuildInfo;
      return 0;
    }
    if (argc != 2) throw std::runtime_error("usage: detector_runner INPUT_HEX");
    const auto text = DecodeHex(argv[1]);
    std::array<float, langid::internal::kLanguageCount> scores;
    TraceCollector trace;
    langid::internal::Forward(text, scores, &trace);
    trace.WriteJson(std::cout);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
