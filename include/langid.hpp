#pragma once

#include <string_view>

#include "langid_export.h"

namespace langid {

struct Result {
  std::string_view language;
  float confidence;
  bool is_reliable;
};

class LANGID_API Detector {
 public:
  explicit Detector(float threshold = 0.5f) noexcept;
  ~Detector() = default;

  Result Detect(std::string_view utf8_text) const noexcept;

 private:
  float threshold_;
};

}  // namespace langid
