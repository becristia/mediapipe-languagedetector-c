#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "trace.h"

namespace langid::internal {

inline constexpr int kMaxTokens = 128;

struct NgramFeatures {
  std::array<char, kMaxTokens * 4> normalized{};
  std::array<std::int32_t, kMaxTokens * 2> tokens{};
  std::array<std::int32_t, kMaxTokens * 4> indices{};
  int count = 0;
  int byte_count = 0;
};

void Tokenize(std::string_view text, NgramFeatures& output,
              TraceSink* trace = nullptr) noexcept;

}  // namespace langid::internal
