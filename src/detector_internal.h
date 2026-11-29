#pragma once

#include <array>
#include <string_view>

#include "trace.h"

namespace langid::internal {

inline constexpr int kLanguageCount = 111;

void Forward(std::string_view text, std::array<float, kLanguageCount>& scores,
             TraceSink* trace = nullptr) noexcept;
std::string_view Label(int index) noexcept;

}  // namespace langid::internal
