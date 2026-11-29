#include <cmath>
#include <initializer_list>
#include <limits>

#include "langid.hpp"

int main() {
  const langid::Detector detector;
  const auto result = detector.Detect("Hello world!");
  if (result.language != "en" || !std::isfinite(result.confidence) || !result.is_reliable) return 1;
  const auto strict = langid::Detector(1.f).Detect("Hello world!");
  if (strict.language != result.language || strict.confidence != result.confidence || strict.is_reliable) return 2;
  for (float invalid : {-1.f, 2.f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
    const auto fallback = langid::Detector(invalid).Detect("Hello world!");
    if (fallback.language != result.language || fallback.confidence != result.confidence || fallback.is_reliable != result.is_reliable) return 3;
  }
  const auto again = detector.Detect("你好，世界！");
  if (again.language != "zh" || result.language != "en") return 4;
  return 0;
}
