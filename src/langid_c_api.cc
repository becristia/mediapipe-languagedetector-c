#include "langid_c_api.h"

#include <cstddef>
#include <cstdlib>
#include <new>
#include <string_view>

#include "langid.hpp"

struct LangIdHandle {
  explicit LangIdHandle(float threshold) noexcept : detector(threshold) {}
  langid::Detector detector;
};

static_assert(alignof(LangIdHandle) <= alignof(std::max_align_t),
              "LangIdHandle requires standard alignment");

extern "C" {

LangIdHandle* langid_create(float threshold) noexcept {
  void* memory = std::malloc(sizeof(LangIdHandle));
  if (!memory) return nullptr;
  return new (memory) LangIdHandle(threshold);
}

LangIdResult langid_detect(const LangIdHandle* handle, const char* utf8_text,
                           std::size_t byte_len) noexcept {
  if (!handle || (!utf8_text && byte_len != 0)) return {"unknown", 0.f, false};
  const std::string_view text(utf8_text ? utf8_text : "", byte_len);
  const auto result = handle->detector.Detect(text);
  return {result.language.data(), result.confidence, result.is_reliable};
}

void langid_destroy(LangIdHandle* handle) noexcept {
  if (!handle) return;
  handle->~LangIdHandle();
  std::free(handle);
}

}
