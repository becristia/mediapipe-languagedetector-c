#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string_view>

#include "langid.hpp"
#include "langid_c_api.h"

#if defined(LANGID_ALLOCATION_PROBE)
extern "C" void langid_probe_begin();
extern "C" std::size_t langid_probe_end();
extern "C" void langid_probe_fail_next();
extern "C" bool langid_probe_fail_pending();
#endif

namespace {
std::atomic<bool> measuring{false};
std::atomic<std::size_t> allocation_count{0};

void Count() noexcept {
  if (measuring.load(std::memory_order_relaxed)) {
    allocation_count.fetch_add(1, std::memory_order_relaxed);
  }
}
void BeginMeasure() noexcept {
  allocation_count = 0;
#if defined(LANGID_ALLOCATION_PROBE)
  langid_probe_begin();
#endif
  measuring = true;
}
void EndMeasure() noexcept {
  measuring = false;
#if defined(LANGID_ALLOCATION_PROBE)
  allocation_count.fetch_add(langid_probe_end());
#endif
}
}

void* operator new(std::size_t size) {
  Count();
  if (void* result = std::malloc(size ? size : 1)) return result;
  throw std::bad_alloc();
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

int main() {
  // Positive control prevents a broken counter from reporting a false zero.
  BeginMeasure();
  void* control = ::operator new(7);
  EndMeasure();
  ::operator delete(control);
  if (allocation_count == 0) return 1;
#if defined(LANGID_ALLOCATION_PROBE)
  BeginMeasure();
  void* (*volatile allocate)(std::size_t) = &std::malloc;
  void* c_control = allocate(7);
  EndMeasure();
  std::free(c_control);
  if (allocation_count == 0) return 5;
  langid_probe_fail_next();
  LangIdHandle* failed = langid_create(0.5f);
  if (failed || langid_probe_fail_pending()) { langid_destroy(failed); return 6; }
#endif
  langid::Detector detector;
  BeginMeasure();
  const auto first = detector.Detect("Hello world!");
  EndMeasure();
  if (allocation_count != 0 || first.language != "en" || !std::isfinite(first.confidence)) return 2;
  constexpr std::string_view inputs[] = {"", "你好，世界！", "مرحبا بالعالم", "😀😂🌍🚀", "a\xe4\xb8"};
  BeginMeasure();
  for (int repeat = 0; repeat < 1000; ++repeat) {
    for (const auto input : inputs) {
      const auto result = detector.Detect(input);
      if (!std::isfinite(result.confidence)) return 3;
    }
  }
  EndMeasure();
  if (allocation_count != 0) return 4;
  LangIdHandle* handle = langid_create(0.5f);
  if (!handle) return 7;
  BeginMeasure();
  const LangIdResult c_first = langid_detect(handle, "Hello world!", 12);
  EndMeasure();
  if (allocation_count != 0 || std::string_view(c_first.language) != "en" || !std::isfinite(c_first.confidence)) {
    langid_destroy(handle);
    return 8;
  }
  BeginMeasure();
  for (int repeat = 0; repeat < 1000; ++repeat) {
    for (const auto input : inputs) {
      const LangIdResult result = langid_detect(handle, input.data(), input.size());
      if (!std::isfinite(result.confidence)) {
        langid_destroy(handle);
        return 9;
      }
    }
  }
  (void)langid_detect(nullptr, "hi", 2);
  (void)langid_detect(handle, nullptr, 5);
  (void)langid_detect(handle, nullptr, 0);
  EndMeasure();
  langid_destroy(handle);
  if (allocation_count != 0) return 10;
#if defined(LANGID_ALLOCATION_PROBE)
  std::puts("PASS: allocation counter positive controls, create failure; C++/C cold and 5000 repeated inferences allocate zero times");
#else
  std::puts("SKIP: operator new checks passed; no C heap interposer for this platform");
  return 77;
#endif
}
