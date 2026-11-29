// Test-only Mach-O interposer. Keeping it in a separate image is essential:
// dyld does not interpose calls originating in the image defining the tuples.
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <malloc/malloc.h>

namespace {
std::atomic<bool> enabled{false};
std::atomic<std::size_t> count{0};
std::atomic<bool> fail_next{false};
void Count() noexcept {
  if (enabled.load(std::memory_order_relaxed)) count.fetch_add(1, std::memory_order_relaxed);
}
extern "C" void* ProbeMalloc(std::size_t size) {
  Count();
  if (fail_next.exchange(false)) return nullptr;
  return malloc_zone_malloc(malloc_default_zone(), size);
}
extern "C" void* ProbeCalloc(std::size_t n, std::size_t size) {
  Count();
  return malloc_zone_calloc(malloc_default_zone(), n, size);
}
extern "C" void* ProbeRealloc(void* pointer, std::size_t size) {
  Count();
  return malloc_zone_realloc(malloc_default_zone(), pointer, size);
}
__attribute__((used)) const struct {
  const void* replacement;
  const void* original;
} interpose[] __attribute__((section("__DATA,__interpose"))) = {
    {reinterpret_cast<const void*>(&ProbeMalloc), reinterpret_cast<const void*>(&malloc)},
    {reinterpret_cast<const void*>(&ProbeCalloc), reinterpret_cast<const void*>(&calloc)},
    {reinterpret_cast<const void*>(&ProbeRealloc), reinterpret_cast<const void*>(&realloc)},
};
}

extern "C" void langid_probe_begin() {
  count = 0;
  enabled = true;
}
extern "C" std::size_t langid_probe_end() {
  enabled = false;
  return count.load();
}
extern "C" void langid_probe_fail_next() {
  fail_next = true;
}
extern "C" bool langid_probe_fail_pending() {
  return fail_next.load();
}
