#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string_view>

namespace langid::internal {

// Only offline tests provide a sink. The production Detect path passes nullptr.
class TraceSink {
 public:
  virtual ~TraceSink() = default;
  virtual void Begin(std::string_view name, std::string_view type,
                     std::initializer_list<int> shape) noexcept = 0;
  virtual void Append(const void* bytes, std::size_t size) noexcept = 0;
  virtual void End() noexcept = 0;
};

inline void Record(TraceSink* sink, std::string_view name, std::string_view type,
                   const void* data, std::size_t bytes,
                   std::initializer_list<int> shape) noexcept {
  if (!sink) return;
  sink->Begin(name, type, shape);
  if (bytes) sink->Append(data, bytes);
  sink->End();
}

}  // namespace langid::internal
