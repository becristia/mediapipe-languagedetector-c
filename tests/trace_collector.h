#pragma once

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "trace.h"

struct Checkpoint {
  std::string name;
  std::string type;
  std::vector<int> shape;
  std::vector<unsigned char> bytes;
};

class TraceCollector final : public langid::internal::TraceSink {
 public:
  std::vector<Checkpoint> checkpoints;

  void Begin(std::string_view name, std::string_view type,
             std::initializer_list<int> shape) noexcept override {
    checkpoints.push_back({std::string(name), std::string(type), shape, {}});
  }
  void Append(const void* data, std::size_t size) noexcept override {
    const auto* p = static_cast<const unsigned char*>(data);
    checkpoints.back().bytes.insert(checkpoints.back().bytes.end(), p, p + size);
  }
  void End() noexcept override {
    auto& cp = checkpoints.back();
    if (cp.shape.size() == 1 && cp.shape[0] == -1) {
      cp.shape[0] = static_cast<int>(cp.bytes.size());
    }
  }
  void WriteJson(std::ostream& stream) const {
    stream << "{\"checkpoints\":[";
    for (std::size_t i = 0; i < checkpoints.size(); ++i) {
      const auto& cp = checkpoints[i];
      if (i) stream << ',';
      stream << "{\"name\":\"" << cp.name << "\",\"type\":\"" << cp.type
             << "\",\"shape\":[";
      for (std::size_t j = 0; j < cp.shape.size(); ++j) {
        if (j) stream << ',';
        stream << cp.shape[j];
      }
      stream << "],\"bits\":\"";
      for (unsigned char byte : cp.bytes) {
        stream << std::hex << std::setw(2) << std::setfill('0')
               << static_cast<unsigned int>(byte);
      }
      stream << std::dec << "\"}";
    }
    stream << "]}\n";
  }
};

inline std::string DecodeHex(const std::string& hex) {
  if (hex.size() % 2) throw std::runtime_error("odd hex input length");
  std::string result;
  for (std::size_t i = 0; i < hex.size(); i += 2) {
    std::size_t consumed = 0;
    const auto value = std::stoul(hex.substr(i, 2), &consumed, 16);
    if (consumed != 2 || value > 255) throw std::runtime_error("invalid hex input");
    result.push_back(static_cast<char>(value));
  }
  return result;
}
