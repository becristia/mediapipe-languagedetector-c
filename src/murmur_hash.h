// Derived from MediaPipe v1.2.3 custom_ops/utils/hash/murmur.cc.
// Copyright 2023 The MediaPipe Authors. Licensed under Apache-2.0.
// Copyright 2009 Google Inc. Authors: Austin Appleby and Jyrki Alakuijala.
// Changes: standard-library-only little-endian loads and a private inline API.
#pragma once

#include <cstddef>
#include <cstdint>

namespace langid::internal {

inline std::uint64_t MurmurHash64(const char* bytes, std::size_t size,
                                 std::uint64_t seed) noexcept {
  constexpr std::uint64_t mul = 0xc6a4a7935bd1e995ULL;
  const auto mix = [](std::uint64_t value) { return value ^ (value >> 47); };
  std::uint64_t hash = seed ^ (size * mul);
  const std::size_t aligned = size & ~std::size_t{7};
  for (std::size_t offset = 0; offset < aligned; offset += 8) {
    std::uint64_t value = 0;
    for (int i = 0; i < 8; ++i) {
      value |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[offset + i])) << (8 * i);
    }
    hash ^= mix(value * mul) * mul;
    hash *= mul;
  }
  if (size != aligned) {
    std::uint64_t tail = 0;
    for (std::size_t i = aligned; i < size; ++i) {
      tail |= static_cast<std::uint64_t>(static_cast<unsigned char>(bytes[i])) << (8 * (i - aligned));
    }
    hash ^= tail;
    hash *= mul;
  }
  hash = mix(hash) * mul;
  return mix(hash);
}

}  // namespace langid::internal
