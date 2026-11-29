// Derived from MediaPipe v1.2.3 ngram_hash.cc and ngram_hash_ops_utils.cc.
// Copyright 2023 The MediaPipe Authors. Licensed under Apache-2.0.
// Changes: fixed storage, streaming observations, bounds/termination protection.
#include "ngram_tokenizer.h"

#include <algorithm>
#include <climits>
#include <cstring>

#include "murmur_hash.h"
#include "utf/utf.h"

namespace langid::internal {

void Tokenize(std::string_view text, NgramFeatures& output,
              TraceSink* trace) noexcept {
  output = {};
  if (trace) trace->Begin("node.0.ngram.lowercase", "u8", {-1});
  std::size_t lowered_bytes = 0;
  bool repaired = false;
  output.normalized[0] = '^';
  output.tokens[0] = 0;
  output.tokens[1] = 1;
  output.count = 1;
  output.byte_count = 1;
  for (std::size_t offset = 0; offset < text.size();) {
    utf::Rune rune;
    const int available = static_cast<int>(std::min<std::size_t>(text.size() - offset, INT_MAX));
    const int read = utf::utf_charntorune(&rune, text.data() + offset, available);
    if (read == 0) {
      repaired = true;
      break;
    }
    if (utf::utf_isalpharune(rune)) rune = utf::utf_tolowerrune(rune);
    char encoded[utf::UTFmax];
    const int width = utf::utf_runetochar(encoded, &rune);
    if (trace) trace->Append(encoded, static_cast<std::size_t>(width));
    lowered_bytes += static_cast<std::size_t>(width);
    // The official op passes the original byte length to Tokenize. Preserve
    // that limit; do not read past the actual lowercase string when it shrinks.
    if (output.count + 1 < kMaxTokens && lowered_bytes <= text.size()) {
      const int start = output.byte_count;
      const bool alpha = utf::utf_isalpharune(rune) != 0;
      const int length = alpha ? width : 1;
      if (alpha) std::memcpy(output.normalized.data() + start, encoded, width);
      else output.normalized[start] = ' ';
      output.tokens[2 * output.count] = start;
      output.tokens[2 * output.count + 1] = length;
      output.byte_count += length;
      ++output.count;
      // Only the diagnostic sink needs the remaining lowercase bytes.
      if (!trace && output.count + 1 == kMaxTokens) break;
    }
    offset += static_cast<std::size_t>(read);
  }
  if (trace) trace->End();
  // A width-shrinking lowercase mapping leaves the original length larger.
  // c_str()[size()] is a defined NUL byte: the official length-based tokenizer
  // consumes it as a replacement space. Preserve that byte, but never read
  // beyond the terminator when more than one byte was removed.
  if (!repaired && lowered_bytes < text.size() && output.count + 1 < kMaxTokens) {
    output.tokens[2 * output.count] = output.byte_count;
    output.tokens[2 * output.count + 1] = 1;
    output.normalized[output.byte_count++] = ' ';
    ++output.count;
  }
  output.tokens[2 * output.count] = output.byte_count;
  output.tokens[2 * output.count + 1] = 1;
  output.normalized[output.byte_count++] = '$';
  ++output.count;
  Record(trace, "node.0.ngram.normalized", "u8", output.normalized.data(),
         output.byte_count, {output.byte_count});
  Record(trace, "node.0.ngram.tokens", "i32", output.tokens.data(),
         2 * output.count * sizeof(std::int32_t), {2 * output.count});
  constexpr int vocabularies[] = {5500, 5500, 13000, 13000};
  for (int group = 0; group < 4; ++group) {
    for (int start = 0; start < output.count; ++start) {
      int byte_count = 0;
      for (int i = start; i < output.count && i < start + group + 1; ++i) {
        byte_count += output.tokens[2 * i + 1];
      }
      const auto hash = MurmurHash64(output.normalized.data() + output.tokens[2 * start],
                                    byte_count, 10911);
      output.indices[group * output.count + start] = static_cast<std::int32_t>(hash % vocabularies[group]) + 1;
    }
  }
  Record(trace, "tensor.15", "i32", output.indices.data(),
         4 * output.count * sizeof(std::int32_t), {1, 4, output.count});
}

}  // namespace langid::internal
