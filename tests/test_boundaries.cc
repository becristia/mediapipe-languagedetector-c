#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "langid.hpp"

int main() {
  const langid::Detector detector;
  std::vector<std::string> cases = {
      "", " ", "1234567890", "!@#$%^&*()", "😀😂🌍🚀", std::string(10000, 'x'),
      std::string("a\0b", 3), "\xff", "\x80", "\xc0\x80", "\xe4", "\xe4\xb8",
      "\xf0\x9f\x98", "\xed\xa0\x80", "Kİẞ"};
  for (const auto text : {std::string("你好😀"), std::string("Привет"), std::string("Καλημέρα")}) {
    for (std::size_t i = 0; i <= text.size(); ++i) cases.push_back(text.substr(0, i));
  }
  std::vector<langid::Result> expected;
  for (const auto& text : cases) {
    const auto result = detector.Detect(text);
    if (!std::isfinite(result.confidence) || result.confidence < 0 || result.confidence > 1 || result.language.empty()) return 1;
    expected.push_back(result);
  }
  std::atomic<bool> ok{true};
  std::vector<std::thread> threads;
  for (int worker = 0; worker < 8; ++worker) {
    threads.emplace_back([&] {
      for (int repeat = 0; repeat < 20; ++repeat) {
        for (std::size_t i = 0; i < cases.size(); ++i) {
          const auto result = detector.Detect(cases[i]);
          if (result.language != expected[i].language ||
              std::memcmp(&result.confidence, &expected[i].confidence, sizeof(float)) ||
              result.is_reliable != expected[i].is_reliable) ok = false;
        }
      }
    });
  }
  for (auto& worker : threads) worker.join();
  if (!ok) return 2;
  std::cout << "PASS: " << cases.size() << " boundary cases; eight threads match serial result bits\n";
}
