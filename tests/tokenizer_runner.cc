#include <iostream>

#include "ngram_tokenizer.h"
#include "trace_collector.h"

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: tokenizer_runner INPUT_HEX");
    const auto text = DecodeHex(argv[1]);
    langid::internal::NgramFeatures features;
    TraceCollector trace;
    langid::internal::Tokenize(text, features, &trace);
    trace.WriteJson(std::cout);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
