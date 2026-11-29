#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<unsigned char>;

std::uint32_t ReadU32(const Bytes& bytes, std::size_t& position) {
  if (position > bytes.size() || bytes.size() - position < 4) {
    throw std::runtime_error("truncated fixture integer");
  }
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) value |= std::uint32_t(bytes[position++]) << (8 * i);
  return value;
}

std::string ReadString(const Bytes& bytes, std::size_t& position) {
  const auto size = ReadU32(bytes, position);
  if (size > bytes.size() - position) throw std::runtime_error("truncated fixture string");
  const std::string value(bytes.begin() + position, bytes.begin() + position + size);
  position += size;
  return value;
}

void WriteU32(Bytes& bytes, std::size_t position, std::uint32_t value) {
  for (int i = 0; i < 4; ++i) bytes.at(position + i) = (value >> (8 * i)) & 255;
}

void Write(const std::filesystem::path& path, const Bytes& bytes) {
  std::ofstream stream(path, std::ios::binary);
  stream.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  if (!stream) throw std::runtime_error("cannot write malformed fixture");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::runtime_error("usage: make_accuracy_fixtures FIXTURE OUTPUT_DIR");
    std::ifstream stream(argv[1], std::ios::binary);
    if (!stream) throw std::runtime_error("cannot open golden fixture");
    const Bytes original{std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
    if (original.size() < 8 || std::string(original.begin(), original.begin() + 8) != std::string("LGIDFX2\0", 8)) {
      throw std::runtime_error("invalid fixture magic/version");
    }
    std::size_t position = 8;
    for (int i = 0; i < 4; ++i) ReadString(original, position);
    const auto cpu_position = position;
    ReadString(original, position);
    const auto cpu_end = position;
    const auto labels = ReadU32(original, position);
    for (std::uint32_t i = 0; i < labels; ++i) ReadString(original, position);
    const auto descriptors = ReadU32(original, position);
    std::uint32_t probability_descriptor = descriptors;
    std::size_t type_position = 0, shape_position = 0;
    for (std::uint32_t i = 0; i < descriptors; ++i) {
      const auto name = ReadString(original, position);
      const auto type_start = position + 4;
      const auto type = ReadString(original, position);
      const auto rank = ReadU32(original, position);
      const auto shape_start = position;
      std::vector<std::uint32_t> shape;
      if (rank > 8) throw std::runtime_error("invalid checkpoint rank");
      for (std::uint32_t dim = 0; dim < rank; ++dim) shape.push_back(ReadU32(original, position));
      if (name == "tensor.28") {
        if (probability_descriptor != descriptors || type != "f32" || shape != std::vector<std::uint32_t>{1, 111}) {
          throw std::runtime_error("invalid source probability descriptor");
        }
        probability_descriptor = i;
        type_position = type_start;
        shape_position = shape_start + 4;
      }
    }
    if (ReadU32(original, position) < 48) throw std::runtime_error("too few golden samples");
    const auto first_sample = position;
    ReadString(original, position);  // First sample ID.
    const auto first_input = position;
    ReadString(original, position);  // First sample input bytes.
    const auto count_position = position;
    const auto count = ReadU32(original, position);
    std::size_t begin = 0, end = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
      const auto start = position;
      const auto descriptor = ReadU32(original, position);
      const auto payload = ReadString(original, position);
      if (descriptor == probability_descriptor) {
        if (begin || payload.size() != 111 * 4) throw std::runtime_error("invalid source probability checkpoint");
        begin = start;
        end = position;
      }
    }
    if (!begin) throw std::runtime_error("missing source probability checkpoint");

    const std::filesystem::path directory(argv[2]);
    std::filesystem::create_directories(directory);
    const auto second_sample = position;
    ReadString(original, position);
    const auto second_input = position;
    ReadString(original, position);
    const auto second_body = position;
    auto replace_field = [&](const char* name, std::size_t begin_field, std::size_t end_field,
                             std::size_t original_begin, std::size_t original_end) {
      Bytes changed(original.begin(), original.begin() + begin_field);
      changed.insert(changed.end(), original.begin() + original_begin, original.begin() + original_end);
      changed.insert(changed.end(), original.begin() + end_field, original.end());
      Write(directory / name, changed);
    };
    replace_field("duplicate_id.fixture", second_sample, second_input, first_sample, first_input);
    replace_field("duplicate_input.fixture", second_input, second_body, first_input, count_position);
    Bytes empty_cpu = original;
    empty_cpu.erase(empty_cpu.begin() + cpu_position + 4, empty_cpu.begin() + cpu_end);
    WriteU32(empty_cpu, cpu_position, 0);
    Write(directory / "empty_cpu.fixture", empty_cpu);
    auto missing = original;
    missing.erase(missing.begin() + begin, missing.begin() + end);
    WriteU32(missing, count_position, count - 1);
    Write(directory / "missing.fixture", missing);
    auto duplicate = original;
    duplicate.insert(duplicate.begin() + end, original.begin() + begin, original.begin() + end);
    WriteU32(duplicate, count_position, count + 1);
    Write(directory / "duplicate.fixture", duplicate);
    auto type = original;
    type[type_position] = 'i';
    Write(directory / "type.fixture", type);
    auto shape = original;
    WriteU32(shape, shape_position, 110);
    Write(directory / "shape.fixture", shape);
    auto size = original;
    size.erase(size.begin() + end - 4, size.begin() + end);
    WriteU32(size, begin + 4, 110 * 4);
    Write(directory / "size.fixture", size);
    auto bit = original;
    std::size_t top = begin + 8;
    std::uint32_t maximum = 0;
    for (std::size_t offset = begin + 8; offset < end; offset += 4) {
      auto cursor = offset;
      const auto value = ReadU32(original, cursor);
      // Nonnegative IEEE-754 probability bits have the same order as their values.
      if (value > maximum) {
        maximum = value;
        top = offset;
      }
    }
    bit[top] ^= 1;
    Write(directory / "bit.fixture", bit);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
