# mediapipe-languagedetector-c

**English** · [简体中文](README.zh-CN.md)

An offline language identification SDK for C and C++. Given UTF-8 text, it returns the most likely language label, the model's probability for that label, and a reliability flag. The model has 111 classes, including `en`, `zh`, and `unknown`. [Full label list](tests/labels.txt)

The inference engine uses only the C++17 standard library. The MediaPipe Language Detector weights are compiled into both the static and shared libraries, so applications can ship without a separate model file.

## Contents

- [Build and install](#build-and-install)
- [Examples](#examples)
- [API reference](#api-reference)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)

## Build and install

Building the SDK requires CMake 3.20 or later and compilers that support C11 and C++17. Run the following commands from the repository root. This example uses a single-configuration CMake generator on macOS arm64 and installs the Release build in `dist/macos-arm64/`.

```sh
cmake -S . -B .tmp/build -DCMAKE_BUILD_TYPE=Release
cmake --build .tmp/build --parallel
cmake --install .tmp/build --prefix "$PWD/dist/macos-arm64"
```

The installation includes the public headers, libraries, CMake package configuration for `find_package`, and third-party notices.

| CMake option | Default | Purpose |
| --- | --- | --- |
| `LANGID_BUILD_STATIC` | `ON` | Build the static library and export the `langid::static` target |
| `LANGID_BUILD_SHARED` | `ON` | Build the shared library and export the `langid::shared` target |
| `BUILD_TESTING` | `ON` | Build tests and diagnostic tools. Set to `OFF` for an SDK-only build |
| `LANGID_SANITIZE` | `OFF` | Enable AddressSanitizer and UndefinedBehaviorSanitizer with Clang or GCC |

Enable at least one library target. Building the SDK, running inference, and running the default CTest suite all work offline. Python and the official runtime are used for additional verification.

## Examples

Save the following three files in `.tmp/example/`. Both programs identify the language of `Hello world!`. The C++ example uses a detector object, and the C example manages a handle.

### C++

`main.cpp`

```cpp
#include <iostream>
#include "langid.hpp"

int main() {
  const langid::Detector detector;
  const auto result = detector.Detect("Hello world!");
  std::cout << result.language << ' ' << result.confidence << ' '
            << std::boolalpha << result.is_reliable << '\n';
}
```

### C

`main.c`

```c
#include <stdio.h>
#include "langid_c_api.h"

int main(void) {
  LangIdHandle* detector = langid_create(0.5f);
  if (detector == NULL) return 1;

  const char text[] = "Hello world!";
  LangIdResult result = langid_detect(detector, text, sizeof(text) - 1);
  printf("%s %.6f %s\n", result.language, result.confidence,
         result.is_reliable ? "true" : "false");

  langid_destroy(detector);
  return 0;
}
```

### Link and run

`CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.20)
project(langid_example LANGUAGES C CXX)
find_package(langid CONFIG REQUIRED)

add_executable(detect_cpp main.cpp)
target_link_libraries(detect_cpp PRIVATE langid::static)

add_executable(detect_c main.c)
target_compile_features(detect_c PRIVATE c_std_11)
target_link_libraries(detect_c PRIVATE langid::shared)
```

Both APIs work with either library target. The static CMake target defines `LANGID_STATIC` for consumers. Define it yourself when linking the static library manually. Applications using the C++ API from a shared library need a compatible compiler and standard library ABI. On the verified macOS arm64 configuration, a pure C project can enable only the C language. [Pure C CMake example](tests/consumer_c/CMakeLists.txt)

Build and run the examples from the repository root.

```sh
cmake -S .tmp/example -B .tmp/example/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/dist/macos-arm64"
cmake --build .tmp/example/build --parallel
.tmp/example/build/detect_cpp
.tmp/example/build/detect_c
```

On the verified Apple M6 system, each program prints `en 0.954661 true`.

## API reference

| Result field | Meaning |
| --- | --- |
| `language` | The label with the highest probability. Exact ties go to the lowest index in the label list |
| `confidence` | The model's raw `float` probability for the selected class, in `[0, 1]` |
| `is_reliable` | Always `false` for `unknown`. For any other label, the value is `confidence >= threshold` |

- **Input length** is measured in UTF-8 bytes. The buffer does not need a trailing NUL. To pass three bytes containing an embedded NUL, use `std::string_view{"a\0b", 3}` in C++ or pass `"a\0b"` and a length of `3` to `langid_detect` in C. The model uses up to 126 text tokens plus start and end markers.
- **The reliability threshold** is set at construction and accepts values in `[0, 1]`. The C++ default is `0.5f`. The C API takes an explicit threshold when creating the handle. Nonfinite or out-of-range values fall back to `0.5f`. Results below the threshold retain their original label and probability. Digits, punctuation, and emoji go through the same model.
- **Labels are owned by the library.** The C++ `std::string_view` and the C `const char*` refer to static, read-only strings. They remain valid after the detector is destroyed, until the library is unloaded.
- **Concurrent calls on the same detector are supported.** Creating a C handle can allocate memory. Every inference call, including the first, uses stack storage, makes no heap allocations, and takes no locks. Wait for all calls to finish before destroying the detector.
- `langid_create` returns `NULL` if allocation fails. With a valid handle, `langid_detect(handle, NULL, 0)` runs inference on an empty string. A null handle, or a null text pointer with a nonzero length, returns `unknown`, `0.0f`, and `false`. Calling `langid_destroy(NULL)` is safe.

The public declarations are in the [C++ header](include/langid.hpp) and the [C header](include/langid_c_api.h).

## Testing

After a default build, run the test suite from the repository root.

```sh
ctest --test-dir .tmp/build --output-on-failure
```

The golden tests check names, types, shapes, and raw bit patterns for preprocessing outputs, intermediate tensors, and all 111 class probabilities. The recorded tests compare an SDK built with Apple Clang 21.0.0 on macOS 27.2.1 (26B131, arm64, Apple M6) against the CPU execution path in the official MediaPipe v1.2.3 release with LiteRT v2.3.0. Bit-exact reproduction requires round-to-nearest, ties-to-even, with subnormal flushing disabled.

On that system, all 118,892 checkpoints across 70 golden inputs matched bit for bit. Another 1,000 random inputs passed differential testing. For 160 public API samples, both the top-1 labels and the probability bits matched. Inputs containing NUL are compared in full against a native string tensor in the official runtime. The official public wrapper is checked separately on the prefix before the first NUL. Other CPUs and operating systems require independent validation. [Differential verifier](tools/verify_public_path.py) · [Public API comparison](tools/compare_public_api.py)

## Contributing

Public headers live in `include/`. The inference engine and embedded weights live in `src/`. After an API change, use the install tests to check that C and C++ applications can link and run with both libraries. [Example consumer project](tests/consumer/CMakeLists.txt)

For changes to tokenization or arithmetic, use the golden data in `tests/` to find the first checkpoint that changes, then compare against the official release on the target CPU. The differential verifier reads `models/language_detector.tflite` and checks its SHA-256 digest. After changing the offline tools, run `python3 -B tests/test_offline_validation.py`. [Pinned model file](https://storage.googleapis.com/mediapipe-models/language_detector/language_detector/float32/1/language_detector.tflite) · [Offline tools](tools/)

## License

Licensed under the Apache License, Version 2.0. The model weights and third-party code retain their copyright notices and applicable license terms. Both the project license and third-party notices ship with the SDK. [License](LICENSE) · [Third-party notices](THIRD-PARTY-NOTICES.txt)
