# mediapipe-languagedetector-c

[English](README.md) · **简体中文**

面向 C 和 C++ 应用的离线文本语言识别 SDK。输入一段 UTF-8 文本，SDK 返回概率最高的语言标签、模型给出的原始概率和可靠性标志。模型共有 111 个类别，包含 `en`、`zh` 和 `unknown` 等标签。[完整标签表](tests/labels.txt)

推理引擎仅依赖 C++17 标准库，MediaPipe Language Detector 的权重编入库内。应用可以链接静态库或动态库，部署时无需单独分发模型文件。

## 目录

- [构建与安装](#构建与安装)
- [使用示例](#使用示例)
- [接口约定](#接口约定)
- [测试](#测试)
- [参与贡献](#参与贡献)
- [许可证](#许可证)

## 构建与安装

构建需要 CMake 3.20 或更高版本，以及支持 C11 和 C++17 的编译器。下面以 macOS arm64 和单配置 CMake 生成器为例，从仓库根目录构建 Release 并安装到 `dist/macos-arm64/`。

```sh
cmake -S . -B .tmp/build -DCMAKE_BUILD_TYPE=Release
cmake --build .tmp/build --parallel
cmake --install .tmp/build --prefix "$PWD/dist/macos-arm64"
```

安装目录包含公共头文件、库文件、`find_package` 所需的 CMake 配置和第三方许可声明。

| CMake 选项 | 默认值 | 用途 |
| --- | --- | --- |
| `LANGID_BUILD_STATIC` | `ON` | 构建静态库，导出目标 `langid::static` |
| `LANGID_BUILD_SHARED` | `ON` | 构建动态库，导出目标 `langid::shared` |
| `BUILD_TESTING` | `ON` | 构建测试和诊断程序。仅构建 SDK 时可设为 `OFF` |
| `LANGID_SANITIZE` | `OFF` | 使用 Clang 或 GCC 时启用 AddressSanitizer 和 UndefinedBehaviorSanitizer |

至少开启一种库。构建 SDK、运行推理和执行默认 CTest 均可离线完成。Python 和官方运行时用于额外的离线验证。

## 使用示例

在 `.tmp/example/` 中保存下面三个文件。两个程序都识别 `Hello world!`，分别演示 C++ 对象和 C 句柄的用法。

### C++ 示例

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

### C 示例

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

### 链接与运行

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

两种接口都可以选择任一库目标。静态目标会向调用方传递 `LANGID_STATIC`，手动链接静态库时请自行定义该宏。使用 C++ 动态接口时，应用与 SDK 需要兼容的编译器和标准库 ABI。在已验证的 macOS arm64 环境中，纯 C 工程可以只启用 C 语言。[纯 C 接入示例](tests/consumer_c/CMakeLists.txt)

在仓库根目录编译并运行示例。

```sh
cmake -S .tmp/example -B .tmp/example/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/dist/macos-arm64"
cmake --build .tmp/example/build --parallel
.tmp/example/build/detect_cpp
.tmp/example/build/detect_c
```

在已验证的 Apple M6 上，两个程序各输出一行 `en 0.954661 true`。

## 接口约定

| 结果字段 | 含义 |
| --- | --- |
| `language` | Top-1 标签。概率相同时取标签表中索引较小的一项 |
| `confidence` | 该类别的原始 `float` 概率，范围为 `[0, 1]` |
| `is_reliable` | 标签为 `unknown` 时为 `false`，其余标签按 `confidence >= threshold` 判定 |

- **输入长度**按 UTF-8 字节计算，缓冲区末尾无需 NUL。要传入包含 NUL 的三个字节，C++ 可使用 `std::string_view{"a\0b", 3}`，C 则向 `langid_detect` 传入 `"a\0b"` 和长度 `3`。模型最多使用 126 个正文 token，另有首尾标记。
- **阈值**在构造时设置，有效范围为 `[0, 1]`。C++ 默认值为 `0.5f`，C 接口在创建句柄时显式传入。超出范围或非有限的值回退到 `0.5f`。低于阈值时仍返回原始标签和概率。数字、标点和 Emoji 也按同一模型推理。
- **标签由库持有**。C++ 返回的 `std::string_view` 和 C 返回的 `const char*` 均指向静态只读字符串。标签在销毁实例后仍然有效，直至库卸载。
- **同一实例可并发调用**。创建 C 句柄时允许分配内存，首次及后续推理均使用栈上工作区，无堆分配、无锁。销毁实例前应等待所有调用结束。
- `langid_create` 分配失败时返回 `NULL`。对有效句柄，`langid_detect(handle, NULL, 0)` 按空字符串推理。句柄为空，或文本指针为空且长度非零时，返回 `unknown`、`0.0f`、`false`。`langid_destroy(NULL)` 可安全调用。

完整声明见 [C++ 头文件](include/langid.hpp) 和 [C 头文件](include/langid_c_api.h)。

## 测试

完成默认构建后，在仓库根目录运行验收测试。

```sh
ctest --test-dir .tmp/build --output-on-failure
```

黄金测试按名称、类型、形状和原始位模式核对预处理、中间张量及完整的 111 类概率。参考环境固定为 macOS 27.2.1（26B131）、arm64／Apple M6、Apple Clang 21.0.0，对照 MediaPipe v1.2.3 发布库及其 LiteRT v2.3.0 依赖的 CPU 执行路径。逐位复现要求最近偶数舍入，并关闭非正规数置零。

在该环境的已测集合中，70 条黄金输入的 118,892 个检查点逐位相同，另外 1,000 条随机输入通过差分，160 条文本的公开接口 Top-1 标签与概率位全部一致。含 NUL 的完整输入与官方原生字符串张量比较，官方公开包装层另按首个 NUL 前的字节核对。其他 CPU 和系统需要独立验收。[逐位差分工具](tools/verify_public_path.py) · [公开接口对比工具](tools/compare_public_api.py)

## 参与贡献

公开接口位于 `include/`，推理实现及固化权重位于 `src/`。修改接口时，可用安装消费测试核对 C 和 C++ 调用方与两种库的链接。[消费工程](tests/consumer/CMakeLists.txt)

修改分词或数值实现时，先用 `tests/` 下的黄金集定位首个变化的检查点，再在目标 CPU 上与官方发布库比对。差分工具从 `models/language_detector.tflite` 读取模型并核对 SHA-256。修改离线工具后可运行 `python3 -B tests/test_offline_validation.py`。[固定模型文件](https://storage.googleapis.com/mediapipe-models/language_detector/language_detector/float32/1/language_detector.tflite) · [离线工具](tools/)

## 许可证

项目采用 Apache License 2.0。模型权重及第三方代码保留原有版权声明和适用许可条款。项目许可证与第三方声明随 SDK 一起分发。[许可证](LICENSE) · [第三方声明](THIRD-PARTY-NOTICES.txt)
