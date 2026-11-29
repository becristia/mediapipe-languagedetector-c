cmake_minimum_required(VERSION 3.24)
project(langid_official_reference LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(MSVC)
  add_compile_options(/fp:strict)
else()
  add_compile_options(-fno-fast-math -ffp-contract=off)
endif()

set(MEDIAPIPE_SOURCE_DIR "" CACHE PATH "Pinned MediaPipe source directory")
set(LITERT_SOURCE_DIR "" CACHE PATH "Pinned and patched LiteRT source directory")
if(NOT EXISTS "${MEDIAPIPE_SOURCE_DIR}/WORKSPACE" OR
   NOT EXISTS "${LITERT_SOURCE_DIR}/tflite/CMakeLists.txt")
  message(FATAL_ERROR "Prepare the pinned official sources first")
endif()

set(TFLITE_ENABLE_XNNPACK OFF CACHE BOOL "" FORCE)
set(TFLITE_ENABLE_GPU OFF CACHE BOOL "" FORCE)
set(TFLITE_ENABLE_NNAPI OFF CACHE BOOL "" FORCE)
set(TFLITE_ENABLE_EXTERNAL_DELEGATE OFF CACHE BOOL "" FORCE)
set(TFLITE_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory("${LITERT_SOURCE_DIR}/tflite" litert EXCLUDE_FROM_ALL)
target_include_directories(tensorflow-lite PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

set(CUSTOM_OP_DIR "${MEDIAPIPE_SOURCE_DIR}/mediapipe/tasks/cc/text/language_detector/custom_ops")
add_executable(langid_reference
  reference_runner.cc
  "${CUSTOM_OP_DIR}/ngram_hash.cc"
  "${CUSTOM_OP_DIR}/kmeans_embedding_lookup.cc"
  "${CUSTOM_OP_DIR}/utils/ngram_hash_ops_utils.cc"
  "${CUSTOM_OP_DIR}/utils/hash/murmur.cc"
  "${CUSTOM_OP_DIR}/utils/utf/rune.c"
  "${CUSTOM_OP_DIR}/utils/utf/runetype.c"
)
target_include_directories(langid_reference PRIVATE
  "${MEDIAPIPE_SOURCE_DIR}" "${LITERT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(langid_reference PRIVATE tensorflow-lite absl::base absl::bits)
set_property(TARGET langid_reference PROPERTY CXX_STANDARD 20)
