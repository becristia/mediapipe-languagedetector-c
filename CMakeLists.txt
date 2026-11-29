cmake_minimum_required(VERSION 3.20)
project(langid VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
if(MSVC)
  add_compile_options(/utf-8)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

option(LANGID_BUILD_STATIC "Build the static C++/C SDK" ON)
option(LANGID_BUILD_SHARED "Build the shared C++/C SDK" ON)
option(LANGID_SANITIZE "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
if(LANGID_SANITIZE)
  if(MSVC)
    message(FATAL_ERROR "LANGID_SANITIZE currently requires Clang or GCC")
  endif()
  set(LANGID_SANITIZER_OPTIONS -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
endif()
if(NOT LANGID_BUILD_STATIC AND NOT LANGID_BUILD_SHARED)
  message(FATAL_ERROR "Enable at least one SDK library")
endif()

set(LANGID_SOURCES
  src/detector.cc
  src/ngram_tokenizer.cc
  src/langid_c_api.cc
  src/utf/rune.c
  src/utf/runetype.c
)
set_source_files_properties(src/utf/rune.c src/utf/runetype.c PROPERTIES LANGUAGE CXX)

function(langid_configure target)
  target_compile_features(${target} PUBLIC cxx_std_17)
  set_target_properties(${target} PROPERTIES
    CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    POSITION_INDEPENDENT_CODE ON)
  target_include_directories(${target} PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  if(MSVC)
    target_compile_options(${target} PRIVATE /W4 /fp:strict)
  else()
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off)
    target_compile_options(${target} PRIVATE $<$<CONFIG:Release>:-O3>)
  endif()
  if(LANGID_SANITIZE)
    target_compile_options(${target} PRIVATE ${LANGID_SANITIZER_OPTIONS})
    target_link_options(${target} PUBLIC -fsanitize=address,undefined)
  endif()
endfunction()

set(LANGID_INSTALL_TARGETS)
if(LANGID_BUILD_STATIC)
  add_library(langid_static STATIC ${LANGID_SOURCES})
  add_library(langid::static ALIAS langid_static)
  langid_configure(langid_static)
  if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "^(AppleClang|Clang)$")
    # Pure C consumers link the archive without the C++ exception runtime.
    target_compile_options(langid_static PRIVATE -fno-exceptions)
  endif()
  target_compile_definitions(langid_static PUBLIC LANGID_STATIC)
  set_target_properties(langid_static PROPERTIES EXPORT_NAME static OUTPUT_NAME langid)
  if(WIN32)
    set_target_properties(langid_static PROPERTIES OUTPUT_NAME langid_static)
  endif()
  list(APPEND LANGID_INSTALL_TARGETS langid_static)
endif()
if(LANGID_BUILD_SHARED)
  add_library(langid_shared SHARED ${LANGID_SOURCES})
  add_library(langid::shared ALIAS langid_shared)
  langid_configure(langid_shared)
  target_compile_definitions(langid_shared PRIVATE LANGID_BUILDING_LIBRARY)
  set_target_properties(langid_shared PROPERTIES EXPORT_NAME shared OUTPUT_NAME langid
    VERSION ${PROJECT_VERSION} SOVERSION 0)
  list(APPEND LANGID_INSTALL_TARGETS langid_shared)
endif()

install(TARGETS ${LANGID_INSTALL_TARGETS} EXPORT langidTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES LICENSE THIRD-PARTY-NOTICES.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/langid)
install(EXPORT langidTargets NAMESPACE langid:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/langid)
configure_package_config_file(cmake/langidConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/langidConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/langid)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/langidConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/langidConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/langidConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/langid)

if(BUILD_TESTING)
  if(TARGET langid_static)
    set(LANGID_TEST_LIBRARY langid_static)
  else()
    add_library(langid_test_support STATIC ${LANGID_SOURCES})
    langid_configure(langid_test_support)
    target_compile_definitions(langid_test_support PUBLIC LANGID_STATIC)
    set(LANGID_TEST_LIBRARY langid_test_support)
  endif()
  find_package(Threads REQUIRED)
  foreach(test IN ITEMS tokenizer_runner detector_runner test_noalloc test_accuracy test_boundaries)
    add_executable(${test} "tests/${test}.cc")
    target_link_libraries(${test} PRIVATE ${LANGID_TEST_LIBRARY})
    target_include_directories(${test} PRIVATE src tests)
    target_compile_features(${test} PRIVATE cxx_std_17)
    if(NOT MSVC)
      target_compile_options(${test} PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    if(LANGID_SANITIZE)
      target_compile_options(${test} PRIVATE ${LANGID_SANITIZER_OPTIONS})
    endif()
  endforeach()
  target_link_libraries(test_boundaries PRIVATE Threads::Threads)
  if(APPLE AND NOT LANGID_SANITIZE)
    add_library(langid_allocation_probe SHARED tests/allocation_probe.cc)
    target_compile_features(langid_allocation_probe PRIVATE cxx_std_17)
    target_link_libraries(test_noalloc PRIVATE langid_allocation_probe)
    target_compile_definitions(test_noalloc PRIVATE LANGID_ALLOCATION_PROBE)
  endif()
  if(MSVC)
    set(LANGID_COMPILER_DESCRIPTION "MSVC ${MSVC_VERSION}")
  else()
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} --version
      OUTPUT_VARIABLE LANGID_COMPILER_OUTPUT OUTPUT_STRIP_TRAILING_WHITESPACE)
    string(REGEX MATCH "^[^\n]*" LANGID_COMPILER_DESCRIPTION "${LANGID_COMPILER_OUTPUT}")
  endif()
  # Embed provenance for the SDK target linked into the offline runner.
  set(langid_configuration_flags "")
  set(langid_configurations ${CMAKE_CONFIGURATION_TYPES} ${CMAKE_BUILD_TYPE})
  list(REMOVE_DUPLICATES langid_configurations)
  foreach(config IN LISTS langid_configurations)
    string(TOUPPER "${config}" upper)
    string(APPEND langid_configuration_flags "$<$<CONFIG:${config}>:${CMAKE_CXX_FLAGS_${upper}}>")
  endforeach()
  set(langid_sdk_options "$<TARGET_GENEX_EVAL:${LANGID_TEST_LIBRARY},$<TARGET_PROPERTY:${LANGID_TEST_LIBRARY},COMPILE_OPTIONS>>")
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/build-info/$<CONFIG>/sdk_build_info.h"
    CONTENT "constexpr char kSdkBuildInfo[] = R\"langid(${LANGID_COMPILER_DESCRIPTION}\n$<CONFIG>\n${CMAKE_CXX_FLAGS} ${langid_configuration_flags}\n$<JOIN:${langid_sdk_options},\n>\n)langid\";\n"
    TARGET detector_runner)
  target_include_directories(detector_runner PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/build-info/$<CONFIG>")
  target_compile_definitions(test_accuracy PRIVATE
    LANGID_COMPILER_DESCRIPTION="${LANGID_COMPILER_DESCRIPTION}")
  add_test(NAME accuracy COMMAND test_accuracy "${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark.fixture")
  set_tests_properties(accuracy PROPERTIES SKIP_RETURN_CODE 77)
  if(TARGET langid_shared)
    add_executable(test_accuracy_shared tests/test_accuracy.cc)
    target_include_directories(test_accuracy_shared PRIVATE src tests)
    target_compile_definitions(test_accuracy_shared PRIVATE LANGID_PUBLIC_ONLY
      LANGID_COMPILER_DESCRIPTION="${LANGID_COMPILER_DESCRIPTION}")
    target_link_libraries(test_accuracy_shared PRIVATE langid_shared)
    if(LANGID_SANITIZE)
      target_compile_options(test_accuracy_shared PRIVATE ${LANGID_SANITIZER_OPTIONS})
    endif()
    add_test(NAME accuracy_shared COMMAND test_accuracy_shared "${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark.fixture")
    set_tests_properties(accuracy_shared PROPERTIES SKIP_RETURN_CODE 77)
  endif()
  add_executable(make_accuracy_fixtures tests/make_accuracy_fixtures.cc)
  if(LANGID_SANITIZE)
    add_executable(ubsan_control tests/ubsan_control.cc)
    target_compile_options(ubsan_control PRIVATE ${LANGID_SANITIZER_OPTIONS})
    target_link_options(ubsan_control PRIVATE -fsanitize=address,undefined)
    add_test(NAME ubsan_failfast COMMAND ${CMAKE_COMMAND}
      "-DCONTROL=$<TARGET_FILE:ubsan_control>"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_ubsan.cmake")
  endif()
  target_compile_features(make_accuracy_fixtures PRIVATE cxx_std_17)
  if(LANGID_SANITIZE)
    target_compile_options(make_accuracy_fixtures PRIVATE ${LANGID_SANITIZER_OPTIONS})
    target_link_options(make_accuracy_fixtures PRIVATE -fsanitize=address,undefined)
  endif()
  foreach(checker IN ITEMS test_accuracy test_accuracy_shared)
    if(TARGET ${checker})
      add_test(NAME ${checker}_fixture_guards COMMAND ${CMAKE_COMMAND}
        -DGENERATOR=$<TARGET_FILE:make_accuracy_fixtures>
        -DCHECKER=$<TARGET_FILE:${checker}>
        -DFIXTURE=${CMAKE_CURRENT_SOURCE_DIR}/tests/benchmark.fixture
        -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/${checker}-fixtures
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_accuracy_fixtures.cmake)
      set_tests_properties(${checker}_fixture_guards PROPERTIES SKIP_REGULAR_EXPRESSION "SKIP:")
    endif()
  endforeach()
  add_test(NAME boundaries COMMAND test_boundaries)
  if(APPLE AND NOT CMAKE_CROSSCOMPILING AND NOT LANGID_SANITIZE)
    add_test(NAME installed_pure_c COMMAND ${CMAKE_COMMAND}
      "-DBUILD=${CMAKE_CURRENT_BINARY_DIR}" "-DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/consumer_c"
      "-DROOT=${CMAKE_CURRENT_BINARY_DIR}/installed-c/$<CONFIG>"
      "-DSDK_LIBDIR=${CMAKE_INSTALL_LIBDIR}"
      "-DSTATIC_SDK=${LANGID_BUILD_STATIC}" "-DSHARED_SDK=${LANGID_BUILD_SHARED}"
      "-DCONFIG=$<CONFIG>" "-DCC=${CMAKE_C_COMPILER}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_install_c.cmake")
  endif()
  if(NOT LANGID_SANITIZE)
    add_test(NAME no_allocations COMMAND test_noalloc)
    set_tests_properties(no_allocations PROPERTIES SKIP_RETURN_CODE 77)
    if(TARGET langid_shared)
      add_executable(test_noalloc_shared tests/test_noalloc.cc)
      target_link_libraries(test_noalloc_shared PRIVATE langid_shared)
      target_compile_features(test_noalloc_shared PRIVATE cxx_std_17)
      if(APPLE)
        target_link_libraries(test_noalloc_shared PRIVATE langid_allocation_probe)
        target_compile_definitions(test_noalloc_shared PRIVATE LANGID_ALLOCATION_PROBE)
      endif()
      add_test(NAME no_allocations_shared COMMAND test_noalloc_shared)
      set_tests_properties(no_allocations_shared PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
  foreach(kind IN ITEMS static shared)
    if(TARGET langid_${kind})
      add_executable(test_cpp_${kind} tests/test_cpp_api.cc)
      target_link_libraries(test_cpp_${kind} PRIVATE langid_${kind})
      if(LANGID_SANITIZE)
        target_compile_options(test_cpp_${kind} PRIVATE ${LANGID_SANITIZER_OPTIONS})
      endif()
      add_test(NAME cpp_${kind} COMMAND test_cpp_${kind})
      add_executable(test_c_${kind} tests/test_c_api.c)
      target_link_libraries(test_c_${kind} PRIVATE langid_${kind})
      if(LANGID_SANITIZE)
        target_compile_options(test_c_${kind} PRIVATE ${LANGID_SANITIZER_OPTIONS})
      endif()
      add_test(NAME c_${kind} COMMAND test_c_${kind})
    endif()
  endforeach()
  if(APPLE AND TARGET langid_shared)
    find_program(LANGID_NM nm REQUIRED)
    add_test(NAME symbols_readonly COMMAND ${CMAKE_COMMAND}
      -DNM=${LANGID_NM} -DLIBRARY=$<TARGET_FILE:langid_shared>
      -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_macho.cmake)
  endif()
endif()
