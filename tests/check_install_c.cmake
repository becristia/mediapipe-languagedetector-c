set(config_args)
if(CONFIG)
  list(APPEND config_args --config "${CONFIG}")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --install "${BUILD}" ${config_args}
  --prefix "${ROOT}/sdk" COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${SOURCE}" -B "${ROOT}/consumer"
  "-DCMAKE_C_COMPILER=${CC}" "-DCMAKE_BUILD_TYPE=${CONFIG}"
  "-Dlangid_DIR=${ROOT}/sdk/${SDK_LIBDIR}/cmake/langid"
  COMMAND_ERROR_IS_FATAL ANY)
set(targets)
if(STATIC_SDK)
  list(APPEND targets consumer_c_static)
endif()
if(SHARED_SDK)
  list(APPEND targets consumer_c_shared)
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${ROOT}/consumer" --target ${targets}
  ${config_args} COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${ROOT}/consumer"
  -C "${CONFIG}" --output-on-failure COMMAND_ERROR_IS_FATAL ANY)
