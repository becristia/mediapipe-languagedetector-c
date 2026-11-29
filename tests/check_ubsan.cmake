execute_process(COMMAND "${CMAKE_COMMAND}" -E env "UBSAN_OPTIONS=halt_on_error=0" "${CONTROL}"
  RESULT_VARIABLE status ERROR_VARIABLE diagnostic)
if(status STREQUAL "0" OR NOT diagnostic MATCHES "signed integer overflow")
  message(FATAL_ERROR "UBSan control did not fail on signed overflow: ${status} ${diagnostic}")
endif()
