#pragma once

#include <stdbool.h>
#include <stddef.h>

#include "langid_export.h"

#ifdef __cplusplus
#define LANGID_NOEXCEPT noexcept
extern "C" {
#else
#define LANGID_NOEXCEPT
#endif

typedef struct LangIdHandle LangIdHandle;

typedef struct {
  /* Borrowed static label; valid until the library is unloaded. */
  const char* language;
  float confidence;
  bool is_reliable;
} LangIdResult;

LANGID_API LangIdHandle* langid_create(float threshold) LANGID_NOEXCEPT;
LANGID_API LangIdResult langid_detect(const LangIdHandle* handle,
                                    const char* utf8_text,
                                    size_t byte_len) LANGID_NOEXCEPT;
LANGID_API void langid_destroy(LangIdHandle* handle) LANGID_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#undef LANGID_NOEXCEPT
