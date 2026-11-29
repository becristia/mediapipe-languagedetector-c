#include <math.h>
#include <string.h>

#include "langid_c_api.h"

int main(void) {
  LangIdHandle* handle = langid_create(0.5f);
  if (!handle) return 1;
  const char* text = "Hello world!";
  LangIdResult result = langid_detect(handle, text, strlen(text));
  if (strcmp(result.language, "en") || !isfinite(result.confidence) || !result.is_reliable) return 2;
  LangIdResult empty = langid_detect(handle, NULL, 0);
  LangIdResult empty_string = langid_detect(handle, "", 0);
  if (strcmp(empty.language, empty_string.language) || empty.confidence != empty_string.confidence) return 3;
  LangIdResult bad_pointer = langid_detect(handle, NULL, 1);
  LangIdResult bad_handle = langid_detect(NULL, text, strlen(text));
  if (strcmp(bad_pointer.language, "unknown") || bad_pointer.confidence != 0 || bad_pointer.is_reliable) return 4;
  if (strcmp(bad_handle.language, "unknown") || bad_handle.confidence != 0 || bad_handle.is_reliable) return 5;
  char embedded_nul[] = {'a', '\0', 'b'};
  result = langid_detect(handle, embedded_nul, sizeof(embedded_nul));
  if (!isfinite(result.confidence)) return 6;
  const float invalid_thresholds[] = {-1.f, 2.f, NAN, INFINITY};
  for (size_t i = 0; i < sizeof(invalid_thresholds) / sizeof(invalid_thresholds[0]); ++i) {
    LangIdHandle* fallback = langid_create(invalid_thresholds[i]);
    if (!fallback) return 7;
    LangIdResult fallback_result = langid_detect(fallback, text, strlen(text));
    langid_destroy(fallback);
    if (strcmp(fallback_result.language, "en") || !fallback_result.is_reliable) return 8;
  }
  LangIdHandle* zero_threshold = langid_create(0.f);
  LangIdHandle* one_threshold = langid_create(1.f);
  if (!zero_threshold || !one_threshold) return 9;
  LangIdResult base_en = langid_detect(handle, text, strlen(text));
  LangIdResult zero_res = langid_detect(zero_threshold, text, strlen(text));
  LangIdResult one_res = langid_detect(one_threshold, text, strlen(text));
  langid_destroy(zero_threshold);
  langid_destroy(one_threshold);
  if (!zero_res.is_reliable || one_res.is_reliable) return 10;
  LangIdHandle* exact_threshold = langid_create(base_en.confidence);
  LangIdHandle* above_threshold = langid_create(nextafterf(base_en.confidence, 2.f));
  if (!exact_threshold || !above_threshold) return 11;
  LangIdResult exact_res = langid_detect(exact_threshold, text, strlen(text));
  LangIdResult above_res = langid_detect(above_threshold, text, strlen(text));
  langid_destroy(exact_threshold);
  langid_destroy(above_threshold);
  if (!exact_res.is_reliable || above_res.is_reliable) return 12;
  langid_destroy(handle);
  langid_destroy(NULL);
  return 0;
}
