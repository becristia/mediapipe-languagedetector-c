#pragma once

#if defined(LANGID_STATIC)
#define LANGID_API
#elif defined(_WIN32)
#if defined(LANGID_BUILDING_LIBRARY)
#define LANGID_API __declspec(dllexport)
#else
#define LANGID_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define LANGID_API __attribute__((visibility("default")))
#else
#define LANGID_API
#endif
