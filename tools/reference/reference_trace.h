#pragma once

#include <cstddef>

// Observation only: copy an already computed value, never change arithmetic.
void LangidReferenceRecord(const char* name, const char* type, const void* data,
                           std::size_t count, std::size_t width);
