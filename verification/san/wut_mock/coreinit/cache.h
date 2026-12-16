#pragma once
#include <stdint.h>
static inline void DCFlushRange(void *addr, uint32_t size) { (void)addr; (void)size; }
static inline void DCStoreRange(void *addr, uint32_t size) { (void)addr; (void)size; }
static inline void DCInvalidateRange(void *addr, uint32_t size) { (void)addr; (void)size; }
