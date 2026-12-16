#pragma once
#include <coreinit/memheap.h>
static inline void *MEMAllocFromFrmHeapEx(MEMHeapHandle heap, uint32_t size, int alignment) {
    (void)heap; (void)size; (void)alignment;
    return NULL;
}
