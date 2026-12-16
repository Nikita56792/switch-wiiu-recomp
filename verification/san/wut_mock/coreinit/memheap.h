#pragma once
#include <stdint.h>
typedef struct MEMHeapHeader { uint32_t tag; void *dataStart; void *dataEnd; } MEMHeapHeader;
typedef MEMHeapHeader *MEMHeapHandle;
typedef enum MEMBaseHeapType {
    MEM_BASE_HEAP_MEM1 = 0,
    MEM_BASE_HEAP_MEM2 = 1,
    MEM_BASE_HEAP_FG   = 8,
} MEMBaseHeapType;
static inline MEMHeapHandle MEMGetBaseHeapHandle(MEMBaseHeapType type) {
    (void)type;
    return NULL;
}
