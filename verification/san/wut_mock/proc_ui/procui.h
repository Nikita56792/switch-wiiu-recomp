#pragma once
#include <stdint.h>
typedef enum ProcUICallbackType {
    PROCUI_CALLBACK_ACQUIRE = 0,
    PROCUI_CALLBACK_RELEASE = 1,
    PROCUI_CALLBACK_EXIT    = 2,
} ProcUICallbackType;
typedef uint32_t (*ProcUICallback)(void *context);
static inline void ProcUIRegisterCallback(ProcUICallbackType type, ProcUICallback cb,
                                          void *context, uint32_t priority) {
    (void)type; (void)cb; (void)context; (void)priority;
}
