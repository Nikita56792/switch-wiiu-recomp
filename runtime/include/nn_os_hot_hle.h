// Native C HLE implementations of hot Horizon OS (nn::os) SDK v1.0.0 synchronization
// and message-queue primitives (LightEvent, InternalConditionVariable, ConditionVariable,
// MessageQueue, Event, SdkMutex, nnosGetTlsValue/nnosSetTlsValue, GetCurrentThread).
//
// 100% Big-Endian PPC32 (Wii U Espresso) safe: every guest memory load/store uses le_ld*/le_st*,
// every atomic word update shares the exact 64-bucket wiiu_atomic_lock((ga >> 3) & 63) table
// with kernel.c and cpu_atomics.c, and every kernel wait/wake invokes rt_svc() directly.
#pragma once
#include <stdint.h>

#include "cpu.h"

#ifdef __cplusplus
extern "C" {
#endif

// Registers all hot nn::os native C HLE overrides via hle_override().
// Must be called after dispatch_init() and before guest code executes.
void nn_os_hot_hle_register(void);

// ---- LightEvent (nn::os::LightEventType, 12 bytes: +0x00 u32 state, +0x04 u8 isAutoClear, +0x05 u8 isInit)
void hle_nn_os_signal_light_event(Cpu *c);
void hle_nn_os_clear_light_event(Cpu *c);
void hle_nn_os_wait_light_event(Cpu *c);
void hle_nn_os_try_wait_light_event(Cpu *c);
void hle_nn_os_timed_wait_light_event(Cpu *c);

// ---- InternalConditionVariableImplByHorizon & nn::os::ConditionVariableType (+0x04 u32 cv)
void hle_nn_os_icv_signal(Cpu *c);
void hle_nn_os_icv_broadcast(Cpu *c);
void hle_nn_os_icv_wait(Cpu *c);
void hle_nn_os_signal_cv(Cpu *c);
void hle_nn_os_broadcast_cv(Cpu *c);
void hle_nn_os_wait_cv(Cpu *c);

// ---- MessageQueue (nn::os::MessageQueueType, 0x44 bytes)
void hle_nn_os_send_mq(Cpu *c);
void hle_nn_os_try_send_mq(Cpu *c);
void hle_nn_os_jam_mq(Cpu *c);
void hle_nn_os_try_jam_mq(Cpu *c);
void hle_nn_os_receive_mq(Cpu *c);
void hle_nn_os_try_receive_mq(Cpu *c);
void hle_nn_os_peek_mq(Cpu *c);
void hle_nn_os_try_peek_mq(Cpu *c);

// ---- Event (nn::os::EventType, 0x24 bytes) & InterProcessEventImplByHorizon
void hle_nn_os_signal_event(Cpu *c);
void hle_nn_os_clear_event(Cpu *c);
void hle_nn_os_wait_event(Cpu *c);
void hle_nn_os_try_wait_event(Cpu *c);
void hle_nn_os_ipe_wait(Cpu *c);

// ---- TLS C wrappers, GetCurrentThread, SdkMutexType & InternalCriticalSection::IsLockedByCurrentThread
void hle_nn_os_nnos_get_tls_value(Cpu *c);
void hle_nn_os_nnos_set_tls_value(Cpu *c);
void hle_nn_os_get_current_thread(Cpu *c);
void hle_nn_os_cs_is_locked_by_current_thread(Cpu *c);
void hle_nn_os_sdk_mutex_lock(Cpu *c);
void hle_nn_os_sdk_mutex_try_lock(Cpu *c);
void hle_nn_os_sdk_mutex_unlock(Cpu *c);

// ---- TickManager / nn::os::ConvertToTimeSpan
void hle_nn_os_tick_manager_convert_to_time_span(Cpu *c);
void hle_nn_os_convert_to_time_span(Cpu *c);

// ---- sead::Event & sead::MessageQueue direct native C fast-paths (zero lifted glue / PLT hops)
void hle_sead_event_wait(Cpu *c);
void hle_sead_event_wait_timed(Cpu *c);
void hle_sead_event_set_signal(Cpu *c);
void hle_sead_event_reset_signal(Cpu *c);
void hle_sead_mq_push(Cpu *c);
void hle_sead_mq_pop(Cpu *c);
void hle_sead_mq_peek(Cpu *c);
void hle_sead_mq_jam(Cpu *c);

#ifdef __cplusplus
}
#endif
