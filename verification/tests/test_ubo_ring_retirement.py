#!/usr/bin/env python3
"""Production ring-fence regression: late reads must precede storage reuse."""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function

ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'runtime/nvn/gx2/gx2_replay.c').read_text()
alloc=function(s[s.index('static __attribute__((noinline)) uint8_t *ubo_ring_alloc('):],'ubo_ring_alloc')
flip=function(s[s.index('void gx2_replay_flip_ubo_ring(void) {'):],'gx2_replay_flip_ubo_ring')
assert 'ubo_ring_record_fence(true);' in alloc
assert 'ubo_ring_wait_reuse(next_half);' in alloc
assert 'ubo_ring_record_fence(g_gx2.frame_ubo_wraps != 0u)' in flip
assert 'ubo_ring_wait_reuse(next_half);' in flip
code=r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#define UBO_RING_SLOTS 3u
typedef uint64_t OSTime;
static struct { uint32_t ubo_ring_half; OSTime ubo_half_ts[3]; uint32_t ubo_half_hwm[3]; uint32_t ubo_frame_used_mask; } s_st;
static struct { uint64_t flip_wait_ns; } g_gx2;
static uint64_t s_ring_reuse_wait_ns, s_ring_reuse_waits;
static OSTime issued, submitted, retired, waited;
static unsigned flushes, waits;
static uint64_t wiiu_time_ns(void) {static uint64_t t;return ++t;}
static void gx2_replay_flush_staged_cpu_to_gpu(void) {}
static void GX2Flush(void) {submitted=issued;flushes++;}
static OSTime GX2GetLastSubmittedTimeStamp(void) {return submitted;}
static OSTime GX2GetRetiredTimeStamp(void) {return retired;}
static void GX2WaitTimeStamp(OSTime ts) {waited=ts;retired=ts;waits++;}
'''
code+=function(s,'ubo_ring_record_fence')+'\n'+function(s,'ubo_ring_wait_reuse')
code+=r'''
int main(void) {
    // A -> B: A's old exit fence covers only commands issued through 100.
    // B was not written this frame, so B keeps its old (already-retired) fence -> 0 synchronous drain!
    s_st.ubo_ring_half=0; s_st.ubo_half_hwm[0]=64; s_st.ubo_frame_used_mask=(1u<<0); issued=100;
    s_st.ubo_half_hwm[1]=64; s_st.ubo_half_ts[1]=50; retired=50;
    assert(ubo_ring_record_fence(true)==100);
    ubo_ring_wait_reuse(1); assert(waits==0); // B already retired from 2 frames ago!
    // Draw after that fence still has an A-backed binding, while allocations use B.
    s_st.ubo_ring_half=1; s_st.ubo_half_hwm[1]=64; s_st.ubo_frame_used_mask|=(1u<<1); issued=150;
    ubo_ring_record_fence(true); ubo_ring_wait_reuse(2); assert(waits==0);
    assert(s_st.ubo_half_ts[0]==150 && s_st.ubo_half_ts[1]==150);
    // C -> A: waiting A's original 100 fence would permit overwriting late reads.
    s_st.ubo_ring_half=2; s_st.ubo_half_hwm[2]=64; s_st.ubo_frame_used_mask|=(1u<<2); issued=200;
    ubo_ring_record_fence(true); ubo_ring_wait_reuse(0);
    assert(waits==1 && waited==200 && retired==200 && flushes==3);
    for(unsigned i=0;i<3;i++) assert(s_st.ubo_half_ts[i]==200);
    puts("PASS: late old-half reads after its first fence are covered before reuse after multiple wraps");
    // Frame flip with wraps also needs a fresh fence for every half touched this frame.
    issued=250; ubo_ring_record_fence(true); ubo_ring_wait_reuse(1);
    assert(waited==250 && waits==2);
    puts("PASS: wrapped frame flip waits the fresh fence before reusing another half");
    // Without intra-frame wraps, previous frame bindings have all been cleared.
    // Only current half's fence advances; no unconditional full-frame GPU wait.
    s_st.ubo_ring_half=0; s_st.ubo_frame_used_mask=(1u<<0); s_st.ubo_half_ts[1]=150; issued=300;
    ubo_ring_record_fence(false); ubo_ring_wait_reuse(1);
    assert(s_st.ubo_half_ts[0]==300 && s_st.ubo_half_ts[1]==150 && waits==2);
    puts("PASS: unwrapped frame flip preserves per-half asynchronous retirement");
    return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='acnh-ring-fence-') as tmp:
    c=Path(tmp)/'test.c'; exe=Path(tmp)/'test';c.write_text(code)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(c),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
