#!/usr/bin/env python3
"""Compile production fence replay, sync publication/wait and GX2 timestamp backend."""
from pathlib import Path
import re
import subprocess
import tempfile
from test_replay_buffer_cache import function
ROOT=Path(__file__).resolve().parents[1]
r=(ROOT/'runtime/nvn/gx2/gx2_replay.c').read_text()
o=(ROOT/'runtime/nvn/objects.c').read_text()
d=(ROOT/'runtime/nvn/gx2/gx2_device.c').read_text()
assert re.search(r'case CMD_FENCE_SYNC:\s+handle_fence_sync\(\(const CmdRec1 \*\)p\);', r)

def macro_function(source, marker):
    start=source.index(marker); brace=source.index('{',start);end=brace+1;depth=1
    while depth:
        depth+=(source[end]=='{')-(source[end]=='}');end+=1
    return source[start:end]

code=r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#define LOG(...) ((void)0)
#define GX2_FIFO_CAP 2
#define GX2_JOB_FENCE 1
#define NVN_FN(name) static void name(Cpu *c)
#define A(i) c->x[i]
#define RET(v) (c->x[0]=(v))
typedef uint64_t OSTime;
typedef struct { uint64_t x[8]; } Cpu;
typedef struct { uint16_t op; uint8_t hdr_sz, flags; uint32_t size; uint64_t x[1]; } CmdRec1;
typedef struct { bool sleeping; } KThread;
typedef struct { volatile int signaled; volatile uint32_t pending; volatile uint64_t seq,batch_seq; } NvnSync;
static NvnSync sync_obj;
static KThread thread;
static struct { bool initialized,rpc_shutdown; void *owner_thread,*rpc_mtx,*rpc_done_cv; uint64_t submit_seq,cpu_rpc_wait_ns; uint32_t fifo_tail; } g_gx2={.initialized=true,.owner_thread=(void*)1};
static struct { uint64_t seq; OSTime ts; bool done; } s_fence_ts[64];
static uint64_t s_fence_submitted_seq, s_fence_retired_seq;
typedef struct { int kind; union { struct { uint64_t seq; } fence; } u; } Gx2FifoJob;
static Gx2FifoJob s_fifo[2];
static uint32_t g_gx2_in_rpc;
static OSTime issued,submitted,retired;
static unsigned gpu_waits,staged_flushes,batch_waits;
static uint64_t cpu_done,clock_ns;
static void (*on_batch_wait)(void);
static void *OSGetCurrentThread(void) {return (void*)1;}
static void wiiu_mutex_lock(void *p) {(void)p;}
static void wiiu_mutex_unlock(void *p) {(void)p;}
static void wiiu_cond_broadcast(void *p) {(void)p;}
static void wiiu_cond_wait(void *a,void *b) {(void)a;(void)b;assert(0);}
static void fifo_wait_space_locked(void) {}
static void fifo_publish_tail_locked(void) {}
static uint64_t wiiu_time_ns(void) {return ++clock_ns;}
static void wiiu_sleep_ns(uint64_t n) {clock_ns+=n;}
static void gx2_atomic_add_u32(uint32_t *p,int n) {*p+=(uint32_t)n;}
static void GX2Flush(void) {assert(staged_flushes>=3);submitted=issued;}
static OSTime GX2GetLastSubmittedTimeStamp(void) {return submitted;}
static OSTime GX2GetRetiredTimeStamp(void) {return retired;}
static void GX2WaitTimeStamp(OSTime t) {gpu_waits++;retired=t;}
static void GX2DrawDone(void) {gpu_waits++;retired=submitted;}
static void backend_sync(void) {GX2DrawDone();}
static NvnSync *sync_of(uint64_t guest) {(void)guest;return &sync_obj;}
static KThread *kernel_current_thread(void) {return &thread;}
static uint64_t backend_batch_done_seq(void) {return cpu_done;}
static void backend_wait_batch_seq(uint64_t n) {batch_waits++;assert(on_batch_wait);on_batch_wait();cpu_done=n;}
static void upd_ubo_flush_dirty(void) {staged_flushes++;}
static void ubo_ring_flush_dirty(void) {staged_flushes++;}
static void tex2d_pools_flush_dirty(void) {staged_flushes++;}
static void gx2_replay_flush_staged_cpu_to_gpu(void) {ubo_ring_flush_dirty(); tex2d_pools_flush_dirty();}
static void gx2_flush_staged_cpu_to_gpu_hook(void) {gx2_replay_flush_staged_cpu_to_gpu();}
'''
for name in ['backend_fence_seq','backend_seq_is_done','backend_wait_seq']:
    code+=function(d[d.index(('uint64_t ' if name=='backend_fence_seq' else 'bool ' if name=='backend_seq_is_done' else 'void ')+name+'('):],name)+'\n'
code+=function(o,'nvn_sync_set_seq')+'\n'
code+=function(r,'handle_fence_sync')+'\n'
code+=macro_function(o,'NVN_FN(nvnSyncWait)')+'\n'
code+=r'''
static void replay_fence(void) {CmdRec1 cmd={0,16,0,16,{99}};staged_flushes=0;handle_fence_sync(&cmd);}
int main(void) {
    Cpu c={{99,0}};
    sync_obj.pending=1; // recorded but not submitted: global CPUdone==0 is irrelevant
    nvnSyncWait(&c);assert(c.x[0]==2);
    sync_obj.batch_seq=7;cpu_done=7; // even CPU completion does not publish the fence
    c.x[0]=99;nvnSyncWait(&c);assert(c.x[0]==2);
    puts("PASS: pending/unsubmitted fence never polls complete from CPU batch counters");
    cpu_done=6;issued=1234;retired=0;on_batch_wait=replay_fence;
    c=(Cpu){{99,~0ull}};nvnSyncWait(&c);
    assert(c.x[0]==0 && batch_waits==1 && gpu_waits==1 && retired==1234);
    assert(!sync_obj.pending && sync_obj.seq && !thread.sleeping);
    puts("PASS: blocking wait reloads published GPU sequence after CPU replay, then waits real retirement");
    sync_obj.pending=1;sync_obj.seq=0;sync_obj.batch_seq=8;issued=1240;
    replay_fence();cpu_done=8;
    c=(Cpu){{99,0}};nvnSyncWait(&c);assert(c.x[0]==2 && retired==1234);
    retired=1240;c.x[0]=99;nvnSyncWait(&c);assert(c.x[0]==0);
    puts("PASS: replayed fence polls TIMEOUT until GX2 timestamp actually retires");
    sync_obj.pending=1;sync_obj.seq=0;sync_obj.batch_seq=0;
    c=(Cpu){{99,1000}};nvnSyncWait(&c);assert(c.x[0]==2 && !thread.sleeping && gpu_waits==1);
    puts("PASS: finite wait for an unsubmitted fence times out without false completion");
    return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='acnh-gpu-fence-') as tmp:
    c=Path(tmp)/'test.c';exe=Path(tmp)/'test';c.write_text(code)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(c),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
