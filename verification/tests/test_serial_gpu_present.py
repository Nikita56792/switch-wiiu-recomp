#!/usr/bin/env python3
"""Production diagnostic present routing, retirement enforcement and interval logs."""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function
ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'runtime/nvn/gx2/gx2_device.c').read_text()
code=r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define GX2_FIFO_CAP 4u
#define GX2_JOB_PRESENT 2
#define LOG log_fn
typedef uint64_t OSTime;
typedef struct { int id; } NvnTexture;
typedef struct { int kind; union { struct { NvnTexture *tex; bool has_crop; int crop[4]; } present; } u; } Gx2FifoJob;
static Gx2FifoJob s_fifo[4];
static struct {bool initialized,rpc_shutdown;void *owner_thread,*rpc_mtx,*rpc_done_cv;uint64_t cpu_rpc_wait_ns,cpu_frame_start_ns,last_cpu_frame_ns,last_cpu_wait_ns;uint32_t in_flight_presents,fifo_tail,fifo_head,fifo_waiters;int swap_interval;} g_gx2={.initialized=true,.owner_thread=(void*)1};
static uint32_t g_gx2_in_rpc;
static bool s_gfx_serial_present,s_gfx_serial_config_read,is_owner,file_present;
static unsigned locks,presents,syncs,waits,flushes,execs,logs,opens;
static char config_char='0';
static uint64_t issued,submitted,retired,clock_ns;
static int hw_interval;
static void log_fn(const char *fmt,...) {(void)fmt;logs++;}
static FILE *mock_fopen(const char *p,const char *m) {assert(strstr(p,"acnh_gfx_serial.txt"));(void)m;opens++;if(!file_present)return NULL;FILE *f=tmpfile();assert(f);fputc(config_char,f);rewind(f);return f;}
#define fopen mock_fopen
static void *OSGetCurrentThread(void) {return is_owner?(void*)1:(void*)2;}
static uint64_t wiiu_time_ns(void) {return ++clock_ns;}
static void wiiu_mutex_lock(void *p) {(void)p;assert(!locks);locks++;}
static void wiiu_mutex_unlock(void *p) {(void)p;assert(locks==1);locks--;}
static void wiiu_cond_wait(void *a,void *b) {(void)a;(void)b;assert(0);}
static void gx2_atomic_add_u32(uint32_t *p,int n) {*p+=(uint32_t)n;}
static uint32_t desc_ring_write_tail(void) {return 0u;}
static void gx2_drain_desc_ops_to(uint32_t target) {(void)target;}
static void fifo_publish_tail_locked(void) {assert(locks);g_gx2.fifo_tail++;}
static void gx2_present(NvnTexture *t,const int *c) {(void)t;(void)c;assert(!locks);presents++;issued++;}
static void GX2Flush(void) {assert(!locks);flushes++;submitted=issued;}
static OSTime GX2GetLastSubmittedTimeStamp(void) {return submitted;}
static OSTime GX2GetRetiredTimeStamp(void) {return retired;}
static void GX2WaitTimeStamp(OSTime t) {assert(!locks);waits++;retired=t;}
// Deliberately leave GX2 work unretired after the Cemu-style DrawDone path.
static void sync_on_owner(void *a) {(void)a;assert(!locks);syncs++;}
static void gx2_exec_on_owner(void (*fn)(void*),void *arg) {
    assert(!locks);execs++;
    if(!is_owner) {
        while(g_gx2.fifo_head<g_gx2.fifo_tail) {
            Gx2FifoJob *j=&s_fifo[g_gx2.fifo_head++&(GX2_FIFO_CAP-1)];
            assert(j->kind==GX2_JOB_PRESENT);gx2_present(j->u.present.tex,j->u.present.has_crop?j->u.present.crop:NULL);g_gx2.in_flight_presents--;
        }
    }
    fn(arg);
}
static void swap_interval_on_owner(void *a) {hw_interval=*(int*)a;}
'''
for name,marker in [('read_gfx_serial_config','static void read_gfx_serial_config('),('serial_present_drain_on_owner','static void serial_present_drain_on_owner('),('serial_present_wait','static void serial_present_wait('),('backend_present','void backend_present('),('backend_set_swap_interval','void backend_set_swap_interval(')]:
    code+=function(s[s.index(marker):],name)+'\n'
code+=r'''
int main(void) {
    read_gfx_serial_config();assert(!s_gfx_serial_present && opens==1);
    file_present=true;config_char='1';read_gfx_serial_config();assert(!s_gfx_serial_present && opens==1);
    s_gfx_serial_config_read=false;read_gfx_serial_config();assert(s_gfx_serial_present && opens==2);
    NvnTexture tex={1};
    s_gfx_serial_present=false;backend_present(&tex,NULL);
    assert(presents==0 && waits==0 && execs==0 && g_gx2.in_flight_presents==1);
    // Clear the queued default-mode frame before the independent enabled case.
    g_gx2.fifo_head=g_gx2.fifo_tail;g_gx2.in_flight_presents=0;
    s_gfx_serial_present=true;backend_present(&tex,NULL);
    assert(presents==1 && syncs==1 && waits==1 && retired==submitted && !locks);
    assert(g_gx2.in_flight_presents==0);
    puts("PASS: opt-in producer present drains its FIFO job then waits GPU retirement after unlocking");
    is_owner=true;backend_present(&tex,NULL);
    assert(presents==2 && syncs==2 && waits==2 && retired==submitted && !locks);
    puts("PASS: owner present executes the drain directly without self-queueing or recursion");
    s_gfx_serial_present=false;unsigned e=execs;backend_present(&tex,NULL);
    assert(presents==3 && execs==e && waits==2);
    puts("PASS: absent/off configuration preserves asynchronous behavior; configuration reads once");
    unsigned l=logs;
    for(unsigned i=0;i<12;i++)backend_set_swap_interval(i==0?-5:8);
    assert(logs==l+8 && g_gx2.swap_interval==4 && hw_interval==4);
    puts("PASS: requested swap interval clamp unchanged and diagnostics capped at8 calls");
    return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='acnh-serial-present-') as tmp:
    c=Path(tmp)/'test.c';exe=Path(tmp)/'test';c.write_text(code)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(c),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
