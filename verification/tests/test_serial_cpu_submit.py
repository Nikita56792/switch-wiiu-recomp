#!/usr/bin/env python3
"""Exercise production batch publication and opt-in CPU replay serialization."""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function

ROOT = Path(__file__).resolve().parents[1]
s = (ROOT / 'runtime/nvn/gx2/gx2_device.c').read_text()
init = function(s[s.index('void gx2_device_init('):], 'gx2_device_init')
assert 'read_gfx_submit_config();' in init
code = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#define GX2_FIFO_CAP 8u
#define GX2_JOB_BATCH 1u
#define LOG(...) ((void)0)
typedef struct {int kind;union {struct {int count;uint64_t seq,handles[32];} batch;} u;} Gx2FifoJob;
static Gx2FifoJob s_fifo[GX2_FIFO_CAP];
static struct {bool initialized,rpc_shutdown;void *owner_thread,*rpc_mtx,*rpc_done_cv;uint32_t fifo_tail,batch_submit_hi_pre,batch_submit_lo,batch_submit_hi_post;} g_gx2={.initialized=true,.owner_thread=(void*)1};
static volatile uint32_t g_gx2_replaying;
static uint64_t s_batch_submit_seq;
static uint64_t s_batch_pub_seq;
static bool s_batch_pub_inited;
static bool s_gfx_submit_serial,s_gfx_submit_config_read,is_owner,file_present;
static unsigned opens,locks,publishes,waits,replays,pins,pinned_count,desc_drains;
static char config_char='0';
static uint64_t submitted,done,last_pinned,expected_handle;
static FILE *mock_fopen(const char *p,const char *m) {
    assert(!strcmp(p,"/vol/external01/acnh_gfx_submit_serial.txt"));
    assert(!strcmp(m,"rb"));opens++;
    if(!file_present)return NULL;
    FILE *f=tmpfile();assert(f);fputc(config_char,f);rewind(f);return f;
}
#define fopen mock_fopen
static void *OSGetCurrentThread(void) {return is_owner?(void*)1:(void*)2;}
static void wiiu_mutex_lock(void *m) {(void)m;assert(!locks);locks++;}
static void wiiu_mutex_unlock(void *m) {(void)m;assert(locks==1);locks--;}
static void wiiu_cond_wait(void *cv,void *m) {(void)cv;(void)m;assert(0);}
static void wiiu_cond_broadcast(void *cv) {(void)cv;}
static uint32_t desc_ring_write_tail(void) {return 0u;}
static void gx2_drain_desc_ops_to(uint32_t target) {(void)target;desc_drains++;}
static void fifo_wait_space_locked(void) {assert(locks);}
static uint64_t seq64_load(const volatile uint32_t *a,const volatile uint32_t *b,const volatile uint32_t *c) {(void)a;(void)b;(void)c;return submitted;}
static void seq64_store(volatile uint32_t *a,volatile uint32_t *b,volatile uint32_t *c,uint64_t v) {(void)a;(void)b;(void)c;assert(locks);submitted=v;}
static uint64_t backend_batch_submit_seq(void) {return submitted;}
static void nvn_cmdbuf_on_submit(const uint64_t *h,int n,uint64_t seq) {
    assert(!locks && n>0 && h[0]==expected_handle);pins++;pinned_count+=(unsigned)n;last_pinned=seq;
}
static void fifo_publish_tail_with_desc_locked(uint32_t desc_tail) {
    (void)desc_tail;
    assert(locks && last_pinned==submitted);
    Gx2FifoJob *j=&s_fifo[g_gx2.fifo_tail&(GX2_FIFO_CAP-1)];
    assert(j->kind==GX2_JOB_BATCH && j->u.batch.seq==submitted && j->u.batch.handles[0]==expected_handle);
    expected_handle+=(unsigned)j->u.batch.count;publishes++;g_gx2.fifo_tail++;
}
static void backend_wait_batch_seq(uint64_t seq) {
    // Completing CPU replay here must need no GPU API or GPU fence.
    assert(!locks && publishes>waits && seq==submitted && last_pinned==seq);
    waits++;done=seq;
}
static void gx2_replay_execute_batch_direct(const uint64_t *h,int n) {
    assert(!locks && n>0 && h[0]==expected_handle && last_pinned>=submitted);replays++;
}
'''
for name, marker in [('read_gfx_submit_config', 'static void read_gfx_submit_config('),
                     ('gx2_enqueue_batch', 'void gx2_enqueue_batch(')]:
    code += function(s[s.index(marker):], name) + '\n'
code += r'''
int main(void) {
    read_gfx_submit_config();assert(!s_gfx_submit_serial && opens==1);
    file_present=true;config_char='1';read_gfx_submit_config();assert(!s_gfx_submit_serial && opens==1);
    s_gfx_submit_config_read=false;read_gfx_submit_config();assert(s_gfx_submit_serial && opens==2);
    puts("PASS: submit diagnostic defaults off, reads SD once and enables only on1");
    uint64_t h[65];for(unsigned i=0;i<65;i++)h[i]=100+i;
    s_gfx_submit_serial=false;expected_handle=100;gx2_enqueue_batch(h,1);
    assert(publishes==1 && waits==0 && done==0 && !locks);
    puts("PASS: off mode preserves asynchronous producer behavior");
    s_gfx_submit_serial=true;expected_handle=100;gx2_enqueue_batch(h,65);
    assert(publishes==4 && waits==3 && done==submitted && pins==4 && pinned_count==66 && !locks);
    puts("PASS: each chunk pins and publishes before unlock, then waits its exact CPU batch");
    unsigned p=publishes,w=waits;is_owner=true;expected_handle=100;gx2_enqueue_batch(h,1);
    assert(replays==1 && publishes==p && waits==w && !locks);
    is_owner=false;g_gx2.initialized=false;gx2_enqueue_batch(h,1);
    assert(replays==2 && publishes==p && waits==w);
    puts("PASS: owner and pre-initialization paths replay directly without self-waiting");
    g_gx2.initialized=true;g_gx2.rpc_shutdown=true;gx2_enqueue_batch(h,1);
    assert(publishes==p && waits==w && !locks);
    gx2_enqueue_batch(NULL,1);gx2_enqueue_batch(h,0);
    assert(publishes==p && waits==w);
    puts("PASS: shutdown and empty submissions do not enter a wait");
    return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='acnh-serial-submit-') as tmp:
    c=Path(tmp)/'test.c';exe=Path(tmp)/'test';c.write_text(code)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(c),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
