#!/usr/bin/env python3
"""Exercise production opt-in draw retirement without compiling the replay engine."""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function
ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'runtime/nvn/gx2/gx2_replay.c').read_text()
assert 'diag_wait_after_draw();' in function(s,'execute_draw')
code=r'''
#include <stdbool.h>
#include <stdint.h>
#include <assert.h>
#include <stdio.h>
typedef uint64_t OSTime;
static bool s_force_draw_serial;
static unsigned seq, flush_order, drain_order, wait_order;
static OSTime submitted=27,retired;
static void gx2_replay_flush_staged_cpu_to_gpu(void) {}
static void GX2Flush(void) { flush_order=++seq; }
static bool gx2_drain_completed(void) { drain_order=++seq; return false; }
static OSTime GX2GetLastSubmittedTimeStamp(void) { return submitted; }
static OSTime GX2GetRetiredTimeStamp(void) { return retired; }
static void GX2WaitTimeStamp(OSTime ts) { assert(ts==submitted);wait_order=++seq;retired=ts; }
'''+function(s,'diag_wait_after_draw_slow')+'\n'+function(s,'diag_wait_after_draw')+r'''
int main(void) {
 diag_wait_after_draw(); assert(!seq);
 s_force_draw_serial=true;diag_wait_after_draw();
 assert(flush_order==1 && drain_order==2 && wait_order==3 && retired==27);
 seq=flush_order=drain_order=wait_order=0;
 diag_wait_after_draw(); assert(flush_order==1 && drain_order==2 && !wait_order);
 s_force_draw_serial=false;seq=0;diag_wait_after_draw();assert(!seq);
 puts("PASS: default asynchronous path untouched; diagnostic flush/drain verifies real retirement and waits only when needed");
}
'''
with tempfile.TemporaryDirectory(prefix='acnh-serial-draw-') as td:
 p=Path(td);(p/'test.c').write_text(code)
 subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(p/'test.c'),'-o',str(p/'test')],check=True)
 subprocess.run([str(p/'test')],check=True)
