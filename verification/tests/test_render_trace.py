#!/usr/bin/env python3
"""Compile the production writer: framing, limits, timing, locking and opt-in."""
from pathlib import Path
import os
import subprocess
import tempfile
ROOT = Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='acnh-render-trace-') as td:
    d = Path(td)
    (d/'rt.h').write_text('#define LOG(...) ((void)0)\n')
    (d/'wiiu_platform.h').write_text('#include <stdint.h>\nuint64_t wiiu_time_ns(void);\nvoid wiiu_atomic_lock(uint32_t);\nvoid wiiu_atomic_unlock(uint32_t);\n')
    source = r'''
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t now = 1000000000ull;
static int locked;
static int inject_expiry;
static void expire_on_lock(void);
uint64_t wiiu_time_ns(void) { return now; }
void wiiu_atomic_lock(uint32_t b) { assert(b==61 && !locked); locked=1; if(inject_expiry) {inject_expiry=0; expire_on_lock();} }
void wiiu_atomic_unlock(uint32_t b) { assert(b==61 && locked); locked=0; }
#include "WRITER"
static void expire_on_lock(void) { close(s_trace_fd);s_trace_fd=-1;s_trace_enabled=false; }
static uint32_t be(const unsigned char *p) { return (uint32_t)p[0]<<24 | (uint32_t)p[1]<<16 | (uint32_t)p[2]<<8 | p[3]; }
int main(int argc,char **argv) {
 assert(argc==2);
 if (!strcmp(argv[1],"off")) {
   acnh_render_trace_init(); acnh_render_trace_frame(21); now+=6000000000ull;
   assert(!acnh_render_trace_active()); return 0;
 }
 FILE *f=fopen(ACNH_RENDER_TRACE_CONFIG,"wb"); assert(f); fputs("1 5 1500",f); fclose(f);
 acnh_render_trace_init(); assert(!acnh_render_trace_active());
 acnh_render_trace_frame(1); assert(!s_trace_begin);
 acnh_render_trace_frame(700); assert(!s_trace_begin);
 // Startup may take arbitrarily long: arm only on the first qualifying UI frame.
 now+=300000000000ull; acnh_render_trace_frame(21); uint64_t start=now+5000000000ull;
 assert(s_trace_begin==start); now=start-1; assert(!acnh_render_trace_active());
 now=start; assert(acnh_render_trace_active());
 unsigned char data[5000]; memset(data,0xa7,sizeof data);
 acnh_render_trace_emit(9,17,3,2,0x12345678,data,sizeof data); assert(!locked);
 f=fopen(ACNH_RENDER_TRACE_OUTPUT,"rb"); assert(f); unsigned char b[5000];
 size_t n=fread(b,1,sizeof b,f); fclose(f); assert(n==48+4096);
 assert(be(b)==0x41545231 && be(b+4)==9 && be(b+20)==17 && be(b+24)==3);
 assert(be(b+28)==2 && be(b+32)==0x12345678 && be(b+36)==4096);
 assert(!memcmp(b+48,data,4096));
 // Simulate another producer sealing the writer between active() and lock.
 inject_expiry=1; acnh_render_trace_emit(10,0,0,0,0,data,16);
 assert(s_trace_seq==1 && s_trace_fd<0 && !s_trace_enabled);
 f=fopen(ACNH_RENDER_TRACE_OUTPUT,"rb");assert(f);fseek(f,0,SEEK_END);assert(ftell(f)==48+4096);fclose(f);
 s_trace_enabled=true;
 now=start+1500000000ull; assert(!acnh_render_trace_active());
 acnh_render_trace_emit(1,0,0,0,0,data,16); assert(s_trace_seq==1);
 acnh_render_trace_frame(21); assert(s_trace_begin==start); // Never re-arm expired capture.
 acnh_render_trace_init(); assert(s_trace_begin==start); // Read once.
 puts("PASS: opt-in writer preserves source bytes, bounds payload, frames BE metadata, arms after UI and expires");
}
'''.replace('WRITER',str(ROOT/'runtime/core/acnh_render_trace.c'))
    c=d/'test.c';c.write_text(source)
    # Test both host env-var config path (!__WIIU__) and Wii U SD-card file path (__WIIU__).
    base_env = {k: v for k, v in os.environ.items() if k not in ('ACNH_RENDER_TRACE', 'ACNH_RENDER_TRACE_OUT')}
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',f'-I{d}',f'-I{ROOT}/runtime/include',f'-DACNH_RENDER_TRACE_CONFIG="{d}/config"',f'-DACNH_RENDER_TRACE_OUTPUT="{d}/trace"',str(c),'-o',str(d/'test_host')],check=True)
    subprocess.run([str(d/'test_host'),'off'],env=base_env,check=True)
    subprocess.run([str(d/'test_host'),'on'],env={**base_env,'ACNH_RENDER_TRACE':'1 5 1500','ACNH_RENDER_TRACE_OUT':str(d/'trace')},check=True)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror','-D__WIIU__',f'-I{d}',f'-I{ROOT}/runtime/include',f'-DACNH_RENDER_TRACE_CONFIG="{d}/config_wiiu"',f'-DACNH_RENDER_TRACE_OUTPUT="{d}/trace_wiiu"',str(c),'-o',str(d/'test_wiiu')],check=True)
    subprocess.run([str(d/'test_wiiu'),'off'],env=base_env,check=True)
    subprocess.run([str(d/'test_wiiu'),'on'],env=base_env,check=True)
