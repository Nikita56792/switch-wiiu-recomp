#!/usr/bin/env python3
"""Regression for interior coherent-buffer writes missed by sampled cache hashes.

Compiles actual replay helpers. No GPU or game files are required.
"""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def function(source, name):
    pos = source.index(name + '(')
    start = source.rfind('\n', 0, pos) + 1
    brace = source.index('{', pos)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == '{') - (source[end] == '}')
        end += 1
    return source[start:end]


HARNESS = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
// HELPERS
static void swapped_copy(uint8_t *dst, const uint8_t *src, unsigned n) {
    unsigned i = 0;
    for (; i + 4 <= n; i += 4) {
        uint32_t v; memcpy(&v, src+i, 4); v = __builtin_bswap32(v); memcpy(dst+i, &v, 4);
    }
    memcpy(dst+i, src+i, n-i);
}
int main(void) {
    static uint8_t src[65536], snapshot[65536], swapped[65536];
    for (unsigned i=0;i<sizeof src;i++) src[i]=(uint8_t)(i*37u+i/31u);
    const unsigned sizes[] = {1, 3, 4, 63, 64, 65, 128, 512, 4096, 65536};
    for (unsigned k=0;k<sizeof sizes/sizeof sizes[0];k++) {
        unsigned n=sizes[k];
        swapped_copy(swapped,src,n);
        uint64_t h=ubo_quick_hash(src,n);
        assert(h==ubo_quick_hash_bswap32(swapped,n));
        assert(buf_eq_bswap32(src,swapped,n));
        // Every byte in small/medium blocks, scattered positions across the full 64 KiB block.
        for (unsigned i=0;i<n;i+=(n>4096?127:1)) {
            src[i]^=0x40;
            assert(ubo_quick_hash(src,n)!=h);
            assert(!buf_eq_bswap32(src,swapped,n));
            src[i]^=0x40;
        }
    }
    puts("PASS: complete payload, interior transforms and partial words affect cache validation");
    memcpy(snapshot,src,512);
    RingUboCacheEntry *e=&s_ring_ubo_cache[0];
    RingUboCacheCold  *c=&s_ring_ubo_cold[0];
    *e=(RingUboCacheEntry){
        .src=src,.dst=snapshot,.gen=1,.sub_gen=1,.src_size=512,
        .sz_blocks=RING_UBO_PACK_SZ(512,true),.mut_gen=1,
    };
    *c=(RingUboCacheCold){.p0=0xFFFFFFFFu,.dgen=0,.p1_delta=0,.flags=RING_UBO_COLD_COH,.miss_streak=0};
    int reuse=-1;
    assert(ring_ubo_cache_lookup(src,512,0,&reuse)==e);
    assert(ring_ubo_lru_victim(0)==1u); // way 0 became MRU -> way 1 is victim
    e->sub_gen=1;
    // Offset 128 lies outside all four old 16-byte samples for a 512-byte payload.
    src[128]^=1;
    assert(ring_ubo_cache_lookup(src,512,0,&reuse)==NULL);
    assert(e->gen==0 && reuse==0);
    // Verify 2-way 1-bit LRU toggle on way 1 hit without moving structs
    memcpy(snapshot,src,512);
    RingUboCacheEntry *e1=&s_ring_ubo_cache[1];
    RingUboCacheCold  *c1=&s_ring_ubo_cold[1];
    *e1=(RingUboCacheEntry){
        .src=src,.dst=snapshot,.gen=1,.sub_gen=2,.src_size=512,
        .sz_blocks=RING_UBO_PACK_SZ(512,true),.mut_gen=1,
    };
    *c1=(RingUboCacheCold){.p0=0xFFFFFFFFu,.dgen=0,.p1_delta=0,.flags=RING_UBO_COLD_COH,.miss_streak=0};
    assert(ring_ubo_cache_lookup(src,512,0,&reuse)==e1);
    assert(ring_ubo_lru_victim(0)==0u); // way 1 became MRU -> way 0 is victim
    assert(s_ring_ubo_cache[0].gen==0 && s_ring_ubo_cache[1].src==src); // ZERO struct move!
    puts("PASS: cross-submit interior write rejects stale UBO snapshot & 2-way 1-bit LRU avoids struct moves");
    return 0;
}
'''


def make_program(source):
    a = source.index('#define RING_UBO_SZ_MASK')
    b = source.index('} RingUboCacheCold;', a) + len('} RingUboCacheCold;')
    helpers = function(source, 'ubo_content_hash') + '\n' + function(source, 'ubo_quick_hash')
    helpers += '\n' + function(source, 'ubo_quick_hash_bswap32') + '\n' + function(source, 'buf_eq_bswap32') + '\n' + source[a:b]
    helpers += '''
#define RING_UBO_SETS 32u
#define RING_UBO_WAYS 2u
static RingUboCacheEntry s_ring_ubo_cache[RING_UBO_SETS * RING_UBO_WAYS];
static RingUboCacheCold  s_ring_ubo_cold[RING_UBO_SETS * RING_UBO_WAYS];
static uint32_t s_ring_ubo_lru[RING_UBO_SETS >> 5];
static uint32_t s_ring_cache_gen=1, s_coh_sub_gen=2;
static uint16_t s_cur_mut_gen=1;
static bool mut_gen_pages_clean(uint32_t a,uint32_t b,uint16_t g) {(void)a;(void)b;(void)g;return true;}
static uint64_t g_to_guest(const void *p) { return (uint64_t)(uintptr_t)p; }
static uint32_t gx2_guest_dirty_gen_at(uint64_t ga, uint64_t sz, bool *coh) { (void)ga; (void)sz; *coh = true; return 0u; }
'''
    helpers += function(source, 'ring_ubo_lru_mark_mru') + '\n'
    helpers += function(source, 'ring_ubo_lru_victim') + '\n'
    helpers += function(source, 'ring_ubo_cache_lookup')
    return HARNESS.replace('// HELPERS', helpers)


if __name__ == '__main__':
    source = (ROOT / 'runtime/nvn/gx2/gx2_replay.c').read_text()
    with tempfile.TemporaryDirectory(prefix='acnh-replay-cache-') as tmp:
        c = Path(tmp) / 'test.c'
        exe = Path(tmp) / 'test'
        c.write_text(make_program(source))
        subprocess.run(['cc', '-O2', '-std=c11', '-Wall', '-Wextra', '-Werror',
                        str(c), '-o', str(exe)], check=True)
        subprocess.run([str(exe)], check=True)
