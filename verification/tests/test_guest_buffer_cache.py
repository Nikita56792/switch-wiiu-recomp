#!/usr/bin/env python3
"""Production texture-hash and guest-flush regressions, with platform stubs."""
from pathlib import Path
import subprocess
import tempfile
from test_replay_buffer_cache import function

ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'runtime/nvn/gx2/gx2_textures.c').read_text()
code=r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#define GUEST_LO 0x10000000ull
#define GUEST_HI (GUEST_LO + sizeof guest)
#define GUEST_MAX_PAGES 32u
#define GUEST_PAGE_SHIFT 16u
#define GUEST_PAGE_SIZE (1u << GUEST_PAGE_SHIFT)
#define GUEST_SUBPAGE_SHIFT 12u
#define GUEST_SUBPAGE_SIZE (1u << GUEST_SUBPAGE_SHIFT)
#define GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER 1
#define GX2_INVALIDATE_MODE_UNIFORM_BLOCK 2
#define GX2_INVALIDATE_MODE_TEXTURE 4
#define GX2_INVALIDATE_MODE_CPU 8
#define GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER 9
typedef int GX2InvalidateMode;
static uint8_t guest[2*1024*1024];
static size_t g_guest_arena_size=sizeof guest;
static struct { uint64_t frame_count; bool initialized; } g_gx2={0,true};
static uint32_t s_page_dirty_gen[32];
static uint32_t g_gx2_noncoh_attr_clean_gen[32];
static uint32_t s_sub_flush_gen=1, s_sub_page_flushed_gen[32], g_guest_dirty_pages[1];
static uint16_t s_sub_page_flushed_mask[32][3];
static unsigned flushes, hashes;
static GX2InvalidateMode last_mode;
static uint32_t dirty_gen=1;
static bool coherent=false;
static void *g_ptr(uint64_t a) {return guest+(a-GUEST_LO);}
static const void *g_cptr(uint64_t a) {return g_ptr(a);}
static void GX2Invalidate(GX2InvalidateMode m,void *p,unsigned n) {last_mode=m;(void)p;(void)n;flushes++;}
static void DCFlushRange(void *p,unsigned n) {(void)p;(void)n;flushes++;}
static uint32_t gx2_guest_dirty_gen_at(uint64_t a,uint64_t n,bool *c) {(void)a;(void)n;*c=coherent;return dirty_gen;}
static void ppc_atomic_and_u32(uint32_t *p,uint32_t n) {*p&=n;}
typedef struct { unsigned bpb; } FormatInfo;
typedef struct { struct { const FormatInfo *fmt; } layout; unsigned format, packaged_layout, stride; uint64_t addr; } NvnTexture;
typedef struct { unsigned width,height; } Gx2TexBackend;
static FormatInfo fi={1};
static const FormatInfo *nvn_format_info(unsigned f) {(void)f;return &fi;}
'''
a=s.index('typedef struct NoncohFlushEntry'); b=s.index('static inline uint64_t noncoh_buf_content_hash',a)
code+=s[a:b]
for name in ['noncoh_buf_content_hash','guest_page_range','guest_page_submask_for_range','flush_mode_bit','gx2_flush_guest_buffer','hash_guest_linear_tex']:
    f=function(s[s.index('void gx2_flush_guest_buffer('):],name) if name=='gx2_flush_guest_buffer' else function(s,name)
    if name=='noncoh_buf_content_hash': f=f.replace('{','{ hashes++;',1)
    code+=f+'\n'
code+=r'''
int main(void) {
    for(unsigned i=0;i<sizeof guest;i++) guest[i]=(uint8_t)(i*37+i/31);
    for(unsigned i=0;i<32;i++) s_page_dirty_gen[i]=1;
    uint64_t ga=GUEST_LO+4096;
    gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==1 && hashes==1);
    for(unsigned i=0;i<12;i++) gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==1 && hashes==1);
    // Old128B fingerprint skips byte128. Next submit has the same frame number.
    guest[4096+128]^=1; s_sub_flush_gen++;
    gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==2 && hashes==2);
    s_sub_flush_gen++;
    gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==2 && hashes==3);
    guest[4096+129]^=1; dirty_gen++;
    gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==3 && hashes==4);
    puts("PASS: production noncoherent UBO flush catches interior writes across same-frame submits, hashes once per submit");
    unsigned h=hashes, fa=flushes;
    gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    assert(flushes==fa+1 && hashes==h && (last_mode & GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER));
    // Next submit with identical page dirty_gen: 0 hashes, 0 flushes (restored s_noncoh_attr_clean_gen fast path).
    s_sub_flush_gen++;
    gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    assert(hashes==h && flushes==fa+1);
    // Page dirty_gen++ invalidates clean_gen -> flushes full 64 KiB page once with 0 hashes!
    s_page_dirty_gen[0]++;
    dirty_gen++;
    gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    assert(hashes==h && flushes==fa+2 && (last_mode & GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER));
    // Subsequent submit with unchanged dirty_gen skips again with 0 hashes and 0 flushes.
    s_sub_flush_gen++;
    gx2_flush_guest_buffer(ga,1024,GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    assert(hashes==h && flushes==fa+2);
    // Multi-page dirty span coalesces into a single GX2Invalidate run with 0 hashes.
    uint64_t ga_mp=GUEST_LO+GUEST_PAGE_SIZE+4096;
    gx2_flush_guest_buffer(ga_mp,GUEST_PAGE_SIZE+4096,GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    assert(hashes==h && flushes==fa+3 && (last_mode & GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER));
    gx2_flush_guest_buffer(ga_mp,GUEST_PAGE_SIZE+4096,GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    assert(hashes==h && flushes==fa+3);
    s_page_dirty_gen[2]++;
    gx2_flush_guest_buffer(ga_mp,GUEST_PAGE_SIZE+4096,GX2_INVALIDATE_MODE_ATTRIBUTE_BUFFER);
    assert(hashes==h && flushes==fa+4);
    puts("PASS: non-coherent ATTRIBUTE_BUFFER uses zero-hash clean-gen fast path, flushes on dirty_gen++, and coalesces dirty pages");
    unsigned f=flushes; h=hashes;
    uint64_t ga2=GUEST_LO+8192;
    gx2_flush_guest_buffer(ga2,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==f+1 && hashes==h+1 && (last_mode & GX2_INVALIDATE_MODE_UNIFORM_BLOCK));
    gx2_flush_guest_buffer(ga2,1024,GX2_INVALIDATE_MODE_TEXTURE);
    assert(flushes==f+2 && hashes==h+1 && (last_mode & GX2_INVALIDATE_MODE_TEXTURE));
    gx2_flush_guest_buffer(ga2,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    gx2_flush_guest_buffer(ga2,1024,GX2_INVALIDATE_MODE_TEXTURE);
    gx2_flush_guest_buffer(ga2,1024,GX2_INVALIDATE_MODE_TEXTURE | GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==f+2 && hashes==h+1);
    s_sub_flush_gen++;
    gx2_flush_guest_buffer(ga2,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==f+2 && hashes==h+2);
    // A new content version needs both GPU domains invalidated again.
    guest[8192+128]^=1; dirty_gen++;
    gx2_flush_guest_buffer(ga2,1024,GX2_INVALIDATE_MODE_TEXTURE);
    gx2_flush_guest_buffer(ga2,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    assert(flushes==f+4 && hashes==h+3);
    puts("PASS: UBO then TEXTURE invalidates both domains; repeated UBO and combined modes skip; content changes reset all domains");
    coherent=true; f=flushes;
    uint64_t ga3=GUEST_LO+2*GUEST_PAGE_SIZE+4096;
    gx2_flush_guest_buffer(ga3,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    gx2_flush_guest_buffer(ga3,1024,GX2_INVALIDATE_MODE_TEXTURE);
    assert(flushes==f+2);
    gx2_flush_guest_buffer(ga3,1024,GX2_INVALIDATE_MODE_UNIFORM_BLOCK);
    gx2_flush_guest_buffer(ga3,1024,GX2_INVALIDATE_MODE_TEXTURE);
    assert(flushes==f+2);
    puts("PASS: coherent backend already tracks separate UBO/TEXTURE invalidation masks");
    NvnTexture t={.layout={&fi},.addr=GUEST_LO,.stride=1024};
    Gx2TexBackend b={1024,1024};
    uint64_t before=hash_guest_linear_tex(&t,&b);
    guest[1024]^=1; // row1 was entirely skipped
    assert(hash_guest_linear_tex(&t,&b)!=before); guest[1024]^=1;
    guest[4]^=1; // alternate words of row0 were skipped
    assert(hash_guest_linear_tex(&t,&b)!=before); guest[4]^=1;
    b.width=1023; t.stride=1027;
    before=hash_guest_linear_tex(&t,&b); guest[1027+1022]^=1;
    assert(hash_guest_linear_tex(&t,&b)!=before);
    puts("PASS: production linear-texture hash includes skipped glyph rows, alternate words, unaligned strides and partial words");
    return 0;
}
'''
with tempfile.TemporaryDirectory(prefix='acnh-guest-cache-') as tmp:
    c=Path(tmp)/'test.c';exe=Path(tmp)/'test';c.write_text(code)
    subprocess.run(['cc','-O2','-std=c11','-Wall','-Wextra','-Werror',str(c),'-o',str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
