#!/usr/bin/env python3
"""Exercise the actual loader eviction utilities with hostile guest-call register clobbers.

The no-candidate case reproduces the morning-announcement/tent-exit loading failure: a mutex
address must never escape as the result of an unsuccessful ExpHeap allocation. No game dump,
Wii U hardware, or project build output is required.
"""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]

HARNESS = r'''
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "cpu.h"
#define GUEST_LO 0x1000ull
#define GUEST_HI 0x20000ull
#define LOG(...) ((void)0)
static uint8_t memory[0x20000];
uint8_t *g_guest_base = memory;
uint8_t *g_guest_arena = memory + GUEST_LO;
size_t g_guest_arena_size = GUEST_HI - GUEST_LO;
static unsigned locks, unlocks, evicts;
static char evicted[96];
static void guest_call(Cpu *c, uint64_t addr) {
    uint64_t arg0 = c->x[0];
    if (addr == 0x029a25a0ull) locks++;
    else if (addr == 0x029a25c0ull) unlocks++;
    else if (addr == 0x02c8b740ull) {
        assert(c->x[1] == 2 && c->x[3] == 0);
        strcpy(evicted, (const char *)g_cptr(g_ld64(c->x[2] + 8)));
        evicts++;
    } else assert(!"unexpected guest target");
    // Original guest calls can clobber caller-saved integer/vector registers and flags.
    for (unsigned i = 0; i < 19; i++) c->x[i] = 0xfeed0000u + i;
    c->x[0] = arg0 + 0x20; // actual sead::CriticalSection::unlock return register
    c->x[30] = 0xbadc0de;
    c->pc = addr;
    c->nzcv ^= 0xf0000000;
    c->fpcr ^= 0x400000;
    c->fpsr ^= 0x10;
    memset(c->v, 0xcc, sizeof c->v);
    c->sp -= 0x10;
}

// ACTUAL_HELPERS

static void init(Cpu *c) {
    memset(memory, 0, sizeof memory);
    memset(c, 0, sizeof *c);
    for (unsigned i = 0; i < 32; i++) c->x[i] = 0x12340000u + i;
    c->x[0] = 0; // failed allocation result before looking for a cache victim
    c->sp = 0x18000;
    c->pc = 0x2983e10;
    c->nzcv = 0x90000000;
    c->mem = memory;
    memset(c->v, 0x3c, sizeof c->v);
    locks = unlocks = evicts = 0;
    evicted[0] = 0;
    for (unsigned i = 0; i < 100; i++) {
        uint64_t b = 0x1000 + 0x1608 + i * 0x18;
        g_st64(b + 8, b);
    }
    g_st64(0x7000, 0x8000); // SafeString vtable for the eviction call
}
static void entry(unsigned bucket, uint64_t node, uint64_t rec, uint64_t str, const char *name) {
    uint64_t b = 0x1000 + 0x1608 + bucket * 0x18;
    g_st64(b + 8, node);
    g_st64(node + 8, b);
    g_st64(node + 16, rec);
    g_st64(rec + 0x68, str);
    strcpy((char *)g_ptr(str), name);
}
int main(void) {
    Cpu c, before;
    char name[96];
    init(&c); before = c;
    assert(!res_mgr_find_comp_weak_victim(&c, 0x1000, "Model/Player", "", name));
    assert(name[0] == 0 && c.x[0] == 0 && locks == 1 && unlocks == 1);
    assert(memcmp(&c, &before, sizeof c) == 0);
    puts("PASS: exhausted cache preserves NULL and complete guest context");

    entry(0, 0x5000, 0x6000, 0x9000, "Shader/Park_UBER_All.Nin_NX_NVN");
    assert(!res_mgr_find_comp_weak_victim(&c, 0x1000, "Model/Player", "", name));
    assert(c.x[0] == 0);
    res_mgr_evict_comp_weak_name(&c, 0x1000, 0x7000, "Shader/Park_UBER_All.Nin_NX_NVN");
    assert(evicts == 0 && memcmp(&c, &before, sizeof c) == 0);
    puts("PASS: unpacked live shader archive protected in both eviction paths");

    entry(1, 0x5100, 0x6200, 0x9200, "Shader/Park_UBER_All.Nin_NX_NVN.szs");
    assert(res_mgr_find_comp_weak_victim(&c, 0x1000, "Model/Player", "", name));
    assert(strcmp(name, "Shader/Park_UBER_All.Nin_NX_NVN.szs") == 0);
    assert(memcmp(&c, &before, sizeof c) == 0);
    res_mgr_evict_comp_weak_name(&c, 0x1000, 0x7000, name);
    assert(evicts == 1 && strcmp(evicted, name) == 0);
    assert(memcmp(&c, &before, sizeof c) == 0);
    c.x[0] = 0xa000; // only an actual allocator retry may publish a successful heap
    assert(c.x[0] != 0x1000 + 0x2400);
    puts("PASS: compressed-source eviction preserves arguments for allocator retry");

    c = before;
    assert(!res_mgr_find_comp_weak_victim(&c, 0x1000, name, "", name + 48));
    assert(c.x[0] == 0 && memcmp(&c, &before, sizeof c) == 0);
    puts("PASS: skipped candidate cannot fabricate a heap result");
    return 0;
}
'''


def main():
    loader = (ROOT / "runtime/core/loader.c").read_text()
    start = loader.index("static bool res_mgr_weak_name_evictable(")
    end = loader.index("// Always-on ExpHeap::tryCreate wrapper", start)
    helpers = loader[start:end]
    with tempfile.TemporaryDirectory(prefix="acnh-eviction-test-") as td:
        td = Path(td)
        src = td / "eviction.c"
        src.write_text(HARNESS.replace("// ACTUAL_HELPERS", helpers))
        binary = td / "eviction"
        subprocess.run(["clang", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror",
                        "-I", str(ROOT / "runtime/include"), str(src), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)
        # Mutation check: removing just the context restoration recreates the original failure.
        broken = td / "unpreserved.c"
        broken.write_text(HARNESS.replace("// ACTUAL_HELPERS", helpers.replace("*c = saved_cpu;", "(void)saved_cpu;")))
        broken_bin = td / "unpreserved"
        subprocess.run(["clang", "-std=c11", "-O1", "-I", str(ROOT / "runtime/include"),
                        str(broken), "-o", str(broken_bin)], check=True)
        result = subprocess.run([str(broken_bin)], capture_output=True)
        if result.returncode == 0:
            raise AssertionError("The no-candidate regression did not detect the original register leak")
        print("PASS: regression rejects the original unpreserved-register behavior")


if __name__ == "__main__":
    main()
