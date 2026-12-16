// NVN bootstrap loader entry points and master HLE registration hub for acnh-wiiu.
#include <stdint.h>

#include "cpu.h"
#include "guest_mem.h"
#include "hle_registry.h"
#include "nvn.h"
#include "rt.h"

static uint64_t nvn_proc(const char *name) {
    if (!name || !*name) return 0;
    HostFn fn = nvn_lookup_proc(name);
    if (!fn) fn = hle_lookup_impl(name);
    if (!fn) {
        LOG("[nvn_boot] unresolved NVN proc '%s'\n", name);
        return 0;
    }
    return hle_register(name, fn);
}

static void hle_nvn_bootstrap_loader(Cpu *c) {
    const char *name = c->x[0] ? (const char *)g_cptr(c->x[0]) : NULL;
    c->x[0] = nvn_proc(name);
}

// void *nvnDeviceGetProcAddress(const NVNdevice *device, const char *name)
static void hle_nvn_device_get_proc_address(Cpu *c) {
    const char *name = c->x[1] ? (const char *)g_cptr(c->x[1]) : NULL;
    c->x[0] = nvn_proc(name);
}

void hle_nvn_boot_register(void) {
    nvn_register_all();
    hle_register("nvnBootstrapLoader",      hle_nvn_bootstrap_loader);
    hle_register("nvnDeviceGetProcAddress", hle_nvn_device_get_proc_address);
}

void hle_register_all(void) {
    hle_libc_register();
    hle_setjmp_register();
    hle_input_register();
    hle_vi_register();
    hle_movie_register();
    hle_swkbd_pl_ngc_register();
    hle_nvn_boot_register();
    LOG("[hle] all HLE subsystems registered\n");
}
