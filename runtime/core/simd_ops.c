// Out-of-line portable C implementation of AArch64 FP / AdvSIMD / Crypto / CRC32.
// Targets PPC32 Big-Endian (Wii U Espresso, GCC 15.2) and 64-bit Little-Endian hosts (macOS/Linux).
// Zero __uint128_t, zero Clang-only builtins, 100% canonical-LE V128 representation.
#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "guest_mem.h"
#include "kernel.h"
#include "simd.h"

// ============================================================================
// Portable 128-bit integer helpers (replaces __int128 / unsigned __int128)
// ============================================================================

typedef struct {
    uint64_t lo;
    uint64_t hi;
} U128;

static inline U128 u128_u64(uint64_t v) { U128 r = {v, 0ull}; return r; }
static inline U128 u128_s64(int64_t v)  { U128 r = {(uint64_t)v, v < 0 ? ~0ull : 0ull}; return r; }

static inline U128 u128_add(U128 a, U128 b) {
    uint64_t lo = a.lo + b.lo;
    U128 r = {lo, a.hi + b.hi + (lo < a.lo ? 1ull : 0ull)};
    return r;
}

static inline U128 u128_sub(U128 a, U128 b) {
    uint64_t lo = a.lo - b.lo;
    U128 r = {lo, a.hi - b.hi - (a.lo < b.lo ? 1ull : 0ull)};
    return r;
}

static inline U128 u128_neg(U128 a) {
    U128 z = {0ull, 0ull};
    return u128_sub(z, a);
}

static inline U128 u128_shl(U128 a, int s) {
    if (s <= 0) return a;
    if (s >= 128) { U128 z = {0ull, 0ull}; return z; }
    if (s >= 64) { U128 r = {0ull, a.lo << (s - 64)}; return r; }
    U128 r = {a.lo << s, (a.hi << s) | (a.lo >> (64 - s))};
    return r;
}

static inline U128 u128_lshr(U128 a, int s) {
    if (s <= 0) return a;
    if (s >= 128) { U128 z = {0ull, 0ull}; return z; }
    if (s >= 64) { U128 r = {a.hi >> (s - 64), 0ull}; return r; }
    U128 r = {(a.lo >> s) | (a.hi << (64 - s)), a.hi >> s};
    return r;
}

static inline U128 u128_ashr(U128 a, int s) {
    if (s <= 0) return a;
    uint64_t fill = ((int64_t)a.hi < 0) ? ~0ull : 0ull;
    if (s >= 128) { U128 r = {fill, fill}; return r; }
    if (s >= 64) { U128 r = {(uint64_t)((int64_t)a.hi >> (s - 64)), fill}; return r; }
    U128 r = {(a.lo >> s) | (a.hi << (64 - s)), (uint64_t)((int64_t)a.hi >> s)};
    return r;
}

static inline int u128_cmp_s(U128 a, U128 b) {
    if ((int64_t)a.hi != (int64_t)b.hi) return (int64_t)a.hi < (int64_t)b.hi ? -1 : 1;
    if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
    return 0;
}

static inline U128 u128_mul_s64(int64_t a, int64_t b) {
    U128 r = {(uint64_t)a * (uint64_t)b, smulh64((uint64_t)a, (uint64_t)b)};
    return r;
}

static inline U128 u128_mul_u64(uint64_t a, uint64_t b) {
    U128 r = {a * b, umulh64(a, b)};
    return r;
}

// ============================================================================
// Lookup tables (ARM reciprocal estimates, CRC32/CRC32C, AES S-box/inv-S-box)
// ============================================================================

static const uint8_t simd_recip_tab[256] = {
    255, 253, 251, 249, 247, 245, 243, 241, 240, 238, 236, 234, 232, 230, 229, 227,
    225, 223, 221, 220, 218, 216, 215, 213, 211, 210, 208, 206, 205, 203, 201, 200,
    198, 197, 195, 194, 192, 191, 189, 188, 186, 185, 183, 182, 180, 179, 177, 176,
    174, 173, 172, 170, 169, 167, 166, 165, 163, 162, 161, 159, 158, 157, 156, 154,
    153, 152, 150, 149, 148, 147, 145, 144, 143, 142, 141, 139, 138, 137, 136, 135,
    134, 132, 131, 130, 129, 128, 127, 126, 124, 123, 122, 121, 120, 119, 118, 117,
    116, 115, 114, 113, 112, 111, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101,
    100, 99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88, 88, 87, 86,
    85, 84, 83, 82, 81, 81, 80, 79, 78, 77, 76, 75, 75, 74, 73, 72,
    71, 70, 70, 69, 68, 67, 66, 66, 65, 64, 63, 63, 62, 61, 60, 59,
    59, 58, 57, 56, 56, 55, 54, 53, 53, 52, 51, 51, 50, 49, 48, 48,
    47, 46, 46, 45, 44, 44, 43, 42, 42, 41, 40, 40, 39, 38, 38, 37,
    36, 36, 35, 34, 34, 33, 32, 32, 31, 30, 30, 29, 29, 28, 27, 27,
    26, 26, 25, 24, 24, 23, 23, 22, 21, 21, 20, 20, 19, 18, 18, 17,
    17, 16, 16, 15, 15, 14, 13, 13, 12, 12, 11, 11, 10, 10, 9, 9,
    8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 0,
};

static const uint8_t simd_rsqrt_tab[384] = {
    255, 253, 251, 249, 247, 245, 243, 242, 240, 238, 236, 234, 233, 231, 229, 228,
    226, 224, 223, 221, 219, 218, 216, 215, 213, 212, 210, 209, 207, 206, 204, 203,
    201, 200, 198, 197, 196, 194, 193, 192, 190, 189, 188, 186, 185, 184, 183, 181,
    180, 179, 178, 176, 175, 174, 173, 172, 170, 169, 168, 167, 166, 165, 164, 163,
    162, 160, 159, 158, 157, 156, 155, 154, 153, 152, 151, 150, 149, 148, 147, 146,
    145, 144, 143, 142, 141, 140, 140, 139, 138, 137, 136, 135, 134, 133, 132, 131,
    131, 130, 129, 128, 127, 126, 126, 125, 124, 123, 122, 121, 121, 120, 119, 118,
    118, 117, 116, 115, 114, 114, 113, 112, 111, 111, 110, 109, 109, 108, 107, 106,
    105, 105, 104, 104, 103, 103, 101, 101, 100, 100, 99, 99, 97, 97, 96, 96,
    95, 95, 93, 93, 92, 92, 91, 91, 90, 90, 88, 88, 87, 87, 86, 86,
    85, 85, 84, 84, 82, 82, 81, 81, 80, 80, 79, 79, 78, 78, 77, 77,
    76, 76, 75, 75, 74, 74, 72, 72, 71, 71, 70, 70, 69, 69, 68, 68,
    67, 67, 66, 66, 65, 65, 64, 64, 63, 63, 62, 62, 61, 61, 60, 60,
    60, 60, 59, 59, 58, 58, 57, 57, 56, 56, 55, 55, 54, 54, 53, 53,
    52, 52, 51, 51, 51, 51, 50, 50, 49, 49, 48, 48, 47, 47, 46, 46,
    46, 46, 45, 45, 44, 44, 43, 43, 42, 42, 42, 42, 41, 41, 40, 40,
    39, 39, 38, 38, 38, 38, 37, 37, 36, 36, 35, 35, 35, 35, 34, 34,
    33, 33, 33, 33, 32, 32, 31, 31, 30, 30, 30, 30, 29, 29, 28, 28,
    28, 28, 27, 27, 26, 26, 26, 26, 25, 25, 24, 24, 24, 24, 23, 23,
    22, 22, 22, 22, 21, 21, 20, 20, 20, 20, 19, 19, 19, 19, 18, 18,
    17, 17, 17, 17, 16, 16, 16, 16, 15, 15, 14, 14, 14, 14, 13, 13,
    13, 13, 12, 12, 11, 11, 11, 11, 10, 10, 10, 10, 9, 9, 9, 9,
    8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4,
    4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0,
};

static const uint32_t simd_crc32_tab[256] = {
    0x00000000, 0x77073096, 0xee0e612c, 0x990951ba, 0x076dc419, 0x706af48f, 0xe963a535, 0x9e6495a3,
    0x0edb8832, 0x79dcb8a4, 0xe0d5e91e, 0x97d2d988, 0x09b64c2b, 0x7eb17cbd, 0xe7b82d07, 0x90bf1d91,
    0x1db71064, 0x6ab020f2, 0xf3b97148, 0x84be41de, 0x1adad47d, 0x6ddde4eb, 0xf4d4b551, 0x83d385c7,
    0x136c9856, 0x646ba8c0, 0xfd62f97a, 0x8a65c9ec, 0x14015c4f, 0x63066cd9, 0xfa0f3d63, 0x8d080df5,
    0x3b6e20c8, 0x4c69105e, 0xd56041e4, 0xa2677172, 0x3c03e4d1, 0x4b04d447, 0xd20d85fd, 0xa50ab56b,
    0x35b5a8fa, 0x42b2986c, 0xdbbbc9d6, 0xacbcf940, 0x32d86ce3, 0x45df5c75, 0xdcd60dcf, 0xabd13d59,
    0x26d930ac, 0x51de003a, 0xc8d75180, 0xbfd06116, 0x21b4f4b5, 0x56b3c423, 0xcfba9599, 0xb8bda50f,
    0x2802b89e, 0x5f058808, 0xc60cd9b2, 0xb10be924, 0x2f6f7c87, 0x58684c11, 0xc1611dab, 0xb6662d3d,
    0x76dc4190, 0x01db7106, 0x98d220bc, 0xefd5102a, 0x71b18589, 0x06b6b51f, 0x9fbfe4a5, 0xe8b8d433,
    0x7807c9a2, 0x0f00f934, 0x9609a88e, 0xe10e9818, 0x7f6a0dbb, 0x086d3d2d, 0x91646c97, 0xe6635c01,
    0x6b6b51f4, 0x1c6c6162, 0x856530d8, 0xf262004e, 0x6c0695ed, 0x1b01a57b, 0x8208f4c1, 0xf50fc457,
    0x65b0d9c6, 0x12b7e950, 0x8bbeb8ea, 0xfcb9887c, 0x62dd1ddf, 0x15da2d49, 0x8cd37cf3, 0xfbd44c65,
    0x4db26158, 0x3ab551ce, 0xa3bc0074, 0xd4bb30e2, 0x4adfa541, 0x3dd895d7, 0xa4d1c46d, 0xd3d6f4fb,
    0x4369e96a, 0x346ed9fc, 0xad678846, 0xda60b8d0, 0x44042d73, 0x33031de5, 0xaa0a4c5f, 0xdd0d7cc9,
    0x5005713c, 0x270241aa, 0xbe0b1010, 0xc90c2086, 0x5768b525, 0x206f85b3, 0xb966d409, 0xce61e49f,
    0x5edef90e, 0x29d9c998, 0xb0d09822, 0xc7d7a8b4, 0x59b33d17, 0x2eb40d81, 0xb7bd5c3b, 0xc0ba6cad,
    0xedb88320, 0x9abfb3b6, 0x03b6e20c, 0x74b1d29a, 0xead54739, 0x9dd277af, 0x04db2615, 0x73dc1683,
    0xe3630b12, 0x94643b84, 0x0d6d6a3e, 0x7a6a5aa8, 0xe40ecf0b, 0x9309ff9d, 0x0a00ae27, 0x7d079eb1,
    0xf00f9344, 0x8708a3d2, 0x1e01f268, 0x6906c2fe, 0xf762575d, 0x806567cb, 0x196c3671, 0x6e6b06e7,
    0xfed41b76, 0x89d32be0, 0x10da7a5a, 0x67dd4acc, 0xf9b9df6f, 0x8ebeeff9, 0x17b7be43, 0x60b08ed5,
    0xd6d6a3e8, 0xa1d1937e, 0x38d8c2c4, 0x4fdff252, 0xd1bb67f1, 0xa6bc5767, 0x3fb506dd, 0x48b2364b,
    0xd80d2bda, 0xaf0a1b4c, 0x36034af6, 0x41047a60, 0xdf60efc3, 0xa867df55, 0x316e8eef, 0x4669be79,
    0xcb61b38c, 0xbc66831a, 0x256fd2a0, 0x5268e236, 0xcc0c7795, 0xbb0b4703, 0x220216b9, 0x5505262f,
    0xc5ba3bbe, 0xb2bd0b28, 0x2bb45a92, 0x5cb36a04, 0xc2d7ffa7, 0xb5d0cf31, 0x2cd99e8b, 0x5bdeae1d,
    0x9b64c2b0, 0xec63f226, 0x756aa39c, 0x026d930a, 0x9c0906a9, 0xeb0e363f, 0x72076785, 0x05005713,
    0x95bf4a82, 0xe2b87a14, 0x7bb12bae, 0x0cb61b38, 0x92d28e9b, 0xe5d5be0d, 0x7cdcefb7, 0x0bdbdf21,
    0x86d3d2d4, 0xf1d4e242, 0x68ddb3f8, 0x1fda836e, 0x81be16cd, 0xf6b9265b, 0x6fb077e1, 0x18b74777,
    0x88085ae6, 0xff0f6a70, 0x66063bca, 0x11010b5c, 0x8f659eff, 0xf862ae69, 0x616bffd3, 0x166ccf45,
    0xa00ae278, 0xd70dd2ee, 0x4e048354, 0x3903b3c2, 0xa7672661, 0xd06016f7, 0x4969474d, 0x3e6e77db,
    0xaed16a4a, 0xd9d65adc, 0x40df0b66, 0x37d83bf0, 0xa9bcae53, 0xdebb9ec5, 0x47b2cf7f, 0x30b5ffe9,
    0xbdbdf21c, 0xcabac28a, 0x53b39330, 0x24b4a3a6, 0xbad03605, 0xcdd70693, 0x54de5729, 0x23d967bf,
    0xb3667a2e, 0xc4614ab8, 0x5d681b02, 0x2a6f2b94, 0xb40bbe37, 0xc30c8ea1, 0x5a05df1b, 0x2d02ef8d,
};

static const uint32_t simd_crc32c_tab[256] = {
    0x00000000, 0xf26b8303, 0xe13b70f7, 0x1350f3f4, 0xc79a971f, 0x35f1141c, 0x26a1e7e8, 0xd4ca64eb,
    0x8ad958cf, 0x78b2dbcc, 0x6be22838, 0x9989ab3b, 0x4d43cfd0, 0xbf284cd3, 0xac78bf27, 0x5e133c24,
    0x105ec76f, 0xe235446c, 0xf165b798, 0x030e349b, 0xd7c45070, 0x25afd373, 0x36ff2087, 0xc494a384,
    0x9a879fa0, 0x68ec1ca3, 0x7bbcef57, 0x89d76c54, 0x5d1d08bf, 0xaf768bbc, 0xbc267848, 0x4e4dfb4b,
    0x20bd8ede, 0xd2d60ddd, 0xc186fe29, 0x33ed7d2a, 0xe72719c1, 0x154c9ac2, 0x061c6936, 0xf477ea35,
    0xaa64d611, 0x580f5512, 0x4b5fa6e6, 0xb93425e5, 0x6dfe410e, 0x9f95c20d, 0x8cc531f9, 0x7eaeb2fa,
    0x30e349b1, 0xc288cab2, 0xd1d83946, 0x23b3ba45, 0xf779deae, 0x05125dad, 0x1642ae59, 0xe4292d5a,
    0xba3a117e, 0x4851927d, 0x5b016189, 0xa96ae28a, 0x7da08661, 0x8fcb0562, 0x9c9bf696, 0x6ef07595,
    0x417b1dbc, 0xb3109ebf, 0xa0406d4b, 0x522bee48, 0x86e18aa3, 0x748a09a0, 0x67dafa54, 0x95b17957,
    0xcba24573, 0x39c9c670, 0x2a993584, 0xd8f2b687, 0x0c38d26c, 0xfe53516f, 0xed03a29b, 0x1f682198,
    0x5125dad3, 0xa34e59d0, 0xb01eaa24, 0x42752927, 0x96bf4dcc, 0x64d4cecf, 0x77843d3b, 0x85efbe38,
    0xdbfc821c, 0x2997011f, 0x3ac7f2eb, 0xc8ac71e8, 0x1c661503, 0xee0d9600, 0xfd5d65f4, 0x0f36e6f7,
    0x61c69362, 0x93ad1061, 0x80fde395, 0x72966096, 0xa65c047d, 0x5437877e, 0x4767748a, 0xb50cf789,
    0xeb1fcbad, 0x197448ae, 0x0a24bb5a, 0xf84f3859, 0x2c855cb2, 0xdeeedfb1, 0xcdbe2c45, 0x3fd5af46,
    0x7198540d, 0x83f3d70e, 0x90a324fa, 0x62c8a7f9, 0xb602c312, 0x44694011, 0x5739b3e5, 0xa55230e6,
    0xfb410cc2, 0x092a8fc1, 0x1a7a7c35, 0xe811ff36, 0x3cdb9bdd, 0xceb018de, 0xdde0eb2a, 0x2f8b6829,
    0x82f63b78, 0x709db87b, 0x63cd4b8f, 0x91a6c88c, 0x456cac67, 0xb7072f64, 0xa457dc90, 0x563c5f93,
    0x082f63b7, 0xfa44e0b4, 0xe9141340, 0x1b7f9043, 0xcfb5f4a8, 0x3dde77ab, 0x2e8e845f, 0xdce5075c,
    0x92a8fc17, 0x60c37f14, 0x73938ce0, 0x81f80fe3, 0x55326b08, 0xa759e80b, 0xb4091bff, 0x466298fc,
    0x1871a4d8, 0xea1a27db, 0xf94ad42f, 0x0b21572c, 0xdfeb33c7, 0x2d80b0c4, 0x3ed04330, 0xccbbc033,
    0xa24bb5a6, 0x502036a5, 0x4370c551, 0xb11b4652, 0x65d122b9, 0x97baa1ba, 0x84ea524e, 0x7681d14d,
    0x2892ed69, 0xdaf96e6a, 0xc9a99d9e, 0x3bc21e9d, 0xef087a76, 0x1d63f975, 0x0e330a81, 0xfc588982,
    0xb21572c9, 0x407ef1ca, 0x532e023e, 0xa145813d, 0x758fe5d6, 0x87e466d5, 0x94b49521, 0x66df1622,
    0x38cc2a06, 0xcaa7a905, 0xd9f75af1, 0x2b9cd9f2, 0xff56bd19, 0x0d3d3e1a, 0x1e6dcdee, 0xec064eed,
    0xc38d26c4, 0x31e6a5c7, 0x22b65633, 0xd0ddd530, 0x0417b1db, 0xf67c32d8, 0xe52cc12c, 0x1747422f,
    0x49547e0b, 0xbb3ffd08, 0xa86f0efc, 0x5a048dff, 0x8ecee914, 0x7ca56a17, 0x6ff599e3, 0x9d9e1ae0,
    0xd3d3e1ab, 0x21b862a8, 0x32e8915c, 0xc083125f, 0x144976b4, 0xe622f5b7, 0xf5720643, 0x07198540,
    0x590ab964, 0xab613a67, 0xb831c993, 0x4a5a4a90, 0x9e902e7b, 0x6cfbad78, 0x7fab5e8c, 0x8dc0dd8f,
    0xe330a81a, 0x115b2b19, 0x020bd8ed, 0xf0605bee, 0x24aa3f05, 0xd6c1bc06, 0xc5914ff2, 0x37faccf1,
    0x69e9f0d5, 0x9b8273d6, 0x88d28022, 0x7ab90321, 0xae7367ca, 0x5c18e4c9, 0x4f48173d, 0xbd23943e,
    0xf36e6f75, 0x0105ec76, 0x12551f82, 0xe03e9c81, 0x34f4f86a, 0xc69f7b69, 0xd5cf889d, 0x27a40b9e,
    0x79b737ba, 0x8bdcb4b9, 0x988c474d, 0x6ae7c44e, 0xbe2da0a5, 0x4c4623a6, 0x5f16d052, 0xad7d5351,
};

static const uint8_t simd_aes_sbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
};

static const uint8_t simd_aes_isbox[256] = {
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
};

static inline int simd_fe_mode(uint64_t fpcr) {
    static const int m[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    return m[(fpcr >> 22) & 3];
}

// ============================================================================
// Portable IEEE FP core for single (s / float) and double (d / double)
// ============================================================================

#define DEFINE_FP_CORE(F, T, U, NB, EB, MB, FABS_FN, SQRT_FN, FMA_FN, RINT_FN, CEIL_FN, FLOOR_FN, TRUNC_FN, ROUND_FN) \
static inline U fb_##F(T x) { U u; memcpy(&u, &x, sizeof u); return u; }                                               \
static inline T fv_##F(U u) { T x; memcpy(&x, &u, sizeof x); return x; }                                               \
static inline int isnan_##F(U u)  { return (u & ~((U)1 << (NB - 1))) > ((((U)1 << EB) - 1) << MB); }                   \
static inline int issnan_##F(U u) { return isnan_##F(u) && !(u & ((U)1 << (MB - 1))); }                                \
static inline int isqnan_##F(U u) { return isnan_##F(u) &&  (u & ((U)1 << (MB - 1))); }                                \
static inline int isinf_##F(U u)  { return (u & ~((U)1 << (NB - 1))) == ((((U)1 << EB) - 1) << MB); }                  \
static inline int iszero_##F(U u) { return !(u & ~((U)1 << (NB - 1))); }                                               \
static inline int isden_##F(U u)  { return !(u & ((((U)1 << EB) - 1) << MB)) && (u & ~((U)1 << (NB - 1))); }           \
static inline T flush_##F(T x)    { U u = fb_##F(x); return isden_##F(u) ? fv_##F(u & ((U)1 << (NB - 1))) : x; }       \
static inline T fz_##F(Cpu *c, T x) { return (c->fpcr & FPCR_FZ) ? flush_##F(x) : x; }                                 \
static inline T neg_##F(T x)      { return fv_##F(fb_##F(x) ^ ((U)1 << (NB - 1))); }                                   \
                                                                                                                       \
static T nan1_##F(Cpu *c, T a) {                                                                                       \
    const U QB = (U)1 << (MB - 1), DNAN = ((((U)1 << EB) - 1) << MB) | QB;                                             \
    U x = fb_##F(a);                                                                                                   \
    if (!(c->fpcr & FPCR_DN) && isnan_##F(x)) return fv_##F(x | QB);                                                   \
    return fv_##F(DNAN);                                                                                               \
}                                                                                                                      \
static T nan2_##F(Cpu *c, T a, T b) {                                                                                  \
    const U QB = (U)1 << (MB - 1), DNAN = ((((U)1 << EB) - 1) << MB) | QB;                                             \
    U x = fb_##F(a), y = fb_##F(b);                                                                                    \
    if (!(c->fpcr & FPCR_DN)) {                                                                                        \
        if (issnan_##F(x)) return fv_##F(x | QB);                                                                      \
        if (issnan_##F(y)) return fv_##F(y | QB);                                                                      \
        if (isnan_##F(x)) return a;                                                                                    \
        if (isnan_##F(y)) return b;                                                                                    \
    }                                                                                                                  \
    return fv_##F(DNAN);                                                                                               \
}                                                                                                                      \
static T nan3_##F(Cpu *c, T a, T b, T d) {                                                                             \
    const U QB = (U)1 << (MB - 1), DNAN = ((((U)1 << EB) - 1) << MB) | QB;                                             \
    U x = fb_##F(a), y = fb_##F(b), z = fb_##F(d);                                                                     \
    if (!(c->fpcr & FPCR_DN)) {                                                                                        \
        if (issnan_##F(x)) return fv_##F(x | QB);                                                                      \
        if (issnan_##F(y)) return fv_##F(y | QB);                                                                      \
        if (issnan_##F(z)) return fv_##F(z | QB);                                                                      \
        if (isnan_##F(x)) return a;                                                                                    \
        if (isnan_##F(y)) return b;                                                                                    \
        if (isnan_##F(z)) return d;                                                                                    \
    }                                                                                                                  \
    return fv_##F(DNAN);                                                                                               \
}                                                                                                                      \
static T rsqrts_calc_##F(T a, T b) {                                                                                   \
    const U MINN = (U)1 << MB;                                                                                         \
    if (FABS_FN(a) >= fv_##F(2 * MINN)) return FMA_FN(a * (T)0.5, b, (T)1.5);                                          \
    if (FABS_FN(b) >= fv_##F(2 * MINN)) return FMA_FN(a, b * (T)0.5, (T)1.5);                                          \
    return FMA_FN(a, b, (T)3.0) * (T)0.5;                                                                              \
}                                                                                                                      \
static T fcalc_##F(int op, T a, T b, T d) {                                                                            \
    switch (op) {                                                                                                      \
    case FOP_ADD:    return a + b;                                                                                     \
    case FOP_SUB:    return a - b;                                                                                     \
    case FOP_MUL:                                                                                                      \
    case FOP_MULX:   return a * b;                                                                                     \
    case FOP_NMUL:   return -(a * b);                                                                                  \
    case FOP_DIV:    return a / b;                                                                                     \
    case FOP_ABD:    return FABS_FN(a - b);                                                                            \
    case FOP_SQRT:   return SQRT_FN(a);                                                                                \
    case FOP_MADD:   return FMA_FN(b, d, a);                                                                           \
    case FOP_RECPS:  return FMA_FN(a, b, (T)2.0);                                                                      \
    case FOP_RSQRTS: return FMA_FN(a, b, (T)3.0) * (T)0.5;                                                             \
    default:         return a;                                                                                         \
    }                                                                                                                  \
}                                                                                                                      \
static inline int fbad_##F(int op, T r) {                                                                              \
    if (op == FOP_RSQRTS) return (r != r) || (FABS_FN(r) == (T)INFINITY);                                              \
    return r != r;                                                                                                     \
}                                                                                                                      \
static T fix_##F(Cpu *c, int op, T a, T b, T d) {                                                                      \
    const U SGN = (U)1 << (NB - 1), QB = (U)1 << (MB - 1), DNAN = ((((U)1 << EB) - 1) << MB) | QB;                     \
    U x = fb_##F(a), y = fb_##F(b), z = fb_##F(d);                                                                     \
    int nan = isnan_##F(x) || isnan_##F(y);                                                                            \
    switch (op) {                                                                                                      \
    case FOP_SQRT: return nan1_##F(c, a);                                                                              \
    case FOP_MADD:                                                                                                     \
        if (isnan_##F(x) || isnan_##F(y) || isnan_##F(z)) {                                                            \
            if (isqnan_##F(x) && ((isinf_##F(y) && iszero_##F(z)) || (iszero_##F(y) && isinf_##F(z))))                 \
                return fv_##F(DNAN);                                                                                   \
            return nan3_##F(c, a, b, d);                                                                               \
        }                                                                                                              \
        return fv_##F(DNAN);                                                                                           \
    case FOP_MULX:                                                                                                     \
        if (!nan) return fv_##F(((x ^ y) & SGN) | fb_##F((T)2.0));                                                     \
        break;                                                                                                         \
    case FOP_RECPS:                                                                                                    \
        if (!nan) return (T)2.0;                                                                                       \
        break;                                                                                                         \
    case FOP_RSQRTS:                                                                                                   \
        if (!nan) {                                                                                                    \
            if ((isinf_##F(x) && iszero_##F(y)) || (iszero_##F(x) && isinf_##F(y))) return (T)1.5;                     \
            return rsqrts_calc_##F(a, b);                                                                              \
        }                                                                                                              \
        break;                                                                                                         \
    case FOP_NMUL: return neg_##F(nan2_##F(c, a, b));                                                                  \
    case FOP_ABD:  return fv_##F(fb_##F(nan2_##F(c, a, b)) & ~SGN);                                                    \
    default: break;                                                                                                    \
    }                                                                                                                  \
    return nan2_##F(c, a, b);                                                                                          \
}                                                                                                                      \
static T minmax_##F(Cpu *c, int op, T a, T b) {                                                                        \
    U x = fb_##F(a), y = fb_##F(b);                                                                                    \
    if (isnan_##F(x) || isnan_##F(y)) {                                                                                \
        if (op == FOP_MAXNM || op == FOP_MINNM) {                                                                      \
            if (isqnan_##F(x) && !isnan_##F(y)) return b;                                                              \
            if (isqnan_##F(y) && !isnan_##F(x)) return a;                                                              \
        }                                                                                                              \
        return nan2_##F(c, a, b);                                                                                      \
    }                                                                                                                  \
    if (op == FOP_MAX || op == FOP_MAXNM) return a == b ? fv_##F(x & y) : (a > b ? a : b);                             \
    return a == b ? fv_##F(x | y) : (a < b ? a : b);                                                                   \
}                                                                                                                      \
static T slow_##F(Cpu *c, int op, T a, T b, T d) {                                                                     \
    const U SGN = (U)1 << (NB - 1), MINN = (U)1 << MB;                                                                 \
    uint64_t fpcr = c->fpcr;                                                                                           \
    if (fpcr & FPCR_FZ) a = flush_##F(a), b = flush_##F(b), d = flush_##F(d);                                          \
    if (op >= FOP_MAX && op <= FOP_MINNM) return minmax_##F(c, op, a, b);                                              \
    int old = fegetround();                                                                                            \
    fesetround(simd_fe_mode(fpcr));                                                                                    \
    volatile T va = a, vb = b, vd = d;                                                                                 \
    volatile T vr = (op == FOP_RSQRTS) ? rsqrts_calc_##F(va, vb) : fcalc_##F(op, va, vb, vd);                          \
    T r = vr;                                                                                                          \
    if (fbad_##F(op, r)) { vr = fix_##F(c, op, a, b, d); r = vr; }                                                     \
    if ((fpcr & FPCR_FZ) && (fb_##F(r) & ~SGN) <= MINN && !iszero_##F(fb_##F(r))) {                                    \
        if ((fb_##F(r) & ~SGN) == MINN) {                                                                              \
            fesetround(FE_TOWARDZERO);                                                                                 \
            volatile T vz = fcalc_##F(op, va, vb, vd);                                                                 \
            if ((fb_##F(vz) & ~SGN) < MINN) r = fv_##F(fb_##F(r) & SGN);                                               \
        } else {                                                                                                       \
            r = fv_##F(fb_##F(r) & SGN);                                                                               \
        }                                                                                                              \
    }                                                                                                                  \
    fesetround(old);                                                                                                   \
    return r;                                                                                                          \
}                                                                                                                      \
static T op_##F(Cpu *c, int op, T a, T b, T d) {                                                                       \
    if (__builtin_expect((c->fpcr & FPCR_SLOW) != 0, 0)) return slow_##F(c, op, a, b, d);                              \
    if (op >= FOP_MAX && op <= FOP_MINNM) return minmax_##F(c, op, a, b);                                              \
    T r = fcalc_##F(op, a, b, d);                                                                                      \
    if (__builtin_expect(fbad_##F(op, r), 0)) r = fix_##F(c, op, a, b, d);                                             \
    return r;                                                                                                          \
}                                                                                                                      \
static uint64_t cmp_##F(Cpu *c, T a, T b) {                                                                            \
    a = fz_##F(c, a); b = fz_##F(c, b);                                                                                \
    return a == b ? 0x60000000ull : a < b ? 0x80000000ull : a > b ? 0x20000000ull : 0x30000000ull;                     \
}                                                                                                                      \
static U fcmp_mask_##F(Cpu *c, int cop, T a, T b) {                                                                    \
    a = fz_##F(c, a); b = fz_##F(c, b);                                                                                \
    if (cop >= 3) { a = FABS_FN(a); b = FABS_FN(b); }                                                                  \
    int ok = (cop == 0) ? (a == b) : (cop == 1 || cop == 3) ? (a >= b) : (a > b);                                      \
    return ok ? ~(U)0 : (U)0;                                                                                          \
}                                                                                                                      \
static T rnd_##F(T x, int rm) {                                                                                        \
    switch (rm) {                                                                                                      \
    case 0: return RINT_FN(x);                                                                                         \
    case 1: return CEIL_FN(x);                                                                                         \
    case 2: return FLOOR_FN(x);                                                                                        \
    case 3: return TRUNC_FN(x);                                                                                        \
    default: return ROUND_FN(x);                                                                                       \
    }                                                                                                                  \
}                                                                                                                      \
static T frint_##F(Cpu *c, T x, int rm) {                                                                              \
    x = fz_##F(c, x);                                                                                                  \
    if (rm >= 5) rm = (int)((c->fpcr >> 22) & 3);                                                                      \
    T r = rnd_##F(x, rm);                                                                                              \
    if (r != r) r = nan1_##F(c, x);                                                                                    \
    return r;                                                                                                          \
}                                                                                                                      \
static uint64_t toint_##F(Cpu *c, T x, int rm, int fbits, int ib, int uns) {                                           \
    x = fz_##F(c, x);                                                                                                  \
    if (fbits) x = x * (T)(1ull << (fbits - 1)) * (T)2.0;                                                              \
    T r = rnd_##F(x, rm);                                                                                              \
    if (r != r) return 0ull;                                                                                           \
    if (uns) {                                                                                                         \
        if (r <= (T)0.0) return 0ull;                                                                                  \
        if (ib == 32) return r >= (T)4294967296.0 ? 0xffffffffull : (uint32_t)r;                                       \
        return r >= (T)18446744073709551616.0 ? ~0ull : (uint64_t)r;                                                   \
    }                                                                                                                  \
    if (ib == 32) return r >= (T)2147483648.0 ? 0x7fffffffull : r < (T)-2147483648.0 ? 0x80000000ull : (uint32_t)(int32_t)r; \
    return r >= (T)9223372036854775808.0 ? 0x7fffffffffffffffull                                                       \
         : r < (T)-9223372036854775808.0 ? 0x8000000000000000ull : (uint64_t)(int64_t)r;                               \
}                                                                                                                      \
static T fromint_##F(Cpu *c, uint64_t v, int ib, int uns, int fbits) {                                                 \
    T r;                                                                                                               \
    if (__builtin_expect((c->fpcr & FPCR_RM) != 0, 0)) {                                                               \
        int old = fegetround();                                                                                        \
        fesetround(simd_fe_mode(c->fpcr));                                                                             \
        volatile uint64_t vv = v;                                                                                      \
        volatile T vr = uns ? (ib == 32 ? (T)(uint32_t)vv : (T)vv)                                                     \
                            : (ib == 32 ? (T)(int32_t)vv  : (T)(int64_t)vv);                                           \
        fesetround(old);                                                                                               \
        r = vr;                                                                                                        \
    } else {                                                                                                           \
        r = uns ? (ib == 32 ? (T)(uint32_t)v : (T)v)                                                                   \
                : (ib == 32 ? (T)(int32_t)v  : (T)(int64_t)v);                                                         \
    }                                                                                                                  \
    if (fbits) r = r / (T)(1ull << (fbits - 1)) / (T)2.0;                                                              \
    return r;                                                                                                          \
}                                                                                                                      \
static T recpe_##F(Cpu *c, T a) {                                                                                      \
    const U SGN = (U)1 << (NB - 1), EXPM = (((U)1 << EB) - 1) << MB;                                                   \
    U x = fb_##F(fz_##F(c, a)), s = x & SGN;                                                                           \
    if (isnan_##F(x)) return nan1_##F(c, a);                                                                           \
    if (isinf_##F(x)) return fv_##F(s);                                                                                \
    if (iszero_##F(x)) return fv_##F(s | EXPM);                                                                        \
    U mag = x & ~SGN;                                                                                                  \
    if (mag < ((U)1 << (MB - 2))) {                                                                                    \
        int rm = (int)((c->fpcr >> 22) & 3);                                                                           \
        int inf = (rm == 0) || (rm == 1 && !s) || (rm == 2 && s);                                                      \
        return fv_##F(s | (inf ? EXPM : (EXPM - 1)));                                                                  \
    }                                                                                                                  \
    int64_t e = (int64_t)(mag >> MB);                                                                                  \
    U frac = mag & (((U)1 << MB) - 1);                                                                                 \
    if ((c->fpcr & FPCR_FZ) && e >= (int64_t)((1 << EB) - 3)) return fv_##F(s);                                        \
    if (e == 0) {                                                                                                      \
        if (!(frac >> (MB - 1))) { e = -1; frac = (frac << 2) & (((U)1 << MB) - 1); }                                  \
        else frac = (frac << 1) & (((U)1 << MB) - 1);                                                                  \
    }                                                                                                                  \
    int scaled = 256 | (int)(frac >> (MB - 8));                                                                        \
    int64_t re = (int64_t)((1 << EB) - 3) - e;                                                                         \
    U est = (U)simd_recip_tab[scaled - 256];                                                                           \
    U f = est << (MB - 8);                                                                                             \
    if (re == 0) f = (f >> 1) | ((U)1 << (MB - 1));                                                                    \
    else if (re == -1) { f = (f >> 2) | ((U)1 << (MB - 2)); re = 0; }                                                  \
    return fv_##F(s | ((U)re << MB) | f);                                                                              \
}                                                                                                                      \
static T rsqrte_##F(Cpu *c, T a) {                                                                                     \
    const U SGN = (U)1 << (NB - 1), EXPM = (((U)1 << EB) - 1) << MB, QB = (U)1 << (MB - 1), DNAN = EXPM | QB;          \
    U x = fb_##F(fz_##F(c, a)), s = x & SGN;                                                                           \
    if (isnan_##F(x)) return nan1_##F(c, a);                                                                           \
    if (iszero_##F(x)) return fv_##F(s | EXPM);                                                                        \
    if (s) return fv_##F(DNAN);                                                                                        \
    if (isinf_##F(x)) return (T)0.0;                                                                                   \
    int64_t e = (int64_t)(x >> MB);                                                                                    \
    U frac = x & (((U)1 << MB) - 1);                                                                                   \
    if (e == 0) {                                                                                                      \
        while (!(frac >> (MB - 1))) { frac <<= 1; e--; }                                                               \
        frac = (frac << 1) & (((U)1 << MB) - 1);                                                                       \
    }                                                                                                                  \
    int scaled = (e & 1) ? (128 | (int)(frac >> (MB - 7))) : (256 | (int)(frac >> (MB - 8)));                          \
    int64_t re = ((int64_t)(3 * ((1 << (EB - 1)) - 1) - 1) - e) / 2;                                                   \
    U est = (U)simd_rsqrt_tab[scaled - 128];                                                                           \
    return fv_##F(((U)re << MB) | (est << (MB - 8)));                                                                  \
}                                                                                                                      \
static T recpx_##F(Cpu *c, T a) {                                                                                      \
    const U SGN = (U)1 << (NB - 1), EXPM = (((U)1 << EB) - 1) << MB, MINN = (U)1 << MB;                                \
    U x = fb_##F(fz_##F(c, a)), s = x & SGN;                                                                           \
    if (isnan_##F(x)) return nan1_##F(c, a);                                                                           \
    if (!(x & EXPM)) return fv_##F(s | (EXPM - MINN));                                                                 \
    return fv_##F(s | (~x & EXPM));                                                                                    \
}

DEFINE_FP_CORE(s, float,  uint32_t, 32,  8, 23, fabsf, sqrtf, fmaf, rintf, ceilf, floorf, truncf, roundf)
DEFINE_FP_CORE(d, double, uint64_t, 64, 11, 52, fabs,  sqrt,  fma,  rint,  ceil,  floor,  trunc,  round)

// ---- Precision conversions (s<->d, s/d<->h)
static double simd_s2d(Cpu *c, float x) {
    uint32_t u = fb_s(fz_s(c, x));
    if (isnan_s(u)) {
        if (c->fpcr & FPCR_DN) return fv_d(0x7ff8000000000000ull);
        return fv_d(((uint64_t)(u >> 31) << 63) | 0x7ff8000000000000ull | ((uint64_t)(u & 0x3fffffu) << 29));
    }
    return (double)fv_s(u);
}

static float simd_d2s(Cpu *c, double x) {
    uint64_t u = fb_d(fz_d(c, x));
    if (isnan_d(u)) {
        if (c->fpcr & FPCR_DN) return fv_s(0x7fc00000u);
        return fv_s(((uint32_t)(u >> 63) << 31) | 0x7fc00000u | (uint32_t)((u >> 29) & 0x3fffffu));
    }
    x = fv_d(u);
    if (__builtin_expect((c->fpcr & FPCR_SLOW) != 0, 0)) {
        if ((c->fpcr & FPCR_FZ) && fabs(x) < 0x1p-126 && x != 0.0) return fv_s((uint32_t)(u >> 63) << 31);
        int old = fegetround();
        fesetround(simd_fe_mode(c->fpcr));
        volatile double vx = x;
        volatile float vr = (float)vx;
        fesetround(old);
        return vr;
    }
    return (float)x;
}

static float simd_d2s_odd(Cpu *c, double x) {
    uint64_t u = fb_d(fz_d(c, x));
    if (isnan_d(u)) return simd_d2s(c, x);
    x = fv_d(u);
    if ((c->fpcr & FPCR_FZ) && fabs(x) < 0x1p-126 && x != 0.0) return fv_s((uint32_t)(u >> 63) << 31);
    float f = (float)x;
    if ((double)f != x && x == x) {
        uint32_t b = fb_s(f);
        if (fabs((double)f) > fabs(x)) b--;
        return fv_s(b | 1u);
    }
    return f;
}

static uint64_t simd_rnd_shift(uint64_t m, int sh, int rm, int neg) {
    if (sh >= 64) return (uint64_t)((rm == 1 && !neg && m) || (rm == 2 && neg && m));
    uint64_t q = m >> sh, rem = m & ((1ull << sh) - 1ull), half = 1ull << (sh - 1);
    if (rm == 0) q += (rem > half || (rem == half && (q & 1ull))) ? 1ull : 0ull;
    else if (rm == 1) q += (rem && !neg) ? 1ull : 0ull;
    else if (rm == 2) q += (rem && neg) ? 1ull : 0ull;
    return q;
}

static uint16_t simd_d2h(Cpu *c, uint64_t u) {
    uint64_t fpcr = c->fpcr;
    int ahp = !!(fpcr & FPCR_AHP), rm = (int)((fpcr >> 22) & 3), neg = (int)(u >> 63);
    uint16_t s = (uint16_t)(neg << 15);
    int e = (int)((u >> 52) & 0x7ff);
    uint64_t f = u & ((1ull << 52) - 1ull);
    if (e == 0x7ff) {
        if (f) return ahp ? s : (fpcr & FPCR_DN) ? 0x7e00u : (uint16_t)(s | 0x7e00u | (uint16_t)(f >> 42));
        return ahp ? (uint16_t)(s | 0x7fffu) : (uint16_t)(s | 0x7c00u);
    }
    if (!e && !f) return s;
    uint64_t m = e ? (f | (1ull << 52)) : f;
    int E = e ? (e - 1075) : -1074, ue = e ? (e - 1023) : -1023;
    int bits;
    if (ue < -14) {
        bits = (int)simd_rnd_shift(m, -24 - E, rm, neg);
    } else {
        bits = ((ue + 14) << 10) + (int)simd_rnd_shift(m, 42, rm, neg);
    }
    if (ahp) return (uint16_t)(s | (bits > 0x7fff ? 0x7fff : bits));
    if (bits >= 0x7c00) {
        int inf = (rm == 0) || (rm == 1 && !neg) || (rm == 2 && neg);
        return (uint16_t)(s | (inf ? 0x7c00 : 0x7bff));
    }
    return (uint16_t)(s | bits);
}

static uint16_t simd_s2h(Cpu *c, float x) {
    uint32_t u = fb_s(fz_s(c, x));
    uint64_t d = isnan_s(u)
                     ? (((uint64_t)(u >> 31) << 63) | 0x7ff0000000000000ull | ((uint64_t)(u & 0x7fffffu) << 29))
                     : fb_d((double)fv_s(u));
    return simd_d2h(c, d);
}

static uint16_t simd_dd2h(Cpu *c, double x) {
    return simd_d2h(c, fb_d(fz_d(c, x)));
}

static uint64_t simd_h2dbits(Cpu *c, uint16_t h) {
    uint64_t s = (uint64_t)(h >> 15) << 63;
    int e = (h >> 10) & 31, f = h & 0x3ff;
    if (e == 31 && !(c->fpcr & FPCR_AHP)) {
        if (!f) return s | 0x7ff0000000000000ull;
        if (c->fpcr & FPCR_DN) return 0x7ff8000000000000ull;
        return s | 0x7ff8000000000000ull | ((uint64_t)f << 42);
    }
    if (!e) return fb_d((s ? -1.0 : 1.0) * f * 0x1p-24);
    return s | ((uint64_t)(e - 15 + 1023) << 52) | ((uint64_t)f << 42);
}

static double simd_h2d(Cpu *c, uint16_t h) { return fv_d(simd_h2dbits(c, h)); }

static float simd_h2s(Cpu *c, uint16_t h) {
    uint64_t d = simd_h2dbits(c, h);
    if (isnan_d(d)) return fv_s(((uint32_t)(d >> 63) << 31) | 0x7fc00000u | (uint32_t)((d >> 29) & 0x3fffffu));
    return (float)fv_d(d);
}

// ============================================================================
// Public Scalar FP Entry Points
// ============================================================================

void fp_op_s(Cpu *c, int op, int d, int n, int m) {
    v_set32(&c->v[d], fb_s(op_s(c, op, v_getf32(&c->v[n], 0), v_getf32(&c->v[m], 0), 0.0f)));
}

void fp_op_d(Cpu *c, int op, int d, int n, int m) {
    v_set64(&c->v[d], fb_d(op_d(c, op, v_getf64(&c->v[n], 0), v_getf64(&c->v[m], 0), 0.0)));
}

void fp_scalar_op_s(Cpu *c, int op, int d, int n, int m) {
    float a = v_getf32(&c->v[n], 0);
    if (op == FOP_RECPS || op == FOP_RSQRTS) a = neg_s(a);
    v_set32(&c->v[d], fb_s(op_s(c, op, a, v_getf32(&c->v[m], 0), 0.0f)));
}

void fp_scalar_op_d(Cpu *c, int op, int d, int n, int m) {
    double a = v_getf64(&c->v[n], 0);
    if (op == FOP_RECPS || op == FOP_RSQRTS) a = neg_d(a);
    v_set64(&c->v[d], fb_d(op_d(c, op, a, v_getf64(&c->v[m], 0), 0.0)));
}

void fp_fma_s(Cpu *c, int na, int nn, int d, int n, int m, int a) {
    float x = v_getf32(&c->v[a], 0), y = v_getf32(&c->v[n], 0);
    if (na) x = neg_s(x);
    if (nn) y = neg_s(y);
    v_set32(&c->v[d], fb_s(op_s(c, FOP_MADD, x, y, v_getf32(&c->v[m], 0))));
}

void fp_fma_d(Cpu *c, int na, int nn, int d, int n, int m, int a) {
    double x = v_getf64(&c->v[a], 0), y = v_getf64(&c->v[n], 0);
    if (na) x = neg_d(x);
    if (nn) y = neg_d(y);
    v_set64(&c->v[d], fb_d(op_d(c, FOP_MADD, x, y, v_getf64(&c->v[m], 0))));
}

void fp_dp1_s(Cpu *c, int opc, int d, int n) {
    uint32_t u = v_get32(&c->v[n], 0);
    switch (opc) {
    case 0: v_set32(&c->v[d], u); break;
    case 1: v_set32(&c->v[d], u & ~0x80000000u); break;
    case 2: v_set32(&c->v[d], u ^ 0x80000000u); break;
    case 3: v_set32(&c->v[d], fb_s(op_s(c, FOP_SQRT, fv_s(u), 0.0f, 0.0f))); break;
    case 4: v_set64(&c->v[d], fb_d(simd_s2d(c, fv_s(u)))); break;
    case 5: v_set16(&c->v[d], simd_s2h(c, fv_s(u))); break;
    default: v_set32(&c->v[d], fb_s(frint_s(c, fv_s(u), opc - 8))); break;
    }
}

void fp_dp1_d(Cpu *c, int opc, int d, int n) {
    uint64_t u = v_get64(&c->v[n], 0);
    switch (opc) {
    case 0: v_set64(&c->v[d], u); break;
    case 1: v_set64(&c->v[d], u & ~0x8000000000000000ull); break;
    case 2: v_set64(&c->v[d], u ^ 0x8000000000000000ull); break;
    case 3: v_set64(&c->v[d], fb_d(op_d(c, FOP_SQRT, fv_d(u), 0.0, 0.0))); break;
    case 4: v_set32(&c->v[d], fb_s(simd_d2s(c, fv_d(u)))); break;
    case 5: v_set16(&c->v[d], simd_dd2h(c, fv_d(u))); break;
    default: v_set64(&c->v[d], fb_d(frint_d(c, fv_d(u), opc - 8))); break;
    }
}

void fp_h2f(Cpu *c, int to_d, int d, int n) {
    uint16_t h = v_get16(&c->v[n], 0);
    if (to_d) v_set64(&c->v[d], fb_d(simd_h2d(c, h)));
    else      v_set32(&c->v[d], fb_s(simd_h2s(c, h)));
}

void fp_d2s_odd(Cpu *c, int d, int n) {
    v_set32(&c->v[d], fb_s(simd_d2s_odd(c, v_getf64(&c->v[n], 0))));
}

void fp_cmp_s(Cpu *c, int n, int m, int zero) {
    float a = v_getf32(&c->v[n], 0);
    float b = zero ? 0.0f : v_getf32(&c->v[m], 0);
    c->nzcv = cmp_s(c, a, b);
}

void fp_cmp_d(Cpu *c, int n, int m, int zero) {
    double a = v_getf64(&c->v[n], 0);
    double b = zero ? 0.0 : v_getf64(&c->v[m], 0);
    c->nzcv = cmp_d(c, a, b);
}

void fp_ccmp_s(Cpu *c, int cond_true, int n, int m, uint32_t nzcv_imm) {
    c->nzcv = cond_true ? cmp_s(c, v_getf32(&c->v[n], 0), v_getf32(&c->v[m], 0)) : (uint64_t)nzcv_imm;
}

void fp_ccmp_d(Cpu *c, int cond_true, int n, int m, uint32_t nzcv_imm) {
    c->nzcv = cond_true ? cmp_d(c, v_getf64(&c->v[n], 0), v_getf64(&c->v[m], 0)) : (uint64_t)nzcv_imm;
}

void fp_csel_s(Cpu *c, int cond_true, int d, int n, int m) {
    v_set32(&c->v[d], v_get32(&c->v[cond_true ? n : m], 0));
}

void fp_csel_d(Cpu *c, int cond_true, int d, int n, int m) {
    v_set64(&c->v[d], v_get64(&c->v[cond_true ? n : m], 0));
}

void fp_imm_s(Cpu *c, int d, uint32_t bits) { v_set32(&c->v[d], bits); }
void fp_imm_d(Cpu *c, int d, uint64_t bits) { v_set64(&c->v[d], bits); }

uint64_t fp_toint_s(Cpu *c, int rm, int fbits, int ib, int uns, int n) {
    return toint_s(c, v_getf32(&c->v[n], 0), rm, fbits, ib, uns);
}

uint64_t fp_toint_d(Cpu *c, int rm, int fbits, int ib, int uns, int n) {
    return toint_d(c, v_getf64(&c->v[n], 0), rm, fbits, ib, uns);
}

void fp_fromint_s(Cpu *c, int d, uint64_t v, int ib, int uns, int fbits) {
    v_set32(&c->v[d], fb_s(fromint_s(c, v, ib, uns, fbits)));
}

void fp_fromint_d(Cpu *c, int d, uint64_t v, int ib, int uns, int fbits) {
    v_set64(&c->v[d], fb_d(fromint_d(c, v, ib, uns, fbits)));
}

void fp_scalar_cmp_s(Cpu *c, int cop, int swap, int d, int n, int m) {
    float a = v_getf32(&c->v[n], 0), b = (m < 0) ? 0.0f : v_getf32(&c->v[m], 0);
    if (swap) { float t = a; a = b; b = t; }
    v_set32(&c->v[d], fcmp_mask_s(c, cop, a, b));
}

void fp_scalar_cmp_d(Cpu *c, int cop, int swap, int d, int n, int m) {
    double a = v_getf64(&c->v[n], 0), b = (m < 0) ? 0.0 : v_getf64(&c->v[m], 0);
    if (swap) { double t = a; a = b; b = t; }
    v_set64(&c->v[d], fcmp_mask_d(c, cop, a, b));
}

void fp_scalar_toint_s(Cpu *c, int rm, int fbits, int uns, int d, int n) {
    v_set32(&c->v[d], (uint32_t)toint_s(c, v_getf32(&c->v[n], 0), rm, fbits, 32, uns));
}

void fp_scalar_toint_d(Cpu *c, int rm, int fbits, int uns, int d, int n) {
    v_set64(&c->v[d], toint_d(c, v_getf64(&c->v[n], 0), rm, fbits, 64, uns));
}

void fp_scalar_fromint_s(Cpu *c, int fbits, int uns, int d, int n) {
    v_set32(&c->v[d], fb_s(fromint_s(c, v_get32(&c->v[n], 0), 32, uns, fbits)));
}

void fp_scalar_fromint_d(Cpu *c, int fbits, int uns, int d, int n) {
    v_set64(&c->v[d], fb_d(fromint_d(c, v_get64(&c->v[n], 0), 64, uns, fbits)));
}

void fp_recpx_s(Cpu *c, int d, int n)  { v_set32(&c->v[d], fb_s(recpx_s(c, v_getf32(&c->v[n], 0)))); }
void fp_recpx_d(Cpu *c, int d, int n)  { v_set64(&c->v[d], fb_d(recpx_d(c, v_getf64(&c->v[n], 0)))); }
void fp_recpe_s(Cpu *c, int d, int n)  { v_set32(&c->v[d], fb_s(recpe_s(c, v_getf32(&c->v[n], 0)))); }
void fp_recpe_d(Cpu *c, int d, int n)  { v_set64(&c->v[d], fb_d(recpe_d(c, v_getf64(&c->v[n], 0)))); }
void fp_rsqrte_s(Cpu *c, int d, int n) { v_set32(&c->v[d], fb_s(rsqrte_s(c, v_getf32(&c->v[n], 0)))); }
void fp_rsqrte_d(Cpu *c, int d, int n) { v_set64(&c->v[d], fb_d(rsqrte_d(c, v_getf64(&c->v[n], 0)))); }

void fp_scalar_idx_s(Cpu *c, int opc, int u, int d, int n, int m, int idx) {
    float a = v_getf32(&c->v[n], 0), el = v_getf32(&c->v[m], idx);
    if (opc == 9) {
        v_set32(&c->v[d], fb_s(op_s(c, u ? FOP_MULX : FOP_MUL, a, el, 0.0f)));
    } else {
        float acc = v_getf32(&c->v[d], 0);
        if (opc != 1) a = neg_s(a);
        v_set32(&c->v[d], fb_s(op_s(c, FOP_MADD, acc, a, el)));
    }
}

void fp_scalar_idx_d(Cpu *c, int opc, int u, int d, int n, int m, int idx) {
    double a = v_getf64(&c->v[n], 0), el = v_getf64(&c->v[m], idx);
    if (opc == 9) {
        v_set64(&c->v[d], fb_d(op_d(c, u ? FOP_MULX : FOP_MUL, a, el, 0.0)));
    } else {
        double acc = v_getf64(&c->v[d], 0);
        if (opc != 1) a = neg_d(a);
        v_set64(&c->v[d], fb_d(op_d(c, FOP_MADD, acc, a, el)));
    }
}

void fp_scalar_pair_s(Cpu *c, int op, int d, int n) {
    v_set32(&c->v[d], fb_s(op_s(c, op, v_getf32(&c->v[n], 0), v_getf32(&c->v[n], 1), 0.0f)));
}

void fp_scalar_pair_d(Cpu *c, int op, int d, int n) {
    v_set64(&c->v[d], fb_d(op_d(c, op, v_getf64(&c->v[n], 0), v_getf64(&c->v[n], 1), 0.0)));
}

// ============================================================================
// Public Vector FP Entry Points (Espresso PPC750CL Paired-Singles + leaf fast paths!)
// ============================================================================

static inline int32_t f32_ord_key(uint32_t u) {
    uint32_t m = (uint32_t)((int32_t)u >> 31) & 0x7FFFFFFFu;
    return (int32_t)(u ^ m);
}

static void __attribute__((noinline, cold)) v_fop_s_slow(Cpu *c, int op, int Q, int d, int n, int m) {
    int ne = Q ? 4 : 2;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < ne; i++) {
        float a = v_getf32(&c->v[n], i), b = v_getf32(&c->v[m], i);
        if (op == FOP_RECPS || op == FOP_RSQRTS) a = neg_s(a);
        v_put32(&r, i, fb_s(op_s(c, op, a, b, 0.0f)));
    }
    c->v[d] = r;
}

#ifdef __WIIU__
// Stage 2 or 4 little-endian 32-bit words from V128 into 16B-aligned BE staging buffer using ONLY 2 scratch GPRs!
static inline void ppc_stage4_le(uint32_t *dst, const uint8_t *src, uint32_t xor_mask) {
    uint32_t t, o;
    if (__builtin_constant_p(xor_mask) && xor_mask == 0u) {
        __asm__ (
            "lwbrx %[t], 0, %[s]\n\t"
            "li    %[o], 4\n\t"
            "stw   %[t], 0(%[d])\n\t"
            "lwbrx %[t], %[s], %[o]\n\t"
            "li    %[o], 8\n\t"
            "stw   %[t], 4(%[d])\n\t"
            "lwbrx %[t], %[s], %[o]\n\t"
            "li    %[o], 12\n\t"
            "stw   %[t], 8(%[d])\n\t"
            "lwbrx %[t], %[s], %[o]\n\t"
            "stw   %[t], 12(%[d])"
            : [t]"=&r"(t), [o]"=&r"(o), "=m"(*(uint32_t (*)[4])dst)
            : [s]"b"(src), [d]"b"(dst), "m"(*(const char (*)[16])src)
        );
    } else {
        __asm__ (
            "lwbrx %[t], 0, %[s]\n\t"
            "li    %[o], 4\n\t"
            "xor   %[t], %[t], %[x]\n\t"
            "stw   %[t], 0(%[d])\n\t"
            "lwbrx %[t], %[s], %[o]\n\t"
            "li    %[o], 8\n\t"
            "xor   %[t], %[t], %[x]\n\t"
            "stw   %[t], 4(%[d])\n\t"
            "lwbrx %[t], %[s], %[o]\n\t"
            "li    %[o], 12\n\t"
            "xor   %[t], %[t], %[x]\n\t"
            "stw   %[t], 8(%[d])\n\t"
            "lwbrx %[t], %[s], %[o]\n\t"
            "xor   %[t], %[t], %[x]\n\t"
            "stw   %[t], 12(%[d])"
            : [t]"=&r"(t), [o]"=&r"(o), "=m"(*(uint32_t (*)[4])dst)
            : [s]"b"(src), [d]"b"(dst), [x]"r"(xor_mask), "m"(*(const char (*)[16])src)
        );
    }
}

static inline void ppc_stage2_le(uint32_t *dst, const uint8_t *src, uint32_t xor_mask) {
    uint32_t t, o;
    if (__builtin_constant_p(xor_mask) && xor_mask == 0u) {
        __asm__ (
            "lwbrx %[t], 0, %[s]\n\t"
            "li    %[o], 4\n\t"
            "stw   %[t], 0(%[d])\n\t"
            "lwbrx %[t], %[s], %[o]\n\t"
            "stw   %[t], 4(%[d])"
            : [t]"=&r"(t), [o]"=&r"(o), "=m"(*(uint32_t (*)[2])dst)
            : [s]"b"(src), [d]"b"(dst), "m"(*(const char (*)[8])src)
        );
    } else {
        __asm__ (
            "lwbrx %[t], 0, %[s]\n\t"
            "li    %[o], 4\n\t"
            "xor   %[t], %[t], %[x]\n\t"
            "stw   %[t], 0(%[d])\n\t"
            "lwbrx %[t], %[s], %[o]\n\t"
            "xor   %[t], %[t], %[x]\n\t"
            "stw   %[t], 4(%[d])"
            : [t]"=&r"(t), [o]"=&r"(o), "=m"(*(uint32_t (*)[2])dst)
            : [s]"b"(src), [d]"b"(dst), [x]"r"(xor_mask), "m"(*(const char (*)[8])src)
        );
    }
}
#endif

ACNH_HOT void v_fop_s(Cpu *c, int op, int Q, int d, int n, int m) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
        const uint8_t *vn = c->v[n].b;
        const uint8_t *vm = c->v[m].b;
        if (op == FOP_ADD || op == FOP_SUB || op == FOP_MUL) {
#ifdef __WIIU__
            // Single contiguous 16B-aligned staging buffer: [0..3]=a, [4..7]=b, [8..11]=r (1 base GPR!)
            uint32_t buf[12] __attribute__((aligned(16)));
            if (Q) {
                ppc_stage4_le(buf + 0, vn, 0u);
                ppc_stage4_le(buf + 4, vm, 0u);
                double fa0, fa1, fb0, fb1;
                if (op == FOP_ADD) {
                    __asm__ (
                        "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
                        "psq_l  %[fa1],  8(%[p]), 0, 0\n\t"
                        "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
                        "psq_l  %[fb1], 24(%[p]), 0, 0\n\t"
                        "ps_add %[fa0], %[fa0], %[fb0]\n\t"
                        "ps_add %[fa1], %[fa1], %[fb1]\n\t"
                        "psq_st %[fa0], 32(%[p]), 0, 0\n\t"
                        "psq_st %[fa1], 40(%[p]), 0, 0"
                        : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1), "+m"(buf)
                        : [p]"b"(buf)
                    );
                } else if (op == FOP_SUB) {
                    __asm__ (
                        "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
                        "psq_l  %[fa1],  8(%[p]), 0, 0\n\t"
                        "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
                        "psq_l  %[fb1], 24(%[p]), 0, 0\n\t"
                        "ps_sub %[fa0], %[fa0], %[fb0]\n\t"
                        "ps_sub %[fa1], %[fa1], %[fb1]\n\t"
                        "psq_st %[fa0], 32(%[p]), 0, 0\n\t"
                        "psq_st %[fa1], 40(%[p]), 0, 0"
                        : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1), "+m"(buf)
                        : [p]"b"(buf)
                    );
                } else {
                    __asm__ (
                        "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
                        "psq_l  %[fa1],  8(%[p]), 0, 0\n\t"
                        "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
                        "psq_l  %[fb1], 24(%[p]), 0, 0\n\t"
                        "ps_mul %[fa0], %[fa0], %[fb0]\n\t"
                        "ps_mul %[fa1], %[fa1], %[fb1]\n\t"
                        "psq_st %[fa0], 32(%[p]), 0, 0\n\t"
                        "psq_st %[fa1], 40(%[p]), 0, 0"
                        : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fb0]"=&f"(fb0), [fb1]"=&f"(fb1), "+m"(buf)
                        : [p]"b"(buf)
                    );
                }
                uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
                if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r1 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r2 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r3 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0);
                    le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2);
                    le_st32(vd + 12, r3);
                    return;
                }
            } else {
                ppc_stage2_le(buf + 0, vn, 0u);
                ppc_stage2_le(buf + 4, vm, 0u);
                double fa0, fb0;
                if (op == FOP_ADD) {
                    __asm__ (
                        "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
                        "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
                        "ps_add %[fa0], %[fa0], %[fb0]\n\t"
                        "psq_st %[fa0], 32(%[p]), 0, 0"
                        : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), "+m"(buf)
                        : [p]"b"(buf)
                    );
                } else if (op == FOP_SUB) {
                    __asm__ (
                        "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
                        "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
                        "ps_sub %[fa0], %[fa0], %[fb0]\n\t"
                        "psq_st %[fa0], 32(%[p]), 0, 0"
                        : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), "+m"(buf)
                        : [p]"b"(buf)
                    );
                } else {
                    __asm__ (
                        "psq_l  %[fa0],  0(%[p]), 0, 0\n\t"
                        "psq_l  %[fb0], 16(%[p]), 0, 0\n\t"
                        "ps_mul %[fa0], %[fa0], %[fb0]\n\t"
                        "psq_st %[fa0], 32(%[p]), 0, 0"
                        : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), "+m"(buf)
                        : [p]"b"(buf)
                    );
                }
                uint32_t r0 = buf[8], r1 = buf[9];
                if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r1 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0);
                    le_st32(vd + 4, r1);
                    ((acnh_u32u *)vd)[2] = 0u;
                    ((acnh_u32u *)vd)[3] = 0u;
                    return;
                }
            }
#else
            float a0 = v_getf32(&c->v[n], 0), b0 = v_getf32(&c->v[m], 0);
            float a1 = v_getf32(&c->v[n], 1), b1 = v_getf32(&c->v[m], 1);
            float r0 = (op == FOP_ADD) ? (a0 + b0) : (op == FOP_SUB) ? (a0 - b0) : (a0 * b0);
            float r1 = (op == FOP_ADD) ? (a1 + b1) : (op == FOP_SUB) ? (a1 - b1) : (a1 * b1);
            if (Q) {
                float a2 = v_getf32(&c->v[n], 2), b2 = v_getf32(&c->v[m], 2);
                float a3 = v_getf32(&c->v[n], 3), b3 = v_getf32(&c->v[m], 3);
                float r2 = (op == FOP_ADD) ? (a2 + b2) : (op == FOP_SUB) ? (a2 - b2) : (a2 * b2);
                float r3 = (op == FOP_ADD) ? (a3 + b3) : (op == FOP_SUB) ? (a3 - b3) : (a3 * b3);
                if (__builtin_expect(r0 == r0 && r1 == r1 && r2 == r2 && r3 == r3, 1)) {
                    v_putf32(&c->v[d], 0, r0); v_putf32(&c->v[d], 1, r1);
                    v_putf32(&c->v[d], 2, r2); v_putf32(&c->v[d], 3, r3);
                    return;
                }
            } else if (__builtin_expect(r0 == r0 && r1 == r1, 1)) {
                v_putf32(&c->v[d], 0, r0); v_putf32(&c->v[d], 1, r1);
                ((acnh_u32u *)c->v[d].b)[2] = 0u;
                ((acnh_u32u *)c->v[d].b)[3] = 0u;
                return;
            }
#endif
        } else if (op == FOP_MAX || op == FOP_MIN || op == FOP_MAXNM || op == FOP_MINNM) {
            // Pure-integer IEEE-754 total-order min/max: exact for ±0, ±Inf, denormals; zero FP-GPR stalls!
            int is_max = (op == FOP_MAX || op == FOP_MAXNM);
            uint32_t a0 = le_ld32(vn + 0), b0 = le_ld32(vm + 0);
            uint32_t a1 = le_ld32(vn + 4), b1 = le_ld32(vm + 4);
            if (__builtin_expect((a0 & 0x7FFFFFFFu) <= 0x7F800000u && (b0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                 (a1 & 0x7FFFFFFFu) <= 0x7F800000u && (b1 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                int32_t ka0 = f32_ord_key(a0), kb0 = f32_ord_key(b0);
                int32_t ka1 = f32_ord_key(a1), kb1 = f32_ord_key(b1);
                uint32_t r0 = is_max ? (ka0 >= kb0 ? a0 : b0) : (ka0 <= kb0 ? a0 : b0);
                uint32_t r1 = is_max ? (ka1 >= kb1 ? a1 : b1) : (ka1 <= kb1 ? a1 : b1);
                if (Q) {
                    uint32_t a2 = le_ld32(vn + 8),  b2 = le_ld32(vm + 8);
                    uint32_t a3 = le_ld32(vn + 12), b3 = le_ld32(vm + 12);
                    if (__builtin_expect((a2 & 0x7FFFFFFFu) <= 0x7F800000u && (b2 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                         (a3 & 0x7FFFFFFFu) <= 0x7F800000u && (b3 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                        int32_t ka2 = f32_ord_key(a2), kb2 = f32_ord_key(b2);
                        int32_t ka3 = f32_ord_key(a3), kb3 = f32_ord_key(b3);
                        uint32_t r2 = is_max ? (ka2 >= kb2 ? a2 : b2) : (ka2 <= kb2 ? a2 : b2);
                        uint32_t r3 = is_max ? (ka3 >= kb3 ? a3 : b3) : (ka3 <= kb3 ? a3 : b3);
                        uint8_t *vd = c->v[d].b;
                        le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                        le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                        return;
                    }
                } else {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((acnh_u32u *)vd)[2] = 0u;
                    ((acnh_u32u *)vd)[3] = 0u;
                    return;
                }
            }
        } else if (op == FOP_DIV) {
#ifdef __WIIU__
            // PPC750CL has no ps_div: stage all words upfront before scalar fdivs to eliminate LSU stalls
            uint32_t buf[12] __attribute__((aligned(16)));
            if (Q) {
                ppc_stage4_le(buf + 0, vn, 0u);
                ppc_stage4_le(buf + 4, vm, 0u);
                float f0, f1, f2, f3, g0, g1, g2, g3;
                __asm__ (
                    "lfs   %[f0],  0(%[p])\n\t"
                    "lfs   %[f1],  4(%[p])\n\t"
                    "lfs   %[f2],  8(%[p])\n\t"
                    "lfs   %[f3], 12(%[p])\n\t"
                    "lfs   %[g0], 16(%[p])\n\t"
                    "lfs   %[g1], 20(%[p])\n\t"
                    "lfs   %[g2], 24(%[p])\n\t"
                    "lfs   %[g3], 28(%[p])\n\t"
                    "fdivs %[f0], %[f0], %[g0]\n\t"
                    "fdivs %[f1], %[f1], %[g1]\n\t"
                    "fdivs %[f2], %[f2], %[g2]\n\t"
                    "fdivs %[f3], %[f3], %[g3]\n\t"
                    "stfs  %[f0], 32(%[p])\n\t"
                    "stfs  %[f1], 36(%[p])\n\t"
                    "stfs  %[f2], 40(%[p])\n\t"
                    "stfs  %[f3], 44(%[p])"
                    : [f0]"=&f"(f0), [f1]"=&f"(f1), [f2]"=&f"(f2), [f3]"=&f"(f3),
                      [g0]"=&f"(g0), [g1]"=&f"(g1), [g2]"=&f"(g2), [g3]"=&f"(g3),
                      "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
                if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r1 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r2 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r3 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            } else {
                ppc_stage2_le(buf + 0, vn, 0u);
                ppc_stage2_le(buf + 4, vm, 0u);
                float f0, f1, g0, g1;
                __asm__ (
                    "lfs   %[f0],  0(%[p])\n\t"
                    "lfs   %[f1],  4(%[p])\n\t"
                    "lfs   %[g0], 16(%[p])\n\t"
                    "lfs   %[g1], 20(%[p])\n\t"
                    "fdivs %[f0], %[f0], %[g0]\n\t"
                    "fdivs %[f1], %[f1], %[g1]\n\t"
                    "stfs  %[f0], 32(%[p])\n\t"
                    "stfs  %[f1], 36(%[p])"
                    : [f0]"=&f"(f0), [f1]"=&f"(f1), [g0]"=&f"(g0), [g1]"=&f"(g1), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9];
                if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r1 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((acnh_u32u *)vd)[2] = 0u;
                    ((acnh_u32u *)vd)[3] = 0u;
                    return;
                }
            }
#endif
        }
    }
    TAIL_CALL(v_fop_s_slow(c, op, Q, d, n, m));
}

void v_fop_d(Cpu *c, int op, int Q, int d, int n, int m) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < 2; i++) {
        double a = v_getf64(&c->v[n], i), b = v_getf64(&c->v[m], i);
        if (op == FOP_RECPS || op == FOP_RSQRTS) a = neg_d(a);
        v_put64(&r, i, fb_d(op_d(c, op, a, b, 0.0)));
    }
    c->v[d] = r;
}

static void __attribute__((noinline, cold)) v_fma_s_slow(Cpu *c, int sub, int Q, int d, int n, int m) {
    int ne = Q ? 4 : 2;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < ne; i++) {
        float acc = v_getf32(&c->v[d], i);
        float a = v_getf32(&c->v[n], i);
        if (sub) a = neg_s(a);
        v_put32(&r, i, fb_s(op_s(c, FOP_MADD, acc, a, v_getf32(&c->v[m], i))));
    }
    c->v[d] = r;
}

ACNH_HOT void v_fma_s(Cpu *c, int sub, int Q, int d, int n, int m) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
#ifdef __WIIU__
        // Single 16B-aligned staging buffer: [0..3]=a, [4..7]=b, [8..11]=acc, [12..15]=r (1 base GPR!)
        uint32_t buf[16] __attribute__((aligned(16)));
        uint32_t sgn = sub ? 0x80000000u : 0u;
        if (Q) {
            ppc_stage4_le(buf + 0, c->v[n].b, sgn);
            ppc_stage4_le(buf + 4, c->v[m].b, 0u);
            ppc_stage4_le(buf + 8, c->v[d].b, 0u);
            double fa0, fa1, fb0, fb1, fc0, fc1;
            __asm__ (
                "psq_l   %[fa0],  0(%[p]), 0, 0\n\t"
                "psq_l   %[fa1],  8(%[p]), 0, 0\n\t"
                "psq_l   %[fb0], 16(%[p]), 0, 0\n\t"
                "psq_l   %[fb1], 24(%[p]), 0, 0\n\t"
                "psq_l   %[fc0], 32(%[p]), 0, 0\n\t"
                "psq_l   %[fc1], 40(%[p]), 0, 0\n\t"
                "ps_madd %[fa0], %[fa0], %[fb0], %[fc0]\n\t"
                "ps_madd %[fa1], %[fa1], %[fb1], %[fc1]\n\t"
                "psq_st  %[fa0], 48(%[p]), 0, 0\n\t"
                "psq_st  %[fa1], 56(%[p]), 0, 0"
                : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1),
                  [fb0]"=&f"(fb0), [fb1]"=&f"(fb1),
                  [fc0]"=&f"(fc0), [fc1]"=&f"(fc1),
                  "+m"(buf)
                : [p]"b"(buf)
            );
            uint32_t r0 = buf[12], r1 = buf[13], r2 = buf[14], r3 = buf[15];
            if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                 (r1 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                 (r2 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                 (r3 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                return;
            }
        } else {
            ppc_stage2_le(buf + 0, c->v[n].b, sgn);
            ppc_stage2_le(buf + 4, c->v[m].b, 0u);
            ppc_stage2_le(buf + 8, c->v[d].b, 0u);
            double fa0, fb0, fc0;
            __asm__ (
                "psq_l   %[fa0],  0(%[p]), 0, 0\n\t"
                "psq_l   %[fb0], 16(%[p]), 0, 0\n\t"
                "psq_l   %[fc0], 32(%[p]), 0, 0\n\t"
                "ps_madd %[fa0], %[fa0], %[fb0], %[fc0]\n\t"
                "psq_st  %[fa0], 48(%[p]), 0, 0"
                : [fa0]"=&f"(fa0), [fb0]"=&f"(fb0), [fc0]"=&f"(fc0), "+m"(buf)
                : [p]"b"(buf)
            );
            uint32_t r0 = buf[12], r1 = buf[13];
            if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                 (r1 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                uint8_t *vd = c->v[d].b;
                le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                ((acnh_u32u *)vd)[2] = 0u;
                ((acnh_u32u *)vd)[3] = 0u;
                return;
            }
        }
#else
        float acc0 = v_getf32(&c->v[d], 0), a0 = v_getf32(&c->v[n], 0), b0 = v_getf32(&c->v[m], 0);
        float acc1 = v_getf32(&c->v[d], 1), a1 = v_getf32(&c->v[n], 1), b1 = v_getf32(&c->v[m], 1);
        float r0 = __builtin_fmaf(sub ? -a0 : a0, b0, acc0);
        float r1 = __builtin_fmaf(sub ? -a1 : a1, b1, acc1);
        if (Q) {
            float acc2 = v_getf32(&c->v[d], 2), a2 = v_getf32(&c->v[n], 2), b2 = v_getf32(&c->v[m], 2);
            float acc3 = v_getf32(&c->v[d], 3), a3 = v_getf32(&c->v[n], 3), b3 = v_getf32(&c->v[m], 3);
            float r2 = __builtin_fmaf(sub ? -a2 : a2, b2, acc2);
            float r3 = __builtin_fmaf(sub ? -a3 : a3, b3, acc3);
            if (__builtin_expect(r0 == r0 && r1 == r1 && r2 == r2 && r3 == r3, 1)) {
                v_putf32(&c->v[d], 0, r0); v_putf32(&c->v[d], 1, r1);
                v_putf32(&c->v[d], 2, r2); v_putf32(&c->v[d], 3, r3);
                return;
            }
        } else if (__builtin_expect(r0 == r0 && r1 == r1, 1)) {
            v_putf32(&c->v[d], 0, r0); v_putf32(&c->v[d], 1, r1);
            ((acnh_u32u *)c->v[d].b)[2] = 0u;
            ((acnh_u32u *)c->v[d].b)[3] = 0u;
            return;
        }
#endif
    }
    TAIL_CALL(v_fma_s_slow(c, sub, Q, d, n, m));
}

void v_fma_d(Cpu *c, int sub, int Q, int d, int n, int m) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < 2; i++) {
        double acc = v_getf64(&c->v[d], i);
        double a = v_getf64(&c->v[n], i);
        if (sub) a = neg_d(a);
        v_put64(&r, i, fb_d(op_d(c, FOP_MADD, acc, a, v_getf64(&c->v[m], i))));
    }
    c->v[d] = r;
}

void v_fpair_s(Cpu *c, int op, int Q, int d, int n, int m) {
    V128 r;
    memset(&r, 0, sizeof r);
    int ne = Q ? 4 : 2;
    float src[8];
    for (int i = 0; i < ne; i++) src[i] = v_getf32(&c->v[n], i);
    for (int i = 0; i < ne; i++) src[ne + i] = v_getf32(&c->v[m], i);
    for (int i = 0; i < ne; i++)
        v_put32(&r, i, fb_s(op_s(c, op, src[2 * i], src[2 * i + 1], 0.0f)));
    c->v[d] = r;
}

void v_fpair_d(Cpu *c, int op, int Q, int d, int n, int m) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    double src[4] = {
        v_getf64(&c->v[n], 0), v_getf64(&c->v[n], 1),
        v_getf64(&c->v[m], 0), v_getf64(&c->v[m], 1)
    };
    for (int i = 0; i < 2; i++)
        v_put64(&r, i, fb_d(op_d(c, op, src[2 * i], src[2 * i + 1], 0.0)));
    c->v[d] = r;
}

static void __attribute__((noinline, cold)) v_fidx_s_slow(Cpu *c, int opc, int u, int Q, int d, int n, int m, int idx) {
    int ne = Q ? 4 : 2;
    V128 r;
    memset(&r, 0, sizeof r);
    float el = v_getf32(&c->v[m], idx);
    for (int i = 0; i < ne; i++) {
        float a = v_getf32(&c->v[n], i);
        if (opc == 9) {
            v_put32(&r, i, fb_s(op_s(c, u ? FOP_MULX : FOP_MUL, a, el, 0.0f)));
        } else {
            float acc = v_getf32(&c->v[d], i);
            if (opc != 1) a = neg_s(a);
            v_put32(&r, i, fb_s(op_s(c, FOP_MADD, acc, a, el)));
        }
    }
    c->v[d] = r;
}

ACNH_HOT void v_fidx_s(Cpu *c, int opc, int u, int Q, int d, int n, int m, int idx) {
    if (__builtin_expect((c->fpcr & FPCR_SLOW) == 0ull, 1)) {
#ifdef __WIIU__
        // Single 16B-aligned staging buffer: [0..3]=a, [4..7]=acc, [8..11]=r, [12]=el (1 base GPR!)
        uint32_t buf[16] __attribute__((aligned(16)));
        uint32_t sel = le_ld32(c->v[m].b + (idx << 2));
        if (opc == 9) {
            buf[12] = sel;
            if (Q) {
                ppc_stage4_le(buf + 0, c->v[n].b, 0u);
                double fa0, fa1, fel;
                __asm__ (
                    "lfs      %[fel], 48(%[p])\n\t"
                    "psq_l    %[fa0],  0(%[p]), 0, 0\n\t"
                    "psq_l    %[fa1],  8(%[p]), 0, 0\n\t"
                    "ps_muls0 %[fa0], %[fa0], %[fel]\n\t"
                    "ps_muls0 %[fa1], %[fa1], %[fel]\n\t"
                    "psq_st   %[fa0], 32(%[p]), 0, 0\n\t"
                    "psq_st   %[fa1], 40(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1), [fel]"=&f"(fel), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
                if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r1 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r2 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r3 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            } else {
                ppc_stage2_le(buf + 0, c->v[n].b, 0u);
                double fa0, fel;
                __asm__ (
                    "lfs      %[fel], 48(%[p])\n\t"
                    "psq_l    %[fa0],  0(%[p]), 0, 0\n\t"
                    "ps_muls0 %[fa0], %[fa0], %[fel]\n\t"
                    "psq_st   %[fa0], 32(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fel]"=&f"(fel), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9];
                if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r1 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((acnh_u32u *)vd)[2] = 0u;
                    ((acnh_u32u *)vd)[3] = 0u;
                    return;
                }
            }
        } else {
            // For FMLS (opc != 1), flipping scalar el's sign bit is 100% bit-exact for all non-NaN results
            if (opc != 1) sel ^= 0x80000000u;
            buf[12] = sel;
            if (Q) {
                ppc_stage4_le(buf + 0, c->v[n].b, 0u);
                ppc_stage4_le(buf + 4, c->v[d].b, 0u);
                double fa0, fa1, fc0, fc1, fel;
                __asm__ (
                    "lfs       %[fel], 48(%[p])\n\t"
                    "psq_l     %[fa0],  0(%[p]), 0, 0\n\t"
                    "psq_l     %[fa1],  8(%[p]), 0, 0\n\t"
                    "psq_l     %[fc0], 16(%[p]), 0, 0\n\t"
                    "psq_l     %[fc1], 24(%[p]), 0, 0\n\t"
                    "ps_madds0 %[fa0], %[fa0], %[fel], %[fc0]\n\t"
                    "ps_madds0 %[fa1], %[fa1], %[fel], %[fc1]\n\t"
                    "psq_st    %[fa0], 32(%[p]), 0, 0\n\t"
                    "psq_st    %[fa1], 40(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fa1]"=&f"(fa1),
                      [fc0]"=&f"(fc0), [fc1]"=&f"(fc1),
                      [fel]"=&f"(fel), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9], r2 = buf[10], r3 = buf[11];
                if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r1 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r2 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r3 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0,  r0); le_st32(vd + 4,  r1);
                    le_st32(vd + 8,  r2); le_st32(vd + 12, r3);
                    return;
                }
            } else {
                ppc_stage2_le(buf + 0, c->v[n].b, 0u);
                ppc_stage2_le(buf + 4, c->v[d].b, 0u);
                double fa0, fc0, fel;
                __asm__ (
                    "lfs       %[fel], 48(%[p])\n\t"
                    "psq_l     %[fa0],  0(%[p]), 0, 0\n\t"
                    "psq_l     %[fc0], 16(%[p]), 0, 0\n\t"
                    "ps_madds0 %[fa0], %[fa0], %[fel], %[fc0]\n\t"
                    "psq_st    %[fa0], 32(%[p]), 0, 0"
                    : [fa0]"=&f"(fa0), [fc0]"=&f"(fc0), [fel]"=&f"(fel), "+m"(buf)
                    : [p]"b"(buf)
                );
                uint32_t r0 = buf[8], r1 = buf[9];
                if (__builtin_expect((r0 & 0x7FFFFFFFu) <= 0x7F800000u &&
                                     (r1 & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
                    uint8_t *vd = c->v[d].b;
                    le_st32(vd + 0, r0); le_st32(vd + 4, r1);
                    ((acnh_u32u *)vd)[2] = 0u;
                    ((acnh_u32u *)vd)[3] = 0u;
                    return;
                }
            }
        }
#else
        float el = v_getf32(&c->v[m], idx);
        float a0 = v_getf32(&c->v[n], 0), a1 = v_getf32(&c->v[n], 1);
        float r0, r1;
        if (opc == 9) { r0 = a0 * el; r1 = a1 * el; }
        else {
            r0 = __builtin_fmaf((opc != 1) ? -a0 : a0, el, v_getf32(&c->v[d], 0));
            r1 = __builtin_fmaf((opc != 1) ? -a1 : a1, el, v_getf32(&c->v[d], 1));
        }
        if (Q) {
            float a2 = v_getf32(&c->v[n], 2), a3 = v_getf32(&c->v[n], 3);
            float r2, r3;
            if (opc == 9) { r2 = a2 * el; r3 = a3 * el; }
            else {
                r2 = __builtin_fmaf((opc != 1) ? -a2 : a2, el, v_getf32(&c->v[d], 2));
                r3 = __builtin_fmaf((opc != 1) ? -a3 : a3, el, v_getf32(&c->v[d], 3));
            }
            if (__builtin_expect(r0 == r0 && r1 == r1 && r2 == r2 && r3 == r3, 1)) {
                v_putf32(&c->v[d], 0, r0); v_putf32(&c->v[d], 1, r1);
                v_putf32(&c->v[d], 2, r2); v_putf32(&c->v[d], 3, r3);
                return;
            }
        } else if (__builtin_expect(r0 == r0 && r1 == r1, 1)) {
            v_putf32(&c->v[d], 0, r0); v_putf32(&c->v[d], 1, r1);
            ((acnh_u32u *)c->v[d].b)[2] = 0u;
            ((acnh_u32u *)c->v[d].b)[3] = 0u;
            return;
        }
#endif
    }
    TAIL_CALL(v_fidx_s_slow(c, opc, u, Q, d, n, m, idx));
}

void v_fidx_d(Cpu *c, int opc, int u, int Q, int d, int n, int m, int idx) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    double el = v_getf64(&c->v[m], idx);
    for (int i = 0; i < 2; i++) {
        double a = v_getf64(&c->v[n], i);
        if (opc == 9) {
            v_put64(&r, i, fb_d(op_d(c, u ? FOP_MULX : FOP_MUL, a, el, 0.0)));
        } else {
            double acc = v_getf64(&c->v[d], i);
            if (opc != 1) a = neg_d(a);
            v_put64(&r, i, fb_d(op_d(c, FOP_MADD, acc, a, el)));
        }
    }
    c->v[d] = r;
}

void v_fcmp_s(Cpu *c, int cop, int swap, int Q, int d, int n, int m) {
    V128 r;
    memset(&r, 0, sizeof r);
    int ne = Q ? 4 : 2;
    for (int i = 0; i < ne; i++) {
        float a = v_getf32(&c->v[n], i), b = (m < 0) ? 0.0f : v_getf32(&c->v[m], i);
        if (swap) { float t = a; a = b; b = t; }
        v_put32(&r, i, fcmp_mask_s(c, cop, a, b));
    }
    c->v[d] = r;
}

void v_fcmp_d(Cpu *c, int cop, int swap, int Q, int d, int n, int m) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < 2; i++) {
        double a = v_getf64(&c->v[n], i), b = (m < 0) ? 0.0 : v_getf64(&c->v[m], i);
        if (swap) { double t = a; a = b; b = t; }
        v_put64(&r, i, fcmp_mask_d(c, cop, a, b));
    }
    c->v[d] = r;
}

void v_faux_s(Cpu *c, int op, int Q, int d, int n) {
    // Zero-swap sign-bit fast path on canonical-LE V128 (bytes 3, 7, 11, 15 hold IEEE f32 sign bit 0x80)
    if (op == VFAUX_ABS || op == VFAUX_NEG) {
        V128 r = c->v[n];
        if (!Q) memset(r.b + 8, 0, 8);
        int nb = Q ? 16 : 8;
        if (op == VFAUX_ABS) {
            for (int i = 3; i < nb; i += 4) r.b[i] &= 0x7Fu;
        } else {
            for (int i = 3; i < nb; i += 4) r.b[i] ^= 0x80u;
        }
        c->v[d] = r;
        return;
    }
    V128 r;
    memset(&r, 0, sizeof r);
    int ne = Q ? 4 : 2;
    for (int i = 0; i < ne; i++) {
        uint32_t u = v_get32(&c->v[n], i);
        if (op == VFAUX_RECPE)  v_put32(&r, i, fb_s(recpe_s(c, fv_s(u))));
        else                    v_put32(&r, i, fb_s(rsqrte_s(c, fv_s(u))));
    }
    c->v[d] = r;
}

void v_faux_d(Cpu *c, int op, int Q, int d, int n) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < 2; i++) {
        uint64_t u = v_get64(&c->v[n], i);
        if (op == VFAUX_ABS)         v_put64(&r, i, u & ~0x8000000000000000ull);
        else if (op == VFAUX_NEG)    v_put64(&r, i, u ^ 0x8000000000000000ull);
        else if (op == VFAUX_RECPE)  v_put64(&r, i, fb_d(recpe_d(c, fv_d(u))));
        else                         v_put64(&r, i, fb_d(rsqrte_d(c, fv_d(u))));
    }
    c->v[d] = r;
}

void v_frint_s(Cpu *c, int rm, int Q, int d, int n) {
    V128 r;
    memset(&r, 0, sizeof r);
    int ne = Q ? 4 : 2;
    for (int i = 0; i < ne; i++) v_put32(&r, i, fb_s(frint_s(c, v_getf32(&c->v[n], i), rm)));
    c->v[d] = r;
}

void v_frint_d(Cpu *c, int rm, int Q, int d, int n) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < 2; i++) v_put64(&r, i, fb_d(frint_d(c, v_getf64(&c->v[n], i), rm)));
    c->v[d] = r;
}

void v_ftoint_s(Cpu *c, int rm, int fbits, int uns, int Q, int d, int n) {
    V128 r;
    memset(&r, 0, sizeof r);
    int ne = Q ? 4 : 2;
    for (int i = 0; i < ne; i++) v_put32(&r, i, (uint32_t)toint_s(c, v_getf32(&c->v[n], i), rm, fbits, 32, uns));
    c->v[d] = r;
}

void v_ftoint_d(Cpu *c, int rm, int fbits, int uns, int Q, int d, int n) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < 2; i++) v_put64(&r, i, toint_d(c, v_getf64(&c->v[n], i), rm, fbits, 64, uns));
    c->v[d] = r;
}

void v_ffromint_s(Cpu *c, int fbits, int uns, int Q, int d, int n) {
    V128 r;
    memset(&r, 0, sizeof r);
    int ne = Q ? 4 : 2;
    for (int i = 0; i < ne; i++) v_put32(&r, i, fb_s(fromint_s(c, v_get32(&c->v[n], i), 32, uns, fbits)));
    c->v[d] = r;
}

void v_ffromint_d(Cpu *c, int fbits, int uns, int Q, int d, int n) {
    (void)Q;
    V128 r;
    memset(&r, 0, sizeof r);
    for (int i = 0; i < 2; i++) v_put64(&r, i, fb_d(fromint_d(c, v_get64(&c->v[n], i), 64, uns, fbits)));
    c->v[d] = r;
}

void sv_fred_s(Cpu *c, int op, int d, int n) {
    float p0 = op_s(c, op, v_getf32(&c->v[n], 0), v_getf32(&c->v[n], 1), 0.0f);
    float p1 = op_s(c, op, v_getf32(&c->v[n], 2), v_getf32(&c->v[n], 3), 0.0f);
    v_set32(&c->v[d], fb_s(op_s(c, op, p0, p1, 0.0f)));
}

void sv_fcvtl(Cpu *c, int sz, int part, int d, int n) {
    V128 r;
    memset(&r, 0, sizeof r);
    if (sz == 0) {
        for (int i = 0; i < 4; i++) v_put32(&r, i, fb_s(simd_h2s(c, v_get16(&c->v[n], 4 * part + i))));
    } else {
        for (int i = 0; i < 2; i++) v_put64(&r, i, fb_d(simd_s2d(c, v_getf32(&c->v[n], 2 * part + i))));
    }
    c->v[d] = r;
}

void sv_fcvtn(Cpu *c, int sz, int part, int odd, int d, int n) {
    V128 r;
    memset(&r, 0, sizeof r);
    if (part) memcpy(r.b, c->v[d].b, 8);
    if (sz == 0) {
        for (int i = 0; i < 4; i++) v_put16(&r, 4 * part + i, simd_s2h(c, v_getf32(&c->v[n], i)));
    } else {
        for (int i = 0; i < 2; i++) {
            double x = v_getf64(&c->v[n], i);
            v_put32(&r, 2 * part + i, fb_s(odd ? simd_d2s_odd(c, x) : simd_d2s(c, x)));
        }
    }
    c->v[d] = r;
}

// ============================================================================
// Integer Lane Helpers (canonical-LE V128, zero __int128)
// ============================================================================

static inline uint64_t lmask(int sz) { return sz == 3 ? ~0ull : ((1ull << (8 << sz)) - 1ull); }
static inline int64_t  lsx(uint64_t v, int sz) { int s = 64 - (8 << sz); return (int64_t)(v << s) >> s; }

static inline uint64_t lget(const V128 *v, int sz, int i) {
    switch (sz) {
    case 0: return v_get8(v, i);
    case 1: return v_get16(v, i);
    case 2: return v_get32(v, i);
    default: return v_get64(v, i);
    }
}

static inline void lset(V128 *v, int sz, int i, uint64_t x) {
    switch (sz) {
    case 0: v_put8(v, i, (uint8_t)x); break;
    case 1: v_put16(v, i, (uint16_t)x); break;
    case 2: v_put32(v, i, (uint32_t)x); break;
    default: v_put64(v, i, x); break;
    }
}

static uint64_t sat_s128(U128 v, int sz) {
    int es = 8 << sz;
    U128 hi = (sz == 3) ? (U128){0x7fffffffffffffffull, 0ull} : (U128){(1ull << (es - 1)) - 1ull, 0ull};
    U128 lo = (sz == 3) ? (U128){0x8000000000000000ull, ~0ull} : u128_s64(-(int64_t)(1ull << (es - 1)));
    if (u128_cmp_s(v, hi) > 0) return hi.lo & lmask(sz);
    if (u128_cmp_s(v, lo) < 0) return lo.lo & lmask(sz);
    return v.lo & lmask(sz);
}

static uint64_t sat_us128(U128 v, int sz) {
    if ((int64_t)v.hi < 0) return 0ull;
    uint64_t m = lmask(sz);
    if (v.hi != 0ull || v.lo > m) return m;
    return v.lo;
}

static uint64_t sat_uu128(U128 v, int sz) {
    uint64_t m = lmask(sz);
    if (v.hi != 0ull || v.lo > m) return m;
    return v.lo;
}

static U128 lshr_s128(int64_t v, int s, int rnd) {
    if (s > 100) s = 100;
    U128 x = u128_s64(v);
    if (s <= 0) return x;
    if (rnd) x = u128_add(x, u128_shl(u128_u64(1ull), s - 1));
    return u128_ashr(x, s);
}

static U128 lshr_u128(uint64_t v, int s, int rnd) {
    if (s > 100) s = 100;
    U128 x = u128_u64(v);
    if (s <= 0) return x;
    if (rnd) x = u128_add(x, u128_shl(u128_u64(1ull), s - 1));
    return u128_lshr(x, s);
}

static uint64_t pmul64(uint64_t a, uint64_t b, uint64_t *hi) {
    uint64_t lo = 0ull, h = 0ull;
    for (int i = 0; i < 64; i++) {
        if ((b >> i) & 1ull) {
            lo ^= a << i;
            if (i) h ^= a >> (64 - i);
        }
    }
    if (hi) *hi = h;
    return lo;
}

static inline uint8_t rbit8(uint8_t x) {
    x = (uint8_t)(((x >> 1) & 0x55u) | ((x & 0x55u) << 1));
    x = (uint8_t)(((x >> 2) & 0x33u) | ((x & 0x33u) << 2));
    return (uint8_t)((x >> 4) | (x << 4));
}

static uint64_t lop(int op, int sz, uint64_t a, uint64_t b, uint64_t d) {
    int u = op >> 8, es = 8 << sz;
    op &= 255;
    int64_t sa = lsx(a, sz), sb = lsx(b, sz);
    U128 xa = u ? u128_u64(a) : u128_s64(sa);
    U128 xb = u ? u128_u64(b) : u128_s64(sb);
    int sh = (int)(int8_t)b;
    switch (op) {
    case LOP_SQADD: return sat_s128(u128_add(u128_s64(sa), u128_s64(sb)), sz);
    case LOP_UQADD: return sat_uu128(u128_add(u128_u64(a), u128_u64(b)), sz);
    case LOP_SQSUB: return sat_s128(u128_sub(u128_s64(sa), u128_s64(sb)), sz);
    case LOP_UQSUB: return sat_us128(u128_sub(u128_u64(a), u128_u64(b)), sz);
    case LOP_SUQADD: return sat_s128(u128_add(u128_s64(lsx(d, sz)), u128_u64(a)), sz);
    case LOP_USQADD: return sat_us128(u128_add(u128_u64(d), u128_s64(sa)), sz);
    case LOP_SHL: case LOP_RSHL: case LOP_QSHL: case LOP_QRSHL: {
        int sat = (op == LOP_QSHL || op == LOP_QRSHL);
        int rnd = (op == LOP_RSHL || op == LOP_QRSHL);
        if (sh >= 0) {
            if (sat) {
                int s = sh > 64 ? 64 : sh;
                return u ? sat_uu128(u128_shl(u128_u64(a), s), sz)
                         : sat_s128(u128_shl(u128_s64(sa), s), sz);
            }
            return sh >= es ? 0ull : (a << sh);
        }
        return u ? lshr_u128(a, -sh, rnd).lo : lshr_s128(sa, -sh, rnd).lo;
    }
    case LOP_SHLI: return a << b;
    case LOP_QSHLI: return u ? sat_uu128(u128_shl(u128_u64(a), (int)b), sz)
                             : sat_s128(u128_shl(u128_s64(sa), (int)b), sz);
    case LOP_QSHLUI: return sat_us128(u128_shl(u128_s64(sa), (int)b), sz);
    case LOP_SHRI:  return u ? lshr_u128(a, (int)b, 0).lo : lshr_s128(sa, (int)b, 0).lo;
    case LOP_RSHRI: return u ? lshr_u128(a, (int)b, 1).lo : lshr_s128(sa, (int)b, 1).lo;
    case LOP_SRAI:  return d + (u ? lshr_u128(a, (int)b, 0).lo : lshr_s128(sa, (int)b, 0).lo);
    case LOP_RSRAI: return d + (u ? lshr_u128(a, (int)b, 1).lo : lshr_s128(sa, (int)b, 1).lo);
    case LOP_SRI: {
        uint64_t m = ((int)b >= es) ? 0ull : (lmask(sz) >> b);
        return (d & ~m) | (((int)b >= es) ? 0ull : (a >> b));
    }
    case LOP_SLI: {
        uint64_t m = (lmask(sz) << b) & lmask(sz);
        return (d & ~m) | ((a << b) & m);
    }
    case LOP_SQDMULH: {
        U128 p = u128_shl(u128_mul_s64(sa, sb), 1);
        return sat_s128(u128_ashr(p, es), sz);
    }
    case LOP_SQRDMULH: {
        U128 p = u128_shl(u128_mul_s64(sa, sb), 1);
        p = u128_add(p, u128_shl(u128_u64(1ull), es - 1));
        return sat_s128(u128_ashr(p, es), sz);
    }
    case LOP_PMUL: return pmul64(a, b, NULL);
    case LOP_SQABS: return sat_s128(sa < 0 ? u128_neg(u128_s64(sa)) : u128_s64(sa), sz);
    case LOP_SQNEG: return sat_s128(u128_neg(u128_s64(sa)), sz);
    case LOP_ABS:   return sa < 0 ? (uint64_t)(-u128_s64(sa).lo) : (uint64_t)sa;
    case LOP_NEG:   return 0ull - a;
    case LOP_CLS: {
        uint64_t x = (uint64_t)(sa ^ (sa >> 1)) & lmask(sz);
        return (x ? (uint64_t)__builtin_clzll(x << (64 - es)) : (uint64_t)es) - 1ull;
    }
    case LOP_CLZ: return a ? (uint64_t)__builtin_clzll(a << (64 - es)) : (uint64_t)es;
    case LOP_CNT: return (uint64_t)__builtin_popcountll(a);
    case LOP_RBIT: return (uint64_t)rbit8((uint8_t)a);
    case LOP_URECPE:
        return (a >> 31) ? ((uint64_t)(256u | simd_recip_tab[(a >> 23) & 255u]) << 23) : 0xffffffffull;
    case LOP_URSQRTE:
        return (a >> 30) ? ((uint64_t)(256u | simd_rsqrt_tab[((a >> 23) & 511u) - 128u]) << 23) : 0xffffffffull;
    case LOP_HADD:  return u128_ashr(u128_add(xa, xb), 1).lo;
    case LOP_RHADD: return u128_ashr(u128_add(u128_add(xa, xb), u128_u64(1ull)), 1).lo;
    case LOP_HSUB:  return u128_ashr(u128_sub(xa, xb), 1).lo;
    case LOP_ABD:   return (u128_cmp_s(xa, xb) > 0 ? u128_sub(xa, xb) : u128_sub(xb, xa)).lo;
    case LOP_ABA:   return d + (u128_cmp_s(xa, xb) > 0 ? u128_sub(xa, xb) : u128_sub(xb, xa)).lo;
    case LOP_ADDL:  return u128_add(xa, xb).lo;
    case LOP_SUBL:  return u128_sub(xa, xb).lo;
    case LOP_ABDL:  return (u128_cmp_s(xa, xb) > 0 ? u128_sub(xa, xb) : u128_sub(xb, xa)).lo;
    case LOP_ABAL:  return d + (u128_cmp_s(xa, xb) > 0 ? u128_sub(xa, xb) : u128_sub(xb, xa)).lo;
    case LOP_MLAL:  return d + (u ? u128_mul_u64(a, b).lo : u128_mul_s64(sa, sb).lo);
    case LOP_MLSL:  return d - (u ? u128_mul_u64(a, b).lo : u128_mul_s64(sa, sb).lo);
    case LOP_MULL:  return u ? u128_mul_u64(a, b).lo : u128_mul_s64(sa, sb).lo;
    case LOP_ADDW:  return a + xb.lo;
    case LOP_SUBW:  return a - xb.lo;
    case LOP_SQDMULL:
        return sat_s128(u128_shl(u128_mul_s64(sa, sb), 1), sz + 1);
    case LOP_SQDMLAL: {
        uint64_t prod = sat_s128(u128_shl(u128_mul_s64(sa, sb), 1), sz + 1);
        return sat_s128(u128_add(u128_s64(lsx(d, sz + 1)), u128_s64(lsx(prod, sz + 1))), sz + 1);
    }
    case LOP_SQDMLSL: {
        uint64_t prod = sat_s128(u128_shl(u128_mul_s64(sa, sb), 1), sz + 1);
        return sat_s128(u128_sub(u128_s64(lsx(d, sz + 1)), u128_s64(lsx(prod, sz + 1))), sz + 1);
    }
    case LOP_PMULL: return pmul64(a, b, NULL);
    case LOP_SHLL:  return a << es;
    case LOP_XTN:   return a;
    case LOP_SQXTN: return sat_s128(u128_s64(lsx(a, sz + 1)), sz);
    case LOP_UQXTN: return sat_uu128(u128_u64(a), sz);
    case LOP_SQXTUN: return sat_us128(u128_s64(lsx(a, sz + 1)), sz);
    case LOP_SHRN:  return a >> b;
    case LOP_RSHRN: return lshr_u128(a, (int)b, 1).lo;
    case LOP_QSHRN: case LOP_QRSHRN: {
        int rnd = (op == LOP_QRSHRN);
        return u ? sat_uu128(lshr_u128(a, (int)b, rnd), sz)
                 : sat_s128(lshr_s128(lsx(a, sz + 1), (int)b, rnd), sz);
    }
    case LOP_QSHRUN:  return sat_us128(lshr_s128(lsx(a, sz + 1), (int)b, 0), sz);
    case LOP_QRSHRUN: return sat_us128(lshr_s128(lsx(a, sz + 1), (int)b, 1), sz);
    case LOP_ADDHN:   return (a + b) >> es;
    case LOP_RADDHN:  return (a + b + (1ull << (es - 1))) >> es;
    case LOP_SUBHN:   return (a - b) >> es;
    case LOP_RSUBHN:  return (a - b + (1ull << (es - 1))) >> es;
    case LOP_SHLLI:   return xa.lo << b;
    default: return 0ull;
    }
}

void sl_gen(Cpu *c, int op, int sz, int ne, int d, int szd, int offd, int keep,
            int n, int szn, int offn, int m, int szm, int offm, int bidx, uint64_t bimm) {
    V128 a = c->v[n], b, o = c->v[d], r;
    if (m >= 0) b = c->v[m]; else memset(&b, 0, sizeof b);
    if (keep) r = o; else memset(&r, 0, sizeof r);
    for (int i = 0; i < ne; i++) {
        uint64_t y = (m < 0) ? bimm : lget(&b, szm, bidx >= 0 ? bidx : offm + i);
        lset(&r, szd, offd + i, lop(op, sz, lget(&a, szn, offn + i), y, lget(&o, szd, offd + i)));
    }
    c->v[d] = r;
}

void sl_addlp(Cpu *c, int u, int acc, int Q, int sz, int d, int n) {
    V128 a = c->v[n], o = c->v[d], r;
    memset(&r, 0, sizeof r);
    int ne = (4 << Q) >> sz;
    for (int i = 0; i < ne; i++) {
        uint64_t x = lget(&a, sz, 2 * i), y = lget(&a, sz, 2 * i + 1);
        uint64_t s = u ? (x + y) : (uint64_t)(lsx(x, sz) + lsx(y, sz));
        lset(&r, sz + 1, i, s + (acc ? lget(&o, sz + 1, i) : 0ull));
    }
    c->v[d] = r;
}

void sl_across(Cpu *c, int op, int u, int Q, int sz, int d, int n) {
    V128 a = c->v[n];
    int ne = (8 << Q) >> sz;
    int64_t acc = u ? (int64_t)lget(&a, sz, 0) : lsx(lget(&a, sz, 0), sz);
    for (int i = 1; i < ne; i++) {
        int64_t x = u ? (int64_t)lget(&a, sz, i) : lsx(lget(&a, sz, i), sz);
        if (op <= 1) acc += x;
        else if (op == 2) acc = u ? ((uint64_t)x > (uint64_t)acc ? x : acc) : (x > acc ? x : acc);
        else acc = u ? ((uint64_t)x < (uint64_t)acc ? x : acc) : (x < acc ? x : acc);
    }
    v_set64(&c->v[d], (uint64_t)acc & lmask(op == 1 ? sz + 1 : sz));
}

void sl_pmull64(Cpu *c, int part, int d, int n, int m) {
    uint64_t hi = 0ull;
    uint64_t lo = pmul64(v_get64(&c->v[n], part), v_get64(&c->v[m], part), &hi);
    v_set128(&c->v[d], lo, hi);
}

// ============================================================================
// Vector Integer / Bitwise / Copy / Permute / Shift Entry Points
// ============================================================================

void v_bin(Cpu *c, int op, int Q, int sz, int d, int n, int m) {
    V128 a = c->v[n], b = c->v[m], o = c->v[d], r;
    memset(&r, 0, sizeof r);
    // Bitwise ops work on 64-bit chunks directly (Q=0: 1 chunk, Q=1: 2 chunks)
    if (op >= VOP_AND && op <= VOP_BIF) {
        int nc = Q ? 2 : 1;
        for (int i = 0; i < nc; i++) {
            uint64_t x = v_get64(&a, i), y = v_get64(&b, i), z = v_get64(&o, i), res = 0ull;
            switch (op) {
            case VOP_AND: res = x & y; break;
            case VOP_BIC: res = x & ~y; break;
            case VOP_ORR: res = x | y; break;
            case VOP_ORN: res = x | ~y; break;
            case VOP_EOR: res = x ^ y; break;
            case VOP_BSL: res = (z & x) | (~z & y); break;
            case VOP_BIT: res = (z & ~y) | (x & y); break;
            case VOP_BIF: res = (z & y) | (x & ~y); break;
            default: break;
            }
            v_put64(&r, i, res);
        }
        c->v[d] = r;
        return;
    }

    int ne = (8 << Q) >> sz;
    uint64_t mask = lmask(sz);

    // Pairwise ops
    if (op >= VOP_ADDP && op <= VOP_UMINP) {
        uint64_t src[32];
        for (int i = 0; i < ne; i++) src[i] = lget(&a, sz, i);
        for (int i = 0; i < ne; i++) src[ne + i] = lget(&b, sz, i);
        for (int i = 0; i < ne; i++) {
            uint64_t x = src[2 * i], y = src[2 * i + 1], res = 0ull;
            int64_t sx = lsx(x, sz), sy = lsx(y, sz);
            switch (op) {
            case VOP_ADDP:  res = x + y; break;
            case VOP_SMAXP: res = sx > sy ? x : y; break;
            case VOP_UMAXP: res = x > y ? x : y; break;
            case VOP_SMINP: res = sx < sy ? x : y; break;
            case VOP_UMINP: res = x < y ? x : y; break;
            default: break;
            }
            lset(&r, sz, i, res);
        }
        c->v[d] = r;
        return;
    }

    for (int i = 0; i < ne; i++) {
        uint64_t x = lget(&a, sz, i), y = lget(&b, sz, i), z = lget(&o, sz, i), res = 0ull;
        int64_t sx = lsx(x, sz), sy = lsx(y, sz);
        switch (op) {
        case VOP_ADD:    res = x + y; break;
        case VOP_SUB:    res = x - y; break;
        case VOP_MUL:    res = x * y; break;
        case VOP_MLA:    res = z + x * y; break;
        case VOP_MLS:    res = z - x * y; break;
        case VOP_SQADD:  res = sat_s128(u128_add(u128_s64(sx), u128_s64(sy)), sz); break;
        case VOP_UQADD:  res = sat_uu128(u128_add(u128_u64(x), u128_u64(y)), sz); break;
        case VOP_SQSUB:  res = sat_s128(u128_sub(u128_s64(sx), u128_s64(sy)), sz); break;
        case VOP_UQSUB:  res = sat_us128(u128_sub(u128_u64(x), u128_u64(y)), sz); break;
        case VOP_CMGT_S: res = (sx > sy) ? mask : 0ull; break;
        case VOP_CMGT_U: res = (x > y)   ? mask : 0ull; break;
        case VOP_CMGE_S: res = (sx >= sy) ? mask : 0ull; break;
        case VOP_CMGE_U: res = (x >= y)   ? mask : 0ull; break;
        case VOP_CMEQ:   res = (x == y)  ? mask : 0ull; break;
        case VOP_CMTST:  res = ((x & y) != 0ull) ? mask : 0ull; break;
        case VOP_SMAX:   res = (sx > sy) ? x : y; break;
        case VOP_UMAX:   res = (x > y)   ? x : y; break;
        case VOP_SMIN:   res = (sx < sy) ? x : y; break;
        case VOP_UMIN:   res = (x < y)   ? x : y; break;
        case VOP_SABD:   res = (uint64_t)(sx > sy ? (sx - sy) : (sy - sx)); break;
        case VOP_UABD:   res = (x > y) ? (x - y) : (y - x); break;
        case VOP_SABA:   res = z + (uint64_t)(sx > sy ? (sx - sy) : (sy - sx)); break;
        case VOP_UABA:   res = z + ((x > y) ? (x - y) : (y - x)); break;
        default: break;
        }
        lset(&r, sz, i, res);
    }
    c->v[d] = r;
}

void v_un(Cpu *c, int op, int Q, int sz, int d, int n) {
    V128 a = c->v[n], r;
    memset(&r, 0, sizeof r);
    if (op == VUN_NOT) {
        int nc = Q ? 2 : 1;
        for (int i = 0; i < nc; i++) v_put64(&r, i, ~v_get64(&a, i));
        c->v[d] = r;
        return;
    }
    if (op == VUN_REV64 || op == VUN_REV32 || op == VUN_REV16) {
        int gsz = (op == VUN_REV64) ? 3 : (op == VUN_REV32) ? 2 : 1;
        int es = 1 << sz, gb = 1 << gsz, nb = 8 << Q;
        for (int i = 0; i < nb; i++) {
            int g = (i / gb) * gb, o = i % gb;
            int e = o / es, b = o % es;
            r.b[i] = a.b[g + (gb / es - 1 - e) * es + b];
        }
        c->v[d] = r;
        return;
    }
    int ne = (8 << Q) >> sz;
    uint64_t mask = lmask(sz);
    for (int i = 0; i < ne; i++) {
        uint64_t x = lget(&a, sz, i), res = 0ull;
        int64_t sx = lsx(x, sz);
        switch (op) {
        case VUN_NEG:   res = 0ull - x; break;
        case VUN_ABS:   res = sx < 0 ? (0ull - x) : x; break;
        case VUN_CMGT0: res = (sx > 0)  ? mask : 0ull; break;
        case VUN_CMGE0: res = (sx >= 0) ? mask : 0ull; break;
        case VUN_CMEQ0: res = (sx == 0) ? mask : 0ull; break;
        case VUN_CMLE0: res = (sx <= 0) ? mask : 0ull; break;
        case VUN_CMLT0: res = (sx < 0)  ? mask : 0ull; break;
        default: break;
        }
        lset(&r, sz, i, res);
    }
    c->v[d] = r;
}

void v_s3same64(Cpu *c, int op, int d, int n, int m) {
    uint64_t a = v_get64(&c->v[n], 0), b = v_get64(&c->v[m], 0), res = 0ull;
    int64_t sa = (int64_t)a, sb = (int64_t)b;
    switch (op) {
    case VOP_ADD:    res = a + b; break;
    case VOP_SUB:    res = a - b; break;
    case VOP_CMGT_S: res = (sa > sb)  ? ~0ull : 0ull; break;
    case VOP_CMGT_U: res = (a > b)    ? ~0ull : 0ull; break;
    case VOP_CMGE_S: res = (sa >= sb) ? ~0ull : 0ull; break;
    case VOP_CMGE_U: res = (a >= b)   ? ~0ull : 0ull; break;
    case VOP_CMEQ:   res = (a == b)   ? ~0ull : 0ull; break;
    case VOP_CMTST:  res = (a & b)    ? ~0ull : 0ull; break;
    default: break;
    }
    v_set64(&c->v[d], res);
}

void v_sun64(Cpu *c, int op, int d, int n) {
    uint64_t a = v_get64(&c->v[n], 0), res = 0ull;
    int64_t sa = (int64_t)a;
    switch (op) {
    case VUN_NEG:         res = 0ull - a; break;
    case VUN_ABS:         res = (sa < 0)  ? (0ull - a) : a; break;
    case VUN_CMGT0:       res = (sa > 0)  ? ~0ull : 0ull; break;
    case VUN_CMGE0:       res = (sa >= 0) ? ~0ull : 0ull; break;
    case VUN_CMEQ0:       res = (sa == 0) ? ~0ull : 0ull; break;
    case VUN_CMLE0:       res = (sa <= 0) ? ~0ull : 0ull; break;
    case VUN_CMLT0:       res = (sa < 0)  ? ~0ull : 0ull; break;
    case VUN_ADDP_SCALAR: res = a + v_get64(&c->v[n], 1); break;
    default: break;
    }
    v_set64(&c->v[d], res);
}

void v_copy_scalar_dup(Cpu *c, int sz, int d, int n, int idx) {
    uint64_t x = lget(&c->v[n], sz, idx);
    v_set64(&c->v[d], x);
}

void v_copy_dup_elem(Cpu *c, int Q, int sz, int d, int n, int idx) {
    uint64_t x = lget(&c->v[n], sz, idx);
    V128 r;
    memset(&r, 0, sizeof r);
    int ne = (8 << Q) >> sz;
    for (int i = 0; i < ne; i++) lset(&r, sz, i, x);
    c->v[d] = r;
}

void v_copy_dup_gen(Cpu *c, int Q, int sz, int d, uint64_t val) {
    V128 r;
    memset(&r, 0, sizeof r);
    int ne = (8 << Q) >> sz;
    for (int i = 0; i < ne; i++) lset(&r, sz, i, val);
    c->v[d] = r;
}

void v_copy_ins_elem(Cpu *c, int sz, int d, int idx, int n, int idx2) {
    uint64_t x = lget(&c->v[n], sz, idx2);
    lset(&c->v[d], sz, idx, x);
}

void v_copy_ins_gen(Cpu *c, int sz, int d, int idx, uint64_t val) {
    lset(&c->v[d], sz, idx, val);
}

ACNH_HOT void v_permute(Cpu *c, int kind, int part, int Q, int sz, int d, int n, int m) {
    // Zero-swap fast path for 32-bit lanes (ZIP1/ZIP2, UZP1/UZP2, TRN1/TRN2 — hot in 3D matrix transpose & vec4 swizzles)
    if (__builtin_expect(sz == 2, 1)) {
        const acnh_u32u *a = (const acnh_u32u *)c->v[n].b;
        const acnh_u32u *b = (const acnh_u32u *)c->v[m].b;
        uint32_t r0, r1, r2 = 0u, r3 = 0u;
        if (kind == 3) { // ZIP
            if (Q) {
                int base = part << 1;
                r0 = a[base];     r1 = b[base];
                r2 = a[base + 1]; r3 = b[base + 1];
            } else {
                r0 = a[part]; r1 = b[part];
            }
        } else if (kind == 1) { // UZP
            if (Q) {
                r0 = a[part]; r1 = a[2 + part];
                r2 = b[part]; r3 = b[2 + part];
            } else {
                r0 = a[part]; r1 = b[part];
            }
        } else { // TRN
            r0 = a[part]; r1 = b[part];
            if (Q) {
                r2 = a[2 + part]; r3 = b[2 + part];
            }
        }
        acnh_u32u *dst = (acnh_u32u *)c->v[d].b;
        dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
        return;
    }
    V128 a = c->v[n], b = c->v[m], r;
    memset(&r, 0, sizeof r);
    int ne = (8 << Q) >> sz;
    for (int i = 0; i < ne; i++) {
        uint64_t v = 0ull;
        if (kind == 1) { // UZP
            int j = 2 * i + part;
            v = (j < ne) ? lget(&a, sz, j) : lget(&b, sz, j - ne);
        } else if (kind == 2) { // TRN
            int p = i & ~1;
            v = !(i & 1) ? lget(&a, sz, p + part) : lget(&b, sz, p + part);
        } else { // ZIP
            int base = (part * ne) / 2;
            v = !(i & 1) ? lget(&a, sz, base + i / 2) : lget(&b, sz, base + i / 2);
        }
        lset(&r, sz, i, v);
    }
    c->v[d] = r;
}

void v_ext(Cpu *c, int Q, int imm4, int d, int n, int m) {
    V128 a = c->v[n], b = c->v[m], r;
    memset(&r, 0, sizeof r);
    int nb = 8 << Q;
    for (int i = 0; i < nb; i++) {
        int k = imm4 + i;
        r.b[i] = (k < nb) ? a.b[k] : b.b[k - nb];
    }
    c->v[d] = r;
}

void v_modimm(Cpu *c, int mode, int Q, int d, uint64_t imm) {
    if (mode == 0) {
        if (Q) v_set128(&c->v[d], imm, imm);
        else   v_set64(&c->v[d], imm);
    } else if (mode == 1) {
        uint64_t lo = v_get64(&c->v[d], 0) | imm;
        uint64_t hi = Q ? (v_get64(&c->v[d], 1) | imm) : 0ull;
        v_set128(&c->v[d], lo, hi);
    } else {
        uint64_t lo = v_get64(&c->v[d], 0) & ~imm;
        uint64_t hi = Q ? (v_get64(&c->v[d], 1) & ~imm) : 0ull;
        v_set128(&c->v[d], lo, hi);
    }
}

void v_shift_imm_simple(Cpu *c, int op, int Q, int sz, int d, int n, int amt) {
    V128 a = c->v[n], o = c->v[d], r;
    memset(&r, 0, sizeof r);
    int scalar = (Q == 2);
    int ne = scalar ? 1 : ((8 << Q) >> sz);
    int es = 8 << sz;
    for (int i = 0; i < ne; i++) {
        uint64_t x = lget(&a, sz, i), res = 0ull;
        if (op == 0 || op == 2) { // SSHR / SSRA
            int64_t sx = lsx(x, sz);
            int s = amt >= es ? (es - 1) : amt;
            res = (uint64_t)(sx >> s);
            if (op == 2) res += lget(&o, sz, i);
        } else if (op == 1 || op == 3) { // USHR / USRA
            res = (amt >= es) ? 0ull : (x >> amt);
            if (op == 3) res += lget(&o, sz, i);
        } else { // SHL
            res = x << amt;
        }
        lset(&r, sz, i, res);
    }
    c->v[d] = r;
}

void v_mul_idx(Cpu *c, int op, int Q, int sz, int d, int n, int m, int idx) {
    V128 a = c->v[n], o = c->v[d], r;
    memset(&r, 0, sizeof r);
    uint64_t el = lget(&c->v[m], sz, idx);
    int ne = (8 << Q) >> sz;
    for (int i = 0; i < ne; i++) {
        uint64_t p = lget(&a, sz, i) * el;
        uint64_t res = (op == 0) ? p : (op == 1) ? (lget(&o, sz, i) + p) : (lget(&o, sz, i) - p);
        lset(&r, sz, i, res);
    }
    c->v[d] = r;
}

void sv_tbl(Cpu *c, int Q, int len, int tbx, int d, int n, int m) {
    uint8_t tab[64];
    for (int i = 0; i <= len; i++) memcpy(tab + 16 * i, c->v[(n + i) & 31].b, 16);
    V128 idx = c->v[m], o = c->v[d], r;
    memset(&r, 0, sizeof r);
    unsigned limit = 16u * (unsigned)(len + 1);
    int nb = 8 << Q;
    for (int i = 0; i < nb; i++) {
        unsigned k = idx.b[i];
        r.b[i] = (k < limit) ? tab[k] : (tbx ? o.b[i] : 0u);
    }
    c->v[d] = r;
}

// ============================================================================
// CRC32 / CRC32C & Crypto (AES, SHA1, SHA256) — 100% endian-safe
// ============================================================================

static uint32_t simd_crc_common(const uint32_t *t, uint32_t acc, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; i++)
        acc = t[(acc ^ (uint8_t)(v >> (8 * i))) & 0xffu] ^ (acc >> 8);
    return acc;
}

uint32_t simd_crc32(uint32_t acc, uint64_t v, int bytes) {
    return simd_crc_common(simd_crc32_tab, acc, v, bytes);
}

uint32_t simd_crc32c(uint32_t acc, uint64_t v, int bytes) {
    return simd_crc_common(simd_crc32c_tab, acc, v, bytes);
}

static inline uint8_t aes_xt(uint8_t x) { return (uint8_t)((x << 1) ^ ((x >> 7) * 0x1bu)); }

static inline uint8_t aes_mul(uint8_t x, int k) {
    uint8_t x2 = aes_xt(x), x4 = aes_xt(x2), x8 = aes_xt(x4);
    return (uint8_t)(x8 ^ ((k & 4) ? x4 : 0u) ^ ((k & 2) ? x2 : 0u) ^ ((k & 1) ? x : 0u));
}

void sv_aes(Cpu *c, int op, int d, int n) {
    uint8_t s[16], r[16];
    if (op < 2) {
        for (int i = 0; i < 16; i++) s[i] = (uint8_t)(c->v[d].b[i] ^ c->v[n].b[i]);
    } else {
        memcpy(s, c->v[n].b, 16);
    }
    if (op == 0) {
        for (int i = 0; i < 16; i++) r[i] = simd_aes_sbox[s[(i + 4 * (i & 3)) & 15]];
    } else if (op == 1) {
        for (int i = 0; i < 16; i++) r[i] = simd_aes_isbox[s[(i - 4 * (i & 3)) & 15]];
    } else {
        for (int col = 0; col < 4; col++) {
            uint8_t *a = s + 4 * col, *o = r + 4 * col;
            for (int i = 0; i < 4; i++) {
                uint8_t a0 = a[i], a1 = a[(i + 1) & 3], a2 = a[(i + 2) & 3], a3 = a[(i + 3) & 3];
                o[i] = (op == 2) ? (uint8_t)(aes_xt(a0) ^ aes_xt(a1) ^ a1 ^ a2 ^ a3)
                                 : (uint8_t)(aes_mul(a0, 14) ^ aes_mul(a1, 11) ^ aes_mul(a2, 13) ^ aes_mul(a3, 9));
            }
        }
    }
    memcpy(c->v[d].b, r, 16);
}

static inline uint32_t rol32_(uint32_t x, int s) { return (x << s) | (x >> (32 - s)); }
static inline uint32_t ror32_(uint32_t x, int s) { return (x >> s) | (x << (32 - s)); }

void sv_sha1hash(Cpu *c, int op, int d, int n, int m) {
    uint32_t x[4], w[4], y = v_get32(&c->v[n], 0);
    for (int i = 0; i < 4; i++) {
        x[i] = v_get32(&c->v[d], i);
        w[i] = v_get32(&c->v[m], i);
    }
    for (int e = 0; e < 4; e++) {
        uint32_t t = (op == 0) ? (((x[2] ^ x[3]) & x[1]) ^ x[3])
                   : (op == 1) ? (x[1] ^ x[2] ^ x[3])
                               : ((x[1] & x[2]) | ((x[1] | x[2]) & x[3]));
        y = y + rol32_(x[0], 5) + t + w[e];
        x[1] = rol32_(x[1], 30);
        uint32_t top = x[3];
        x[3] = x[2]; x[2] = x[1]; x[1] = x[0]; x[0] = y; y = top;
    }
    for (int i = 0; i < 4; i++) v_put32(&c->v[d], i, x[i]);
}

void sv_sha256hash(Cpu *c, int part1, int d, int n, int m) {
    uint32_t x[4], y[4], w[4];
    for (int i = 0; i < 4; i++) {
        uint32_t vd = v_get32(&c->v[d], i), vn = v_get32(&c->v[n], i);
        if (part1) { x[i] = vd; y[i] = vn; }
        else       { y[i] = vd; x[i] = vn; }
        w[i] = v_get32(&c->v[m], i);
    }
    for (int e = 0; e < 4; e++) {
        uint32_t chs = ((y[1] ^ y[2]) & y[0]) ^ y[2];
        uint32_t maj = (x[0] & x[1]) | ((x[0] | x[1]) & x[2]);
        uint32_t t1 = y[3] + (ror32_(y[0], 6) ^ ror32_(y[0], 11) ^ ror32_(y[0], 25)) + chs + w[e];
        x[3] = t1 + x[3];
        y[3] = t1 + (ror32_(x[0], 2) ^ ror32_(x[0], 13) ^ ror32_(x[0], 22)) + maj;
        uint32_t t = y[3];
        y[3] = y[2]; y[2] = y[1]; y[1] = y[0]; y[0] = x[3];
        x[3] = x[2]; x[2] = x[1]; x[1] = x[0]; x[0] = t;
    }
    for (int i = 0; i < 4; i++) v_put32(&c->v[d], i, part1 ? x[i] : y[i]);
}

void sv_sha_misc(Cpu *c, int op, int d, int n, int m) {
    uint32_t a[4], b[4], k[4], r[4], t[4];
    for (int i = 0; i < 4; i++) {
        a[i] = v_get32(&c->v[d], i);
        b[i] = v_get32(&c->v[n], i);
        k[i] = v_get32(&c->v[m], i);
    }
    switch (op) {
    case 0:
        t[0] = a[2]; t[1] = a[3]; t[2] = b[0]; t[3] = b[1];
        for (int i = 0; i < 4; i++) r[i] = t[i] ^ a[i] ^ k[i];
        break;
    case 1:
        for (int i = 0; i < 4; i++) t[i] = a[i] ^ (i < 3 ? b[i + 1] : 0u);
        for (int i = 0; i < 4; i++) r[i] = rol32_(t[i], 1);
        r[3] ^= rol32_(t[0], 2);
        break;
    case 2:
        t[0] = a[1]; t[1] = a[2]; t[2] = a[3]; t[3] = b[0];
        for (int i = 0; i < 4; i++) r[i] = (ror32_(t[i], 7) ^ ror32_(t[i], 18) ^ (t[i] >> 3)) + a[i];
        break;
    case 3: {
        uint32_t t0[4] = {b[1], b[2], b[3], k[0]};
        for (int e = 0; e < 4; e++) {
            uint32_t x = (e < 2) ? k[e + 2] : r[e - 2];
            r[e] = (ror32_(x, 17) ^ ror32_(x, 19) ^ (x >> 10)) + a[e] + t0[e];
        }
        break;
    }
    default:
        v_set32(&c->v[d], rol32_(b[0], 30));
        return;
    }
    for (int i = 0; i < 4; i++) v_put32(&c->v[d], i, r[i]);
}

// ============================================================================
// Vector / FP Memory Loads & Stores (direct word transfers, zero memset/memcpy!)
// Plus runtime guest-arena bounds guard so NULL/OOB derefs never read RPL .text
// opcodes or corrupt Cafe OS memory on real Wii U hardware.
// ============================================================================
extern uint32_t g_simd_arena_size;
extern void (*g_simd_oob_log)(uint32_t kind, uint32_t ea, uint64_t pc, uint64_t lr);

static inline int simd_ea_ok(uint32_t ea, uint32_t sz) {
    uint32_t lim = g_simd_arena_size;
    return (uint32_t)(ea - (uint32_t)GUEST_LO) <= (lim - sz);
}

static void __attribute__((noinline, cold)) simd_oob_report(const Cpu *c, uint32_t kind, uint32_t ea) {
    if (g_simd_oob_log) g_simd_oob_log(kind, ea, c ? c->pc : 0ull, c ? c->x[30] : 0ull);
}

static inline void v_ld_fast(Cpu *c, uint32_t scale, uint32_t rt, uint32_t ea32) {
    uint32_t nb = 1u << (scale & 7u);
    uint32_t *dst = (uint32_t *)c->v[rt].b;
    if (__builtin_expect(!simd_ea_ok(ea32, nb), 0)) {
        simd_oob_report(c, nb, ea32);
        dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
        return;
    }
    const uint8_t *src = c->mem + ea32;
    if (__builtin_expect(scale == 2u, 1)) {
        dst[0] = *(const acnh_u32u *)src;
        dst[1] = 0u;
        dst[2] = 0u;
        dst[3] = 0u;
    } else if (scale == 4u) {
        dst[0] = *(const acnh_u32u *)(src + 0);
        dst[1] = *(const acnh_u32u *)(src + 4);
        dst[2] = *(const acnh_u32u *)(src + 8);
        dst[3] = *(const acnh_u32u *)(src + 12);
    } else if (scale == 3u) {
        dst[0] = *(const acnh_u32u *)(src + 0);
        dst[1] = *(const acnh_u32u *)(src + 4);
        dst[2] = 0u;
        dst[3] = 0u;
    } else if (scale == 1u) {
        dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
        *(acnh_u16u *)c->v[rt].b = *(const acnh_u16u *)src;
    } else {
        dst[0] = 0u; dst[1] = 0u; dst[2] = 0u; dst[3] = 0u;
        c->v[rt].b[0] = src[0];
    }
}

static inline void v_st_fast(Cpu *c, uint32_t scale, uint32_t rt, uint32_t ea32) {
    uint32_t nb = 1u << (scale & 7u);
    if (__builtin_expect(!simd_ea_ok(ea32, nb), 0)) {
        simd_oob_report(c, 0x100u | nb, ea32);
        return;
    }
    uint8_t *dst = c->mem + ea32;
    const uint32_t *src = (const uint32_t *)c->v[rt].b;
    if (__builtin_expect(scale == 2u, 1)) {
        *(acnh_u32u *)dst = src[0];
    } else if (scale == 4u) {
        *(acnh_u32u *)(dst + 0)  = src[0];
        *(acnh_u32u *)(dst + 4)  = src[1];
        *(acnh_u32u *)(dst + 8)  = src[2];
        *(acnh_u32u *)(dst + 12) = src[3];
    } else if (scale == 3u) {
        *(acnh_u32u *)(dst + 0) = src[0];
        *(acnh_u32u *)(dst + 4) = src[1];
    } else if (scale == 1u) {
        *(acnh_u16u *)dst = *(const acnh_u16u *)c->v[rt].b;
    } else {
        dst[0] = c->v[rt].b[0];
    }
}

// Fused pair load/store: single simd_ea_ok(ea32, 2*nb) bounds check + single scale dispatch!
static inline void v_ldp_fast(Cpu *c, uint32_t sc, uint32_t rt, uint32_t rt2, uint32_t ea32) {
    uint32_t nb2 = 2u << (sc & 7u);
    uint32_t *d0 = (uint32_t *)c->v[rt].b;
    uint32_t *d1 = (uint32_t *)c->v[rt2].b;
    if (__builtin_expect(!simd_ea_ok(ea32, nb2), 0)) {
        simd_oob_report(c, nb2, ea32);
        d0[0] = 0u; d0[1] = 0u; d0[2] = 0u; d0[3] = 0u;
        d1[0] = 0u; d1[1] = 0u; d1[2] = 0u; d1[3] = 0u;
        return;
    }
    const uint8_t *src = c->mem + ea32;
    if (sc == 4u) {
        d0[0] = *(const acnh_u32u *)(src + 0);
        d0[1] = *(const acnh_u32u *)(src + 4);
        d0[2] = *(const acnh_u32u *)(src + 8);
        d0[3] = *(const acnh_u32u *)(src + 12);
        d1[0] = *(const acnh_u32u *)(src + 16);
        d1[1] = *(const acnh_u32u *)(src + 20);
        d1[2] = *(const acnh_u32u *)(src + 24);
        d1[3] = *(const acnh_u32u *)(src + 28);
    } else if (sc == 3u) {
        d0[0] = *(const acnh_u32u *)(src + 0);
        d0[1] = *(const acnh_u32u *)(src + 4);
        d0[2] = 0u;
        d0[3] = 0u;
        d1[0] = *(const acnh_u32u *)(src + 8);
        d1[1] = *(const acnh_u32u *)(src + 12);
        d1[2] = 0u;
        d1[3] = 0u;
    } else {
        d0[0] = *(const acnh_u32u *)(src + 0);
        d0[1] = 0u; d0[2] = 0u; d0[3] = 0u;
        d1[0] = *(const acnh_u32u *)(src + 4);
        d1[1] = 0u; d1[2] = 0u; d1[3] = 0u;
    }
}

static inline void v_stp_fast(Cpu *c, uint32_t sc, uint32_t rt, uint32_t rt2, uint32_t ea32) {
    uint32_t nb2 = 2u << (sc & 7u);
    if (__builtin_expect(!simd_ea_ok(ea32, nb2), 0)) {
        simd_oob_report(c, 0x100u | nb2, ea32);
        return;
    }
    uint8_t *dst = c->mem + ea32;
    const uint32_t *s0 = (const uint32_t *)c->v[rt].b;
    const uint32_t *s1 = (const uint32_t *)c->v[rt2].b;
    if (sc == 4u) {
        *(acnh_u32u *)(dst + 0)  = s0[0];
        *(acnh_u32u *)(dst + 4)  = s0[1];
        *(acnh_u32u *)(dst + 8)  = s0[2];
        *(acnh_u32u *)(dst + 12) = s0[3];
        *(acnh_u32u *)(dst + 16) = s1[0];
        *(acnh_u32u *)(dst + 20) = s1[1];
        *(acnh_u32u *)(dst + 24) = s1[2];
        *(acnh_u32u *)(dst + 28) = s1[3];
    } else if (sc == 3u) {
        *(acnh_u32u *)(dst + 0)  = s0[0];
        *(acnh_u32u *)(dst + 4)  = s0[1];
        *(acnh_u32u *)(dst + 8)  = s1[0];
        *(acnh_u32u *)(dst + 12) = s1[1];
    } else {
        *(acnh_u32u *)(dst + 0) = s0[0];
        *(acnh_u32u *)(dst + 4) = s1[0];
    }
}

void v_ld(Cpu *c, int scale, int rt, uint64_t ea) {
    v_ld_fast(c, (uint32_t)scale, (uint32_t)rt, (uint32_t)ea);
}

void v_st(Cpu *c, int scale, int rt, uint64_t ea) {
    v_st_fast(c, (uint32_t)scale, (uint32_t)rt, (uint32_t)ea);
}

void v_ldp(Cpu *c, int scale, int rt, int rt2, uint64_t ea) {
    v_ldp_fast(c, (uint32_t)scale, (uint32_t)rt, (uint32_t)rt2, (uint32_t)ea);
}

void v_stp(Cpu *c, int scale, int rt, int rt2, uint64_t ea) {
    v_stp_fast(c, (uint32_t)scale, (uint32_t)rt, (uint32_t)rt2, (uint32_t)ea);
}

static inline uint64_t simd_ld_lane(const Cpu *c, uint64_t a, int sz) {
    uint32_t nb = 1u << (uint32_t)(sz & 3);
    if (__builtin_expect(!simd_ea_ok((uint32_t)a, nb), 0)) {
        simd_oob_report(c, nb, (uint32_t)a);
        return 0ull;
    }
    switch (sz) {
    case 0: return LD8(a);
    case 1: return LD16(a);
    case 2: return LD32(a);
    default: return LD64(a);
    }
}

static inline void simd_st_lane(Cpu *c, uint64_t a, int sz, uint64_t v) {
    uint32_t nb = 1u << (uint32_t)(sz & 3);
    if (__builtin_expect(!simd_ea_ok((uint32_t)a, nb), 0)) {
        simd_oob_report(c, 0x100u | nb, (uint32_t)a);
        return;
    }
    switch (sz) {
    case 0: ST8(a, v); break;
    case 1: ST16(a, v); break;
    case 2: ST32(a, v); break;
    default: ST64(a, v); break;
    }
}

void sl_ldm(Cpu *c, int Q, int sz, int selem, int rpt, int t, uint64_t ea) {
    V128 r[4];
    memset(r, 0, sizeof r);
    int ne = (8 << Q) >> sz;
    for (int k = 0; k < rpt; k++)
        for (int e = 0; e < ne; e++)
            for (int s = 0; s < selem; s++, ea += (uint64_t)(1u << sz))
                lset(&r[k + s], sz, e, simd_ld_lane(c, ea, sz));
    for (int i = 0; i < rpt + selem - 1; i++) c->v[(t + i) & 31] = r[i];
}

void sl_stm(Cpu *c, int Q, int sz, int selem, int rpt, int t, uint64_t ea) {
    V128 r[4];
    int ne = (8 << Q) >> sz;
    for (int i = 0; i < rpt + selem - 1; i++) r[i] = c->v[(t + i) & 31];
    for (int k = 0; k < rpt; k++)
        for (int e = 0; e < ne; e++)
            for (int s = 0; s < selem; s++, ea += (uint64_t)(1u << sz))
                simd_st_lane(c, ea, sz, lget(&r[k + s], sz, e));
}

void sl_lds(Cpu *c, int sz, int selem, int idx, int t, uint64_t ea) {
    if (__builtin_expect(selem == 1, 1)) {
        uint32_t nb = 1u << (uint32_t)(sz & 3);
        uint32_t ea32 = (uint32_t)ea;
        uint8_t *dst = c->v[t & 31].b;
        if (__builtin_expect(!simd_ea_ok(ea32, nb), 0)) {
            simd_oob_report(c, nb, ea32);
            if      (sz == 2) ((acnh_u32u *)dst)[idx] = 0u;
            else if (sz == 3) { acnh_u32u *d32 = (acnh_u32u *)dst + (idx << 1); d32[0] = 0u; d32[1] = 0u; }
            else if (sz == 1) ((acnh_u16u *)dst)[idx] = 0u;
            else              dst[idx] = 0u;
            return;
        }
        const uint8_t *src = c->mem + ea32;
        if (__builtin_expect(sz == 2, 1)) {
            ((acnh_u32u *)dst)[idx] = *(const acnh_u32u *)src;
        } else if (sz == 3) {
            acnh_u32u *d32 = (acnh_u32u *)dst + (idx << 1);
            d32[0] = *(const acnh_u32u *)src;
            d32[1] = *(const acnh_u32u *)(src + 4);
        } else if (sz == 1) {
            ((acnh_u16u *)dst)[idx] = *(const acnh_u16u *)src;
        } else {
            dst[idx] = *src;
        }
        return;
    }
    for (int s = 0; s < selem; s++) {
        lset(&c->v[(t + s) & 31], sz, idx, simd_ld_lane(c, ea + ((uint64_t)s << sz), sz));
    }
}

void sl_sts(Cpu *c, int sz, int selem, int idx, int t, uint64_t ea) {
    if (__builtin_expect(selem == 1, 1)) {
        uint32_t nb = 1u << (uint32_t)(sz & 3);
        uint32_t ea32 = (uint32_t)ea;
        if (__builtin_expect(!simd_ea_ok(ea32, nb), 0)) {
            simd_oob_report(c, 0x100u | nb, ea32);
            return;
        }
        uint8_t *dst = c->mem + ea32;
        const uint8_t *src = c->v[t & 31].b;
        if (__builtin_expect(sz == 2, 1)) {
            *(acnh_u32u *)dst = ((const acnh_u32u *)src)[idx];
        } else if (sz == 3) {
            const acnh_u32u *s32 = (const acnh_u32u *)src + (idx << 1);
            *(acnh_u32u *)dst       = s32[0];
            *(acnh_u32u *)(dst + 4) = s32[1];
        } else if (sz == 1) {
            *(acnh_u16u *)dst = ((const acnh_u16u *)src)[idx];
        } else {
            *dst = src[idx];
        }
        return;
    }
    for (int s = 0; s < selem; s++) {
        simd_st_lane(c, ea + ((uint64_t)s << sz), sz, lget(&c->v[(t + s) & 31], sz, idx));
    }
}

void sl_ldr(Cpu *c, int Q, int sz, int selem, int t, uint64_t ea) {
    uint64_t x[4];
    for (int s = 0; s < selem; s++) x[s] = simd_ld_lane(c, ea + ((uint64_t)s << sz), sz);
    int ne = (8 << Q) >> sz;
    for (int s = 0; s < selem; s++) {
        V128 v;
        memset(&v, 0, sizeof v);
        for (int e = 0; e < ne; e++) lset(&v, sz, e, x[s]);
        c->v[(t + s) & 31] = v;
    }
}

// ============================================================================
// Compact out-of-line 64-bit GPR load / store / pair helpers for PPC32 code size
// ============================================================================

ACNH_HOT void g_ld64_r(Cpu *c, int rt, uint32_t ea) {
    // Only literal ever read from skipped main .text (0x01000000..0x031FFFFF):
    if (__builtin_expect(ea == 0x029bc7d0u, 0)) {
        if (rt != 31) c->x[rt] = 0x0414243441222110ull;
        return;
    }
    if (__builtin_expect(!simd_ea_ok(ea, 8u), 0)) {
        simd_oob_report(c, 8u, ea);
        if (rt != 31) c->x[rt] = 0ull;
        return;
    }
    uint64_t v = LD64(ea);
    if (rt != 31) c->x[rt] = v;
}

void g_st64_r(Cpu *c, int rt, uint32_t ea) {
    if (__builtin_expect(!simd_ea_ok(ea, 8u), 0)) {
        simd_oob_report(c, 0x108u, ea);
        return;
    }
    ST64(ea, rt == 31 ? 0ull : c->x[rt]);
}

void g_ld64_wb(Cpu *c, int rt, int rn, int32_t imm9, int pre) {
    uint64_t base = (rn == 31) ? c->sp : c->x[rn];
    uint64_t ea = pre ? (base + (uint64_t)(int64_t)imm9) : base;
    uint64_t v = 0ull;
    if (__builtin_expect(simd_ea_ok((uint32_t)ea, 8u), 1)) {
        v = LD64(ea);
    } else {
        simd_oob_report(c, 8u, (uint32_t)ea);
    }
    uint64_t nb = pre ? ea : (base + (uint64_t)(int64_t)imm9);
    if (rn == 31) c->sp = nb; else c->x[rn] = nb;
    if (rt != 31) c->x[rt] = v;
}

void g_st64_wb(Cpu *c, int rt, int rn, int32_t imm9, int pre) {
    uint64_t base = (rn == 31) ? c->sp : c->x[rn];
    uint64_t ea = pre ? (base + (uint64_t)(int64_t)imm9) : base;
    if (__builtin_expect(simd_ea_ok((uint32_t)ea, 8u), 1)) {
        ST64(ea, rt == 31 ? 0ull : c->x[rt]);
    } else {
        simd_oob_report(c, 0x108u, (uint32_t)ea);
    }
    uint64_t nb = pre ? ea : (base + (uint64_t)(int64_t)imm9);
    if (rn == 31) c->sp = nb; else c->x[rn] = nb;
}

void g_ldp64(Cpu *c, int rt, int rt2, int rn, int32_t off, int mode) {
    uint64_t base = (rn == 31) ? c->sp : c->x[rn];
    int post = (mode == 1);
    uint64_t ea = post ? base : (base + (uint64_t)(int64_t)off);
    uint64_t a = 0ull, b = 0ull;
    if (__builtin_expect(simd_ea_ok((uint32_t)ea, 16u), 1)) {
        a = LD64(ea);
        b = LD64(ea + 8u);
    } else {
        simd_oob_report(c, 16u, (uint32_t)ea);
    }
    if (mode == 1 || mode == 3) {
        uint64_t nb = post ? (ea + (uint64_t)(int64_t)off) : ea;
        if (rn == 31) c->sp = nb; else c->x[rn] = nb;
    }
    if (rt != 31)  c->x[rt]  = a;
    if (rt2 != 31) c->x[rt2] = b;
}

void g_stp64(Cpu *c, int rt, int rt2, int rn, int32_t off, int mode) {
    uint64_t base = (rn == 31) ? c->sp : c->x[rn];
    int post = (mode == 1);
    uint64_t ea = post ? base : (base + (uint64_t)(int64_t)off);
    if (__builtin_expect(simd_ea_ok((uint32_t)ea, 16u), 1)) {
        ST64(ea,      rt  == 31 ? 0ull : c->x[rt]);
        ST64(ea + 8u, rt2 == 31 ? 0ull : c->x[rt2]);
    } else {
        simd_oob_report(c, 0x110u, (uint32_t)ea);
    }
    if (mode == 1 || mode == 3) {
        uint64_t nb = post ? (ea + (uint64_t)(int64_t)off) : ea;
        if (rn == 31) c->sp = nb; else c->x[rn] = nb;
    }
}

void g_ld32_r(Cpu *c, int rt, uint32_t ea) {
    if (__builtin_expect(!simd_ea_ok(ea, 4u), 0)) {
        simd_oob_report(c, 4u, ea);
        if (rt != 31) c->x[rt] = 0ull;
        return;
    }
    uint32_t v = LD32(ea);
    if (rt != 31) c->x[rt] = (uint64_t)v;
}

// ============================================================================
// Packed single-word descriptor helpers for minimal PPC32 code size
// ============================================================================

static inline uint64_t g_base(const Cpu *c, uint32_t rn) {
    return (rn == 31u) ? c->sp : c->x[rn];
}

static inline void g_set_base(Cpu *c, uint32_t rn, uint64_t v) {
    if (rn == 31u) c->sp = v; else c->x[rn] = v;
}

static inline int32_t g_sext7(uint32_t v) {
    v &= 0x7Fu;
    return (v & 0x40u) ? (int32_t)(v - 0x80u) : (int32_t)v;
}

static inline int32_t g_sext9(uint32_t v) {
    v &= 0x1FFu;
    return (v & 0x100u) ? (int32_t)(v - 0x200u) : (int32_t)v;
}

static inline uint32_t g_base32(const Cpu *c, uint32_t rn) {
    return (rn == 31u) ? (uint32_t)c->sp : (uint32_t)c->x[rn];
}

static inline void g_set_base32(Cpu *c, uint32_t rn, uint32_t v) {
    if (rn == 31u) c->sp = (uint64_t)v; else c->x[rn] = (uint64_t)v;
}

static inline uint64_t inl_adds64(Cpu *c, uint64_t a, uint64_t b) {
    uint64_t r = a + b;
    c->nzcv = MKFLAGS((uint32_t)(r >> 63), r == 0ull, r < a, (uint32_t)(((a ^ r) & (b ^ r)) >> 63));
    return r;
}
static inline uint64_t inl_subs64(Cpu *c, uint64_t a, uint64_t b) {
    uint64_t r = a - b;
    c->nzcv = MKFLAGS((uint32_t)(r >> 63), r == 0ull, a >= b, (uint32_t)(((a ^ b) & (a ^ r)) >> 63));
    return r;
}
static inline uint32_t inl_adds32(Cpu *c, uint32_t a, uint32_t b) {
    uint32_t r = a + b;
    c->nzcv = MKFLAGS(r >> 31, r == 0u, r < a, ((a ^ r) & (b ^ r)) >> 31);
    return r;
}
static inline uint32_t inl_subs32(Cpu *c, uint32_t a, uint32_t b) {
    uint32_t r = a - b;
    c->nzcv = MKFLAGS(r >> 31, r == 0u, a >= b, ((a ^ b) & (a ^ r)) >> 31);
    return r;
}

ACNH_HOT void g_ld64_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = desc >> 10;
    uint32_t ea = g_base32(c, rn) + (imm << 3);
    if (__builtin_expect(!simd_ea_ok(ea, 8u), 0)) {
        simd_oob_report(c, 8u, ea);
        if (rt != 31u) c->x[rt] = 0ull;
        return;
    }
    uint64_t v = le_ld64_off(c->mem, ea);
    if (__builtin_expect(rt != 31u, 1)) c->x[rt] = v;
}

ACNH_HOT void g_st64_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = desc >> 10;
    uint32_t ea = g_base32(c, rn) + (imm << 3);
    if (__builtin_expect(!simd_ea_ok(ea, 8u), 0)) {
        simd_oob_report(c, 0x108u, ea);
        return;
    }
    le_st64_off(c->mem, ea, rt == 31u ? 0ull : c->x[rt]);
}

ACNH_HOT void g_ld32_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = desc >> 10;
    uint32_t ea = g_base32(c, rn) + (imm << 2);
    if (__builtin_expect(!simd_ea_ok(ea, 4u), 0)) {
        simd_oob_report(c, 4u, ea);
        if (rt != 31u) c->x[rt] = 0ull;
        return;
    }
    uint32_t v = le_ld32_off(c->mem, ea);
    if (__builtin_expect(rt != 31u, 1)) c->x[rt] = (uint64_t)v;
}

ACNH_HOT void g_st32_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = desc >> 10;
    uint32_t ea = g_base32(c, rn) + (imm << 2);
    if (__builtin_expect(!simd_ea_ok(ea, 4u), 0)) {
        simd_oob_report(c, 0x104u, ea);
        return;
    }
    le_st32_off(c->mem, ea, rt == 31u ? 0u : (uint32_t)c->x[rt]);
}

ACNH_HOT void g_ld16_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = desc >> 10;
    uint32_t ea = g_base32(c, rn) + (imm << 1);
    if (__builtin_expect(!simd_ea_ok(ea, 2u), 0)) {
        simd_oob_report(c, 2u, ea);
        if (rt != 31u) c->x[rt] = 0ull;
        return;
    }
    uint16_t v = le_ld16(c->mem + ea);
    if (__builtin_expect(rt != 31u, 1)) c->x[rt] = (uint64_t)v;
}

ACNH_HOT void g_st16_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = desc >> 10;
    uint32_t ea = g_base32(c, rn) + (imm << 1);
    if (__builtin_expect(!simd_ea_ok(ea, 2u), 0)) {
        simd_oob_report(c, 0x102u, ea);
        return;
    }
    le_st16(c->mem + ea, rt == 31u ? 0u : (uint16_t)c->x[rt]);
}

ACNH_HOT void g_ld8_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = desc >> 10;
    uint32_t ea = g_base32(c, rn) + imm;
    if (__builtin_expect(!simd_ea_ok(ea, 1u), 0)) {
        simd_oob_report(c, 1u, ea);
        if (rt != 31u) c->x[rt] = 0ull;
        return;
    }
    uint8_t v = *(const acnh_u8a *)(c->mem + ea);
    if (__builtin_expect(rt != 31u, 1)) c->x[rt] = (uint64_t)v;
}

ACNH_HOT void g_st8_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = desc >> 10;
    uint32_t ea = g_base32(c, rn) + imm;
    if (__builtin_expect(!simd_ea_ok(ea, 1u), 0)) {
        simd_oob_report(c, 0x101u, ea);
        return;
    }
    *(acnh_u8a *)(c->mem + ea) = rt == 31u ? 0u : (uint8_t)c->x[rt];
}

void g_lds_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, imm = (desc >> 10) & 0xFFFu;
    uint32_t sz = (desc >> 22) & 3u, to64 = (desc >> 24) & 1u;
    uint32_t ea = g_base32(c, rn) + (imm << sz);
    uint32_t nb = 1u << sz;
    if (__builtin_expect(!simd_ea_ok(ea, nb), 0)) {
        simd_oob_report(c, nb, ea);
        if (rt != 31u) c->x[rt] = 0ull;
        return;
    }
    uint64_t v = (sz == 0u) ? (uint64_t)(int64_t)(int8_t)*(const acnh_u8a *)(c->mem + ea)
               : (sz == 1u) ? (uint64_t)(int64_t)(int16_t)le_ld16(c->mem + ea)
                            : (uint64_t)(int64_t)(int32_t)le_ld32(c->mem + ea);
    if (__builtin_expect(rt != 31u, 1)) c->x[rt] = to64 ? v : (uint64_t)(uint32_t)v;
}

static inline void g_ldst_exec(Cpu *c, uint32_t rt, uint32_t sz, uint32_t opc, uint32_t ea32,
                               uint32_t rn, int wb, uint32_t nb32) {
    uint32_t nbytes = 1u << (sz & 3u);
    if (opc == 0u) {
        if (__builtin_expect(simd_ea_ok(ea32, nbytes), 1)) {
            uint8_t *p = c->mem + ea32;
            uint64_t v = (rt == 31u) ? 0ull : c->x[rt];
            if      (sz == 0u) *(acnh_u8a *)p = (uint8_t)v;
            else if (sz == 1u) le_st16(p, (uint16_t)v);
            else if (sz == 2u) le_st32(p, (uint32_t)v);
            else               le_st64(p, v);
        } else {
            simd_oob_report(c, 0x100u | nbytes, ea32);
        }
        if (wb) g_set_base32(c, rn, nb32);
        return;
    }
    uint64_t v = 0ull;
    if (__builtin_expect(simd_ea_ok(ea32, nbytes), 1)) {
        const uint8_t *p = c->mem + ea32;
        if (opc == 1u) {
            if      (sz == 0u) v = (uint64_t)*(const acnh_u8a *)p;
            else if (sz == 1u) v = (uint64_t)le_ld16(p);
            else if (sz == 2u) v = (uint64_t)le_ld32(p);
            else               v = le_ld64(p);
        } else {
            v = (sz == 0u) ? (uint64_t)(int64_t)(int8_t)*(const acnh_u8a *)p
              : (sz == 1u) ? (uint64_t)(int64_t)(int16_t)le_ld16(p)
                           : (uint64_t)(int64_t)(int32_t)le_ld32(p);
            if (opc == 3u) v = (uint64_t)(uint32_t)v;
        }
    } else {
        simd_oob_report(c, nbytes, ea32);
    }
    if (wb) g_set_base32(c, rn, nb32);
    if (rt != 31u) c->x[rt] = v;
}

ACNH_HOT void g_ldst_s(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u;
    uint32_t sz = (desc >> 10) & 3u, opc = (desc >> 12) & 3u, kind = (desc >> 14) & 3u;
    uint32_t imm9 = (uint32_t)g_sext9(desc >> 16);
    uint32_t base = g_base32(c, rn);
    uint32_t ea = (kind == 1u) ? base : (base + imm9);
    uint32_t nb = (kind == 3u) ? ea : (base + imm9);
    g_ldst_exec(c, rt, sz, opc, ea, rn, kind == 1u || kind == 3u, nb);
}

ACNH_HOT void g_ldst_x(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, rm = (desc >> 10) & 31u;
    uint32_t sz = (desc >> 15) & 3u, opc = (desc >> 17) & 3u;
    uint32_t S = (desc >> 22) & 1u;
    uint32_t idx = (rm == 31u) ? 0u : (uint32_t)c->x[rm];
    if (S) idx <<= sz;
    g_ldst_exec(c, rt, sz, opc, g_base32(c, rn) + idx, rn, 0, 0u);
}

ACNH_HOT void g_ldp64_d(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rt2 = (desc >> 5) & 31u, rn = (desc >> 10) & 31u, mode = (desc >> 15) & 3u;
    uint32_t off = (uint32_t)(g_sext7(desc >> 17) << 3);
    uint32_t base = g_base32(c, rn);
    int post = (mode == 1u);
    uint32_t ea = post ? base : (base + off);
    uint64_t a = 0ull, b = 0ull;
    if (__builtin_expect(simd_ea_ok(ea, 16u), 1)) {
        uint8_t *p = c->mem + ea;
        a = le_ld64(p);
        b = le_ld64(p + 8u);
    } else {
        simd_oob_report(c, 16u, ea);
    }
    if (mode == 1u || mode == 3u) {
        g_set_base32(c, rn, post ? (ea + off) : ea);
    }
    if (__builtin_expect(rt  != 31u, 1)) c->x[rt]  = a;
    if (__builtin_expect(rt2 != 31u, 1)) c->x[rt2] = b;
}

ACNH_HOT void g_stp64_d(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rt2 = (desc >> 5) & 31u, rn = (desc >> 10) & 31u, mode = (desc >> 15) & 3u;
    uint32_t off = (uint32_t)(g_sext7(desc >> 17) << 3);
    uint32_t base = g_base32(c, rn);
    int post = (mode == 1u);
    uint32_t ea = post ? base : (base + off);
    if (__builtin_expect(simd_ea_ok(ea, 16u), 1)) {
        uint8_t *p = c->mem + ea;
        le_st64(p,      rt  == 31u ? 0ull : c->x[rt]);
        le_st64(p + 8u, rt2 == 31u ? 0ull : c->x[rt2]);
    } else {
        simd_oob_report(c, 0x110u, ea);
    }
    if (mode == 1u || mode == 3u) {
        g_set_base32(c, rn, post ? (ea + off) : ea);
    }
}

ACNH_HOT void g_ldp32_d(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rt2 = (desc >> 5) & 31u, rn = (desc >> 10) & 31u;
    uint32_t mode = (desc >> 15) & 3u, sw = (desc >> 24) & 1u;
    uint32_t off = (uint32_t)(g_sext7(desc >> 17) << 2);
    uint32_t base = g_base32(c, rn);
    int post = (mode == 1u);
    uint32_t ea = post ? base : (base + off);
    uint64_t a = 0ull, b = 0ull;
    if (__builtin_expect(simd_ea_ok(ea, 8u), 1)) {
        uint8_t *p = c->mem + ea;
        uint32_t a32 = le_ld32(p), b32 = le_ld32(p + 4u);
        a = sw ? (uint64_t)(int64_t)(int32_t)a32 : (uint64_t)a32;
        b = sw ? (uint64_t)(int64_t)(int32_t)b32 : (uint64_t)b32;
    } else {
        simd_oob_report(c, 8u, ea);
    }
    if (mode == 1u || mode == 3u) {
        g_set_base32(c, rn, post ? (ea + off) : ea);
    }
    if (rt  != 31u) c->x[rt]  = a;
    if (rt2 != 31u) c->x[rt2] = b;
}

ACNH_HOT void g_stp32_d(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rt2 = (desc >> 5) & 31u, rn = (desc >> 10) & 31u, mode = (desc >> 15) & 3u;
    uint32_t off = (uint32_t)(g_sext7(desc >> 17) << 2);
    uint32_t base = g_base32(c, rn);
    int post = (mode == 1u);
    uint32_t ea = post ? base : (base + off);
    if (__builtin_expect(simd_ea_ok(ea, 8u), 1)) {
        uint8_t *p = c->mem + ea;
        le_st32(p,      rt  == 31u ? 0u : (uint32_t)c->x[rt]);
        le_st32(p + 4u, rt2 == 31u ? 0u : (uint32_t)c->x[rt2]);
    } else {
        simd_oob_report(c, 0x108u, ea);
    }
    if (mode == 1u || mode == 3u) {
        g_set_base32(c, rn, post ? (ea + off) : ea);
    }
}

ACNH_HOT void g_addsub_is(Cpu *c, uint32_t desc) {
    uint32_t rd = desc & 31u, rn = (desc >> 5) & 31u;
    uint32_t sf = (desc >> 10) & 1u, opc = (desc >> 11) & 1u, sh = (desc >> 12) & 1u;
    uint32_t imm32 = ((desc >> 13) & 0xFFFu) << (sh ? 12 : 0);
    if (sf) {
        uint64_t a = g_base(c, rn);
        uint64_t r = opc ? inl_subs64(c, a, (uint64_t)imm32) : inl_adds64(c, a, (uint64_t)imm32);
        if (rd != 31u) c->x[rd] = r;
    } else {
        uint32_t a = g_base32(c, rn);
        uint32_t r = opc ? inl_subs32(c, a, imm32) : inl_adds32(c, a, imm32);
        if (rd != 31u) c->x[rd] = (uint64_t)r;
    }
}

ACNH_HOT void g_addsub_rs(Cpu *c, uint32_t desc) {
    uint32_t rd = desc & 31u, rn = (desc >> 5) & 31u, rm = (desc >> 10) & 31u;
    uint32_t sf = (desc >> 15) & 1u, opc = (desc >> 16) & 1u;
    uint32_t sh = (desc >> 17) & 3u, amt = (desc >> 19) & 63u;
    if (sf) {
        uint64_t a = (rn == 31u) ? 0ull : c->x[rn];
        uint64_t b = (rm == 31u) ? 0ull : c->x[rm];
        if (amt) {
            if      (sh == 0u) b <<= amt;
            else if (sh == 1u) b >>= amt;
            else               b = (uint64_t)((int64_t)b >> amt);
        }
        uint64_t r = opc ? inl_subs64(c, a, b) : inl_adds64(c, a, b);
        if (rd != 31u) c->x[rd] = r;
    } else {
        uint32_t a32 = (rn == 31u) ? 0u : (uint32_t)c->x[rn];
        uint32_t b32 = (rm == 31u) ? 0u : (uint32_t)c->x[rm];
        if (amt) {
            if      (sh == 0u) b32 <<= amt;
            else if (sh == 1u) b32 >>= amt;
            else               b32 = (uint32_t)((int32_t)b32 >> amt);
        }
        uint32_t r = opc ? inl_subs32(c, a32, b32) : inl_adds32(c, a32, b32);
        if (rd != 31u) c->x[rd] = (uint64_t)r;
    }
}

ACNH_HOT void g_addi64(Cpu *c, uint32_t desc) {
    uint32_t rd = desc & 31u, rn = (desc >> 5) & 31u;
    uint32_t opc = (desc >> 10) & 1u, sh = (desc >> 11) & 1u;
    uint64_t imm = (uint64_t)(((desc >> 12) & 0xFFFu) << (sh ? 12 : 0));
    uint64_t a = g_base(c, rn);
    g_set_base(c, rd, opc ? (a - imm) : (a + imm));
}

ACNH_HOT void g_mov64(Cpu *c, uint32_t desc) {
    uint32_t rd = desc & 31u, rm = (desc >> 5) & 31u;
    if (__builtin_expect(rd != 31u, 1)) c->x[rd] = (rm == 31u) ? 0ull : c->x[rm];
}

static inline int g_cond_eval(const Cpu *c, uint32_t cond) {
    int r;
    switch (cond >> 1) {
    case 0u: r = (int)FLAG_Z(c); break;
    case 1u: r = (int)FLAG_C(c); break;
    case 2u: r = (int)FLAG_N(c); break;
    case 3u: r = (int)FLAG_V(c); break;
    case 4u: r = (int)(FLAG_C(c) && !FLAG_Z(c)); break;
    case 5u: r = (int)(FLAG_N(c) == FLAG_V(c)); break;
    case 6u: r = (int)(!FLAG_Z(c) && FLAG_N(c) == FLAG_V(c)); break;
    default: return 1;
    }
    return (cond & 1u) ? !r : r;
}

ACNH_HOT void g_csel(Cpu *c, uint32_t desc) {
    uint32_t rd = desc & 31u, rn = (desc >> 5) & 31u, rm = (desc >> 10) & 31u;
    uint32_t cond = (desc >> 15) & 15u, sf = (desc >> 19) & 1u;
    uint32_t op = (desc >> 20) & 1u, o2 = (desc >> 21) & 3u;
    if (rd == 31u) return;
    if (g_cond_eval(c, cond)) {
        uint64_t a = (rn == 31u) ? 0ull : c->x[rn];
        c->x[rd] = sf ? a : (uint64_t)(uint32_t)a;
    } else {
        uint64_t b = (rm == 31u) ? 0ull : c->x[rm];
        if (!sf) b = (uint32_t)b;
        if      (op == 0u && o2 == 1u) b = b + 1ull;
        else if (op == 1u && o2 == 0u) b = ~b;
        else if (op == 1u && o2 == 1u) b = 0ull - b;
        c->x[rd] = sf ? b : (uint64_t)(uint32_t)b;
    }
}

ACNH_HOT void v_ld_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, sc = (desc >> 10) & 7u, imm = desc >> 13;
    v_ld_fast(c, sc, rt, g_base32(c, rn) + (imm << sc));
}

ACNH_HOT void v_st_u(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, sc = (desc >> 10) & 7u, imm = desc >> 13;
    v_st_fast(c, sc, rt, g_base32(c, rn) + (imm << sc));
}

void v_ld_s(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, sc = (desc >> 10) & 7u, kind = (desc >> 13) & 3u;
    uint32_t imm9 = (uint32_t)g_sext9(desc >> 15);
    uint32_t base = g_base32(c, rn);
    uint32_t ea32 = (kind == 1u) ? base : (base + imm9);
    v_ld_fast(c, sc, rt, ea32);
    if (kind == 1u || kind == 3u) {
        g_set_base32(c, rn, (kind == 3u) ? ea32 : (base + imm9));
    }
}

void v_st_s(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rn = (desc >> 5) & 31u, sc = (desc >> 10) & 7u, kind = (desc >> 13) & 3u;
    uint32_t imm9 = (uint32_t)g_sext9(desc >> 15);
    uint32_t base = g_base32(c, rn);
    uint32_t ea32 = (kind == 1u) ? base : (base + imm9);
    v_st_fast(c, sc, rt, ea32);
    if (kind == 1u || kind == 3u) {
        g_set_base32(c, rn, (kind == 3u) ? ea32 : (base + imm9));
    }
}

ACNH_HOT void v_ldp_p(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rt2 = (desc >> 5) & 31u, rn = (desc >> 10) & 31u;
    uint32_t mode = (desc >> 15) & 3u, sc = ((desc >> 17) & 3u) + 2u;
    uint32_t off = (uint32_t)(g_sext7(desc >> 19) << sc);
    uint32_t base = g_base32(c, rn);
    int post = (mode == 1u);
    uint32_t ea32 = post ? base : (base + off);
    v_ldp_fast(c, sc, rt, rt2, ea32);
    if (mode == 1u || mode == 3u) {
        g_set_base32(c, rn, post ? (ea32 + off) : ea32);
    }
}

ACNH_HOT void v_stp_p(Cpu *c, uint32_t desc) {
    uint32_t rt = desc & 31u, rt2 = (desc >> 5) & 31u, rn = (desc >> 10) & 31u;
    uint32_t mode = (desc >> 15) & 3u, sc = ((desc >> 17) & 3u) + 2u;
    uint32_t off = (uint32_t)(g_sext7(desc >> 19) << sc);
    uint32_t base = g_base32(c, rn);
    int post = (mode == 1u);
    uint32_t ea32 = post ? base : (base + off);
    v_stp_fast(c, sc, rt, rt2, ea32);
    if (mode == 1u || mode == 3u) {
        g_set_base32(c, rn, post ? (ea32 + off) : ea32);
    }
}

static void __attribute__((noinline, cold)) fp_op_p_slow(Cpu *c, uint32_t desc) {
    uint32_t d = desc & 31u, n = (desc >> 5) & 31u, m = (desc >> 10) & 31u;
    uint32_t op = (desc >> 15) & 31u, is_d = (desc >> 20) & 1u;
    if (is_d) fp_op_d(c, (int)op, (int)d, (int)n, (int)m);
    else      fp_op_s(c, (int)op, (int)d, (int)n, (int)m);
}

ACNH_HOT void fp_op_p(Cpu *c, uint32_t desc) {
    uint32_t d = desc & 31u, n = (desc >> 5) & 31u, m = (desc >> 10) & 31u;
    uint32_t op = (desc >> 15) & 31u, is_d = (desc >> 20) & 1u;
    // Ultra-hot single-precision leaf fast path (FADD/FSUB/FMUL/FDIV under default FPCR)
    if (__builtin_expect(!is_d && (c->fpcr & FPCR_SLOW) == 0ull && op <= FOP_DIV && op != FOP_MULX && op != FOP_NMUL, 1)) {
#ifdef __WIIU__
        // Distinct stack slots for a, b, r + integer NaN check after stfs -> lwz (no fcmpu, no slot collision!)
        uint32_t ab[2] __attribute__((aligned(8)));
        uint32_t ru __attribute__((aligned(4)));
        ab[0] = le_ld32(c->v[n].b);
        ab[1] = le_ld32(c->v[m].b);
        float fa, fb;
        if (op == FOP_ADD) {
            __asm__ (
                "lfs   %[fa], 0(%[pab])\n\t"
                "lfs   %[fb], 4(%[pab])\n\t"
                "fadds %[fa], %[fa], %[fb]\n\t"
                "stfs  %[fa], 0(%[pru])"
                : [fa]"=&f"(fa), [fb]"=&f"(fb), "=m"(ru)
                : [pab]"b"(ab), [pru]"b"(&ru), "m"(ab)
            );
        } else if (op == FOP_SUB) {
            __asm__ (
                "lfs   %[fa], 0(%[pab])\n\t"
                "lfs   %[fb], 4(%[pab])\n\t"
                "fsubs %[fa], %[fa], %[fb]\n\t"
                "stfs  %[fa], 0(%[pru])"
                : [fa]"=&f"(fa), [fb]"=&f"(fb), "=m"(ru)
                : [pab]"b"(ab), [pru]"b"(&ru), "m"(ab)
            );
        } else if (op == FOP_MUL) {
            __asm__ (
                "lfs   %[fa], 0(%[pab])\n\t"
                "lfs   %[fb], 4(%[pab])\n\t"
                "fmuls %[fa], %[fa], %[fb]\n\t"
                "stfs  %[fa], 0(%[pru])"
                : [fa]"=&f"(fa), [fb]"=&f"(fb), "=m"(ru)
                : [pab]"b"(ab), [pru]"b"(&ru), "m"(ab)
            );
        } else {
            __asm__ (
                "lfs   %[fa], 0(%[pab])\n\t"
                "lfs   %[fb], 4(%[pab])\n\t"
                "fdivs %[fa], %[fa], %[fb]\n\t"
                "stfs  %[fa], 0(%[pru])"
                : [fa]"=&f"(fa), [fb]"=&f"(fb), "=m"(ru)
                : [pab]"b"(ab), [pru]"b"(&ru), "m"(ab)
            );
        }
        uint32_t u = ru;
        if (__builtin_expect((u & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
            uint8_t *vd = c->v[d].b;
            le_st32(vd, u);
            uint32_t *dst = (uint32_t *)vd;
            dst[1] = 0u;
            dst[2] = 0u;
            dst[3] = 0u;
            return;
        }
#else
        float a = v_getf32(&c->v[n], 0);
        float b = v_getf32(&c->v[m], 0);
        float r = (op == FOP_ADD) ? (a + b)
                : (op == FOP_SUB) ? (a - b)
                : (op == FOP_MUL) ? (a * b)
                                  : (a / b);
        uint32_t u;
        memcpy(&u, &r, 4);
        if (__builtin_expect((u & 0x7FFFFFFFu) <= 0x7F800000u, 1)) {
            uint32_t *dst = (uint32_t *)c->v[d].b;
            dst[0] = ACNH_HOST_BE ? __builtin_bswap32(u) : u;
            dst[1] = 0u;
            dst[2] = 0u;
            dst[3] = 0u;
            return;
        }
#endif
    }
    TAIL_CALL(fp_op_p_slow(c, desc));
}

static void __attribute__((noinline, cold)) fp_cmp_p_slow(Cpu *c, uint32_t desc) {
    uint32_t n = desc & 31u, m = (desc >> 5) & 31u;
    uint32_t zero = (desc >> 10) & 1u, is_d = (desc >> 11) & 1u;
    if (is_d) fp_cmp_d(c, (int)n, (int)m, (int)zero);
    else      fp_cmp_s(c, (int)n, (int)m, (int)zero);
}

ACNH_HOT void fp_cmp_p(Cpu *c, uint32_t desc) {
    uint32_t n = desc & 31u, m = (desc >> 5) & 31u;
    uint32_t zero = (desc >> 10) & 1u, is_d = (desc >> 11) & 1u;
    if (__builtin_expect(!is_d && (c->fpcr & FPCR_FZ) == 0ull, 1)) {
        float a = v_getf32(&c->v[n], 0);
        float b = zero ? 0.0f : v_getf32(&c->v[m], 0);
        c->nzcv = (a == b) ? 0x60000000ull
                : (a <  b) ? 0x80000000ull
                : (a >  b) ? 0x20000000ull
                           : 0x30000000ull;
        return;
    }
    TAIL_CALL(fp_cmp_p_slow(c, desc));
}

void fp_dp1_p(Cpu *c, uint32_t desc) {
    int d = (int)(desc & 31u), n = (int)((desc >> 5) & 31u);
    int opc = (int)((desc >> 10) & 15u), is_d = (int)((desc >> 14) & 1u);
    if (is_d) fp_dp1_d(c, opc, d, n);
    else      fp_dp1_s(c, opc, d, n);
}

void v_bin_p(Cpu *c, uint32_t desc) {
    int d = (int)(desc & 31u), n = (int)((desc >> 5) & 31u), m = (int)((desc >> 10) & 31u);
    int sz = (int)((desc >> 15) & 3u), Q = (int)((desc >> 17) & 1u), op = (int)((desc >> 18) & 63u);
    v_bin(c, op, Q, sz, d, n, m);
}

// ---- Compact cross-RPL / indirect branch & call dispatch helpers (2-way inline dcache, 1 probe total!)
uint32_t rt_current_core(const Cpu *c) {
    const KThread *kt = (const KThread *)c->thread;
    return kt ? (uint32_t)kt->core : 0u;
}

ACNH_ALWAYS_INLINE void rt_dispatch_fast(Cpu *c, uint32_t a32) {
    if (__builtin_expect(a32 != 0u, 1)) {
#if CPU_HAS_INLINE_DCACHE
        CpuDcacheSlot *slot = cpu_dcache_slot(c);
        DispatchCacheEntry *dc = (DispatchCacheEntry *)slot->dcache;
        uint32_t mask = slot->dcache_mask;
        if (__builtin_expect(dc == NULL, 0)) {
            KThread *kt = (KThread *)c->thread;
            if (__builtin_expect(kt == NULL || kt->dcache == NULL, 0)) {
                TAIL_CALL(rt_dispatch_miss(c));
            }
            dc = kt->dcache;
            mask = kt->dcache_mask;
            slot->dcache = dc;
            slot->dcache_mask = mask;
        }
        uint32_t h = dcache_hash(a32, mask);
        DispatchCacheEntry *e = &dc[h];
        if (__builtin_expect(e[0].addr == a32, 1)) {
            TAIL_CALL(e[0].fn(c));
        }
        if (__builtin_expect(e[1].addr == a32, 1)) {
            TAIL_CALL(e[1].fn(c));
        }
#else
        KThread *kt = (KThread *)c->thread;
        if (__builtin_expect(kt != NULL && kt->dcache != NULL, 1)) {
            uint32_t h = dcache_hash(a32, kt->dcache_mask);
            DispatchCacheEntry *e = &kt->dcache[h];
            if (__builtin_expect(e[0].addr == a32, 1)) {
                TAIL_CALL(e[0].fn(c));
            }
            if (__builtin_expect(e[1].addr == a32, 1)) {
                TAIL_CALL(e[1].fn(c));
            }
        }
#endif
    }
    TAIL_CALL(rt_dispatch_miss(c));
}

ACNH_HOT void rt_call(Cpu *c, uint32_t target, uint32_t lr) {
    c->x[30] = (uint64_t)lr;
    c->pc = (uint64_t)target;
    TAIL_CALL(rt_dispatch_fast(c, target));
}

// Pure 2-way inline dcache-first indirect call/branch helpers (zero Bloom / zero mullw / zero stack frame).
// Cold misses tail-call rt_dispatch_miss -> acnh.rpx:dispatch_slow (single dcache probe total!),
// which resolves all 18 NSO-verified tiny leaves to compact `.text.hot` GuestFns and caches them in dcache.
ACNH_HOT void rt_blr(Cpu *c, int rn, uint32_t lr) {
    c->x[30] = (uint64_t)lr;
    uint64_t tgt = (rn == 31) ? 0ull : c->x[rn];
    if (__builtin_expect((uint32_t)tgt == 0x010019c0u && (uint32_t)(tgt >> 32) == 0u, 0)) {
        return;
    }
    c->pc = tgt;
    if (__builtin_expect((uint32_t)(tgt >> 32) == 0u, 1)) {
        TAIL_CALL(rt_dispatch_fast(c, (uint32_t)tgt));
    }
    TAIL_CALL(rt_dispatch_miss(c));
}

ACNH_HOT void rt_tail(Cpu *c, uint32_t target) {
    c->pc = (uint64_t)target;
    TAIL_CALL(rt_dispatch_fast(c, target));
}

ACNH_HOT void rt_br(Cpu *c, int rn) {
    uint64_t tgt = (rn == 31) ? 0ull : c->x[rn];
    if (__builtin_expect((uint32_t)tgt == 0x010019c0u && (uint32_t)(tgt >> 32) == 0u, 0)) {
        return;
    }
    c->pc = tgt;
    if (__builtin_expect((uint32_t)(tgt >> 32) == 0u, 1)) {
        TAIL_CALL(rt_dispatch_fast(c, (uint32_t)tgt));
    }
    TAIL_CALL(rt_dispatch_miss(c));
}

// ============================================================================
// Direct acnh_rt.rpl fast leaf math exports (<= 2 ULP minimax, zero hook table!)
// Eliminates 1,900+ cold rt_call -> PLT -> rt_br double-dispatches in main_p0..8.
// ============================================================================

static inline float simd_fast_qnan_f32(void) {
    uint32_t u = 0x7FC00000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static inline float simd_fast_copysign_mag_f32(float mag, float sign_src) {
    uint32_t um, us;
    memcpy(&um, &mag, 4);
    memcpy(&us, &sign_src, 4);
    um = (um & 0x7FFFFFFFu) | (us & 0x80000000u);
    float r;
    memcpy(&r, &um, 4);
    return r;
}

static inline float simd_fast_sqrtf_pos(float z) {
#ifdef __WIIU__
    // PPC750CL hardware frsqrte (5-bit est) + 3 double NR steps -> < 0.51 ULP, zero libm call!
    double zd = (double)z;
    double y;
    __asm__("frsqrte %0, %1" : "=f"(y) : "f"(zd));
    double hz = 0.5 * zd;
    y = y * (1.5 - hz * y * y);
    y = y * (1.5 - hz * y * y);
    y = y * (1.5 - hz * y * y);
    return (float)(zd * y);
#else
    return sqrtf(z);
#endif
}

// 86-bit Cody-Waite range reduction by pi/2 for |x| < 1048576.0f (|k| < 2^20)
static inline int32_t simd_fast_trig_reduce(float x, float *out_r) {
    const double INV_PIO2 =  6.36619772367581382e-01; // 2 / pi
    const double PIO2_HI  =  1.57079632673412561e+00; // 0x1.921fb54400000p+0
    const double PIO2_LO  =  6.07710050650619225e-11; // 0x1.0b4611a626331p-34
    double xd = (double)x;
    double fn = xd * INV_PIO2;
    int32_t k = (int32_t)((fn >= 0.0) ? (fn + 0.5) : (fn - 0.5));
    double kd = (double)k;
    double rd = (xd - kd * PIO2_HI) - kd * PIO2_LO;
    *out_r = (float)rd;
    return k;
}

static inline float simd_fast_sin_poly(float r, float r2) {
    const float S1 = -1.666666664e-01f;
    const float S2 =  8.333329309e-03f;
    const float S3 = -1.983931326e-04f;
    const float S4 =  2.718128930e-06f;
    float p = S1 + r2 * (S2 + r2 * (S3 + r2 * S4));
    return r + (r * r2) * p;
}

static inline float simd_fast_cos_poly(float r2) {
    const float C1 =  4.166666662e-02f;
    const float C2 = -1.388888348e-03f;
    const float C3 =  2.479945481e-05f;
    const float C4 = -2.720535733e-07f;
    float p = C1 + r2 * (C2 + r2 * (C3 + r2 * C4));
    return (1.0f - 0.5f * r2) + (r2 * r2) * p;
}

static inline float simd_fast_asin_poly(float x, float z) {
    const float P0 =  1.666666001e-01f;
    const float P1 =  7.500503129e-02f;
    const float P2 =  4.451711503e-02f;
    const float P3 =  3.180671002e-02f;
    const float P4 =  1.444144626e-02f;
    const float P5 =  3.751350529e-02f;
    float p = P0 + z * (P1 + z * (P2 + z * (P3 + z * (P4 + z * P5))));
    return x + (x * z) * p;
}

ACNH_HOT void rt_fast_sqrtf(Cpu *c) {
    float x = v_getf32(&c->v[0], 0);
    uint32_t ux;
    memcpy(&ux, &x, 4);
    float r;
    if (__builtin_expect(ux > 0u && ux < 0x7F800000u, 1)) {
        r = simd_fast_sqrtf_pos(x);
    } else if ((ux & 0x7FFFFFFFu) == 0u || ux == 0x7F800000u) {
        r = x;
    } else {
        r = simd_fast_qnan_f32();
    }
    hot_v_setf32(c, 0, r);
}

ACNH_HOT void rt_fast_sinf(Cpu *c) {
    float x = v_getf32(&c->v[0], 0);
    float r_out;
    if (x == 0.0f) {
        r_out = x;
    } else if (__builtin_expect(fabsf(x) < 1048576.0f, 1)) {
        float r;
        int32_t k = simd_fast_trig_reduce(x, &r);
        float r2 = r * r;
        float y = (k & 1) ? simd_fast_cos_poly(r2) : simd_fast_sin_poly(r, r2);
        r_out = (k & 2) ? -y : y;
    } else {
        uint32_t ux;
        memcpy(&ux, &x, 4);
        r_out = ((ux & 0x7F800000u) == 0x7F800000u) ? simd_fast_qnan_f32() : sinf(x);
    }
    hot_v_setf32(c, 0, r_out);
}

ACNH_HOT void rt_fast_cosf(Cpu *c) {
    float x = v_getf32(&c->v[0], 0);
    float r_out;
    if (x == 0.0f) {
        r_out = 1.0f;
    } else if (__builtin_expect(fabsf(x) < 1048576.0f, 1)) {
        float r;
        int32_t k = simd_fast_trig_reduce(x, &r);
        float r2 = r * r;
        float y = (k & 1) ? simd_fast_sin_poly(r, r2) : simd_fast_cos_poly(r2);
        r_out = ((k + 1) & 2) ? -y : y;
    } else {
        uint32_t ux;
        memcpy(&ux, &x, 4);
        r_out = ((ux & 0x7F800000u) == 0x7F800000u) ? simd_fast_qnan_f32() : cosf(x);
    }
    hot_v_setf32(c, 0, r_out);
}

ACNH_HOT void rt_fast_acosf(Cpu *c) {
    float x = v_getf32(&c->v[0], 0);
    float ax = fabsf(x);
    float r_out;
    if (__builtin_expect(!(ax <= 1.0f), 0)) {
        r_out = simd_fast_qnan_f32();
    } else if (ax <= 0.5f) {
        float y = simd_fast_asin_poly(ax, ax * ax);
        float sy = simd_fast_copysign_mag_f32(y, x);
        r_out = (float)(1.57079632679489661923 - (double)sy);
    } else {
        float z = 0.5f * (1.0f - ax);
        float s = (z > 0.0f) ? simd_fast_sqrtf_pos(z) : 0.0f;
        float p = simd_fast_asin_poly(s, z);
        r_out = (x >= 0.0f) ? (2.0f * p) : (float)(3.14159265358979323846 - 2.0 * (double)p);
    }
    hot_v_setf32(c, 0, r_out);
}
