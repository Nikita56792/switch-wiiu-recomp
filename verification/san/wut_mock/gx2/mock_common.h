// Minimal GX2 type, constant, and stub declarations for host TSan/ASan/UBSan compilation.
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <coreinit/time.h>

typedef uint32_t GX2Bool;
#define GX2_FALSE   0u
#define GX2_TRUE    1u
#define GX2_DISABLE 0u
#define GX2_ENABLE  1u

#define GX2_COMMAND_BUFFER_ALIGNMENT 64u
#define GX2_CONTEXT_STATE_ALIGNMENT  256u
#define GX2_SCAN_BUFFER_ALIGNMENT    4096u
#define GX2_VERTEX_BUFFER_ALIGNMENT  64u
#define GX2_UNIFORM_BLOCK_ALIGNMENT  256u

#define GX2_INIT_END                0u
#define GX2_INIT_CMD_BUF_BASE       1u
#define GX2_INIT_CMD_BUF_POOL_SIZE  2u
#define GX2_INIT_ARGC               7u
#define GX2_INIT_ARGV               8u

typedef enum GX2EventType {
    GX2_EVENT_TYPE_FLIP = 2,
} GX2EventType;
typedef void (*GX2EventCallbackFunction)(GX2EventType type, void *data);

typedef enum GX2SurfaceDim {
    GX2_SURFACE_DIM_TEXTURE_2D = 1,
} GX2SurfaceDim;

typedef enum GX2SurfaceFormat {
    GX2_SURFACE_FORMAT_UNORM_R8                = 0x0001u,
    GX2_SURFACE_FORMAT_UNORM_R8_G8             = 0x0007u,
    GX2_SURFACE_FORMAT_UNORM_R8_G8_B8_A8       = 0x001Au,
    GX2_SURFACE_FORMAT_SRGB_R8_G8_B8_A8        = 0x041Au,
    GX2_SURFACE_FORMAT_UNORM_R24_X8            = 0x0011u,
    GX2_SURFACE_FORMAT_UNORM_R10_G10_B10_A2    = 0x0019u,
    GX2_SURFACE_FORMAT_FLOAT_R11_G11_B10       = 0x0816u,
    GX2_SURFACE_FORMAT_FLOAT_R16_G16_B16_A16   = 0x0823u,
    GX2_SURFACE_FORMAT_FLOAT_R16               = 0x0806u,
    GX2_SURFACE_FORMAT_FLOAT_R32               = 0x080Eu,
    GX2_SURFACE_FORMAT_FLOAT_D24_S8            = 0x0811u,
    GX2_SURFACE_FORMAT_UNORM_R16               = 0x0005u,
    GX2_SURFACE_FORMAT_UINT_R32_G32_B32_A32    = 0x0122u,
    GX2_SURFACE_FORMAT_SINT_R32_G32_B32_A32    = 0x0322u,
    GX2_SURFACE_FORMAT_UINT_R16_G16_B16_A16    = 0x011Fu,
    GX2_SURFACE_FORMAT_SINT_R16_G16_B16_A16    = 0x031Fu,
    GX2_SURFACE_FORMAT_UNORM_BC4               = 0x0034u,
} GX2SurfaceFormat;

typedef enum GX2AAMode {
    GX2_AA_MODE1X = 0,
} GX2AAMode;

typedef enum GX2SurfaceUse {
    GX2_SURFACE_USE_TEXTURE                 = 1u,
    GX2_SURFACE_USE_COLOR_BUFFER            = 2u,
    GX2_SURFACE_USE_DEPTH_BUFFER            = 4u,
    GX2_SURFACE_USE_SCAN_BUFFER             = 8u,
    GX2_SURFACE_USE_TEXTURE_COLOR_BUFFER_TV = 11u,
} GX2SurfaceUse;

typedef enum GX2TileMode {
    GX2_TILE_MODE_DEFAULT = 0,
} GX2TileMode;

typedef enum GX2InvalidateMode {
    GX2_INVALIDATE_MODE_CPU_ATTRIBUTE_BUFFER = 1u << 0,
    GX2_INVALIDATE_MODE_TEXTURE              = 1u << 1,
    GX2_INVALIDATE_MODE_UNIFORM_BLOCK        = 1u << 2,
    GX2_INVALIDATE_MODE_COLOR_BUFFER         = 1u << 5,
    GX2_INVALIDATE_MODE_DEPTH_BUFFER         = 1u << 6,
    GX2_INVALIDATE_MODE_CPU                  = 1u << 7,
} GX2InvalidateMode;

typedef uint32_t GX2AttribFormat;
typedef uint32_t GX2EndianSwapMode;
typedef uint32_t GX2ChannelMask;
typedef uint32_t GX2TVScanMode;
typedef uint32_t GX2DrcRenderMode;
typedef uint32_t GX2TVRenderMode;
typedef uint32_t GX2BufferingMode;
typedef uint32_t GX2AspectRatio;
typedef uint32_t GX2RenderTarget;
typedef uint32_t GX2CompareFunction;
typedef uint32_t GX2ShaderMode;
typedef uint32_t GX2FrontFace;
typedef uint32_t GX2PolygonMode;
typedef uint32_t GX2AlphaToMaskMode;
typedef uint32_t GX2LogicOp;
typedef uint32_t GX2PrimitiveMode;
typedef uint32_t GX2ScanTarget;
typedef uint32_t GX2TexClampMode;
typedef uint32_t GX2TexXYFilterMode;
typedef uint32_t GX2TexZFilterMode;
typedef uint32_t GX2TexMipFilterMode;

#define GX2_TV_SCAN_MODE_576I             0u
#define GX2_TV_SCAN_MODE_480I             1u
#define GX2_TV_SCAN_MODE_480P             2u
#define GX2_TV_SCAN_MODE_720P             3u
#define GX2_ASPECT_RATIO_4_3              0u
#define GX2_ASPECT_RATIO_16_9             1u
#define GX2_TV_RENDER_MODE_STANDARD_480P  1u
#define GX2_TV_RENDER_MODE_WIDE_480P      2u
#define GX2_TV_RENDER_MODE_WIDE_720P      3u
#define GX2_DRC_RENDER_MODE_DISABLED      0u
#define GX2_DRC_RENDER_MODE_SINGLE        1u
#define GX2_BUFFERING_MODE_DOUBLE         2u
#define GX2_TEX_CLAMP_MODE_CLAMP          0u
#define GX2_TEX_XY_FILTER_MODE_LINEAR     1u
#define GX2_TEX_Z_FILTER_MODE_NONE        0u
#define GX2_TEX_MIP_FILTER_MODE_NONE      0u
#define GX2_RENDER_TARGET_0               0u
#define GX2_COMPARE_FUNC_ALWAYS           7u
#define GX2_SHADER_MODE_UNIFORM_BLOCK     1u
#define GX2_SQ_SEL_R                      0u
#define GX2_SQ_SEL_G                      1u
#define GX2_SQ_SEL_B                      2u
#define GX2_SQ_SEL_A                      3u
#define GX2_COMP_MAP(r, g, b, a) \
    ((((uint32_t)(r)) << 24) | (((uint32_t)(g)) << 16) | (((uint32_t)(b)) << 8) | ((uint32_t)(a)))
#define GX2_FRONT_FACE_CCW                0u
#define GX2_POLYGON_MODE_TRIANGLE         0u
#define GX2_ALPHA_TO_MASK_MODE_NON_DITHERED 0u
#define GX2_LOGIC_OP_COPY                 0u
#define GX2_CHANNEL_MASK_RGBA             0xFu
#define GX2_PRIMITIVE_MODE_TRIANGLES      4u
#define GX2_SCAN_TARGET_TV                1u
#define GX2_SCAN_TARGET_DRC               4u

typedef struct GX2ContextState {
    uint32_t pad[16];
} GX2ContextState;

typedef struct GX2Surface {
    GX2SurfaceDim    dim;
    uint32_t         width;
    uint32_t         height;
    uint32_t         depth;
    uint32_t         mipLevels;
    GX2SurfaceFormat format;
    GX2AAMode        aa;
    GX2SurfaceUse    use;
    uint32_t         imageSize;
    void            *image;
    uint32_t         mipmapSize;
    void            *mipmaps;
    GX2TileMode      tileMode;
    uint32_t         swizzle;
    uint32_t         alignment;
    uint32_t         pitch;
} GX2Surface;

typedef struct GX2ColorBuffer {
    GX2Surface surface;
    uint32_t   viewMip;
    uint32_t   viewFirstSlice;
    uint32_t   viewNumSlices;
    uint32_t   regs[5];
} GX2ColorBuffer;

typedef struct GX2DepthBuffer {
    GX2Surface surface;
    uint32_t   viewMip;
    uint32_t   viewFirstSlice;
    uint32_t   viewNumSlices;
    float      depthClear;
    uint32_t   stencilClear;
    uint32_t   regs[7];
} GX2DepthBuffer;

typedef struct GX2Texture {
    GX2Surface surface;
    uint32_t   viewFirstMip;
    uint32_t   viewNumMips;
    uint32_t   viewFirstSlice;
    uint32_t   viewNumSlices;
    uint32_t   compMap;
    uint32_t   regs[5];
} GX2Texture;

typedef struct GX2Sampler {
    uint32_t regs[3];
} GX2Sampler;

typedef struct GX2VertexShader { int dummy; } GX2VertexShader;
typedef struct GX2PixelShader  { int dummy; } GX2PixelShader;
typedef struct GX2FetchShader  { int dummy; } GX2FetchShader;

// Timestamp / flush / sync functions implemented by the test harness
void   GX2Flush(void);
void   GX2DrawDone(void);
OSTime GX2GetLastSubmittedTimeStamp(void);
OSTime GX2GetRetiredTimeStamp(void);
void   GX2WaitTimeStamp(OSTime time);
void   GX2WaitForVsync(void);

static inline void GX2Init(uint32_t *attribs) { (void)attribs; }
static inline void GX2Shutdown(void) {}
static inline void GX2SetEventCallback(GX2EventType type, GX2EventCallbackFunction cb, void *user) {
    (void)type; (void)cb; (void)user;
}
static inline void GX2SetupContextStateEx(GX2ContextState *s, GX2Bool b) { (void)s; (void)b; }
static inline void GX2SetContextState(GX2ContextState *s) { (void)s; }
static inline GX2TVScanMode GX2GetSystemTVScanMode(void) { return GX2_TV_SCAN_MODE_720P; }
static inline GX2DrcRenderMode GX2GetSystemDRCMode(void) { return GX2_DRC_RENDER_MODE_DISABLED; }
static inline GX2AspectRatio GX2GetSystemTVAspectRatio(void) { return GX2_ASPECT_RATIO_16_9; }
static inline void GX2CalcTVSize(GX2TVRenderMode m, GX2SurfaceFormat f, GX2BufferingMode b,
                                 uint32_t *sz, uint32_t *unk) {
    (void)m; (void)f; (void)b;
    if (sz)  *sz  = 4096u;
    if (unk) *unk = 0u;
}
static inline void GX2SetTVBuffer(void *buf, uint32_t sz, GX2TVRenderMode m,
                                  GX2SurfaceFormat f, GX2BufferingMode b) {
    (void)buf; (void)sz; (void)m; (void)f; (void)b;
}
static inline void GX2SetTVScale(uint32_t w, uint32_t h) { (void)w; (void)h; }
static inline void GX2SetTVEnable(GX2Bool e) { (void)e; }
static inline void GX2CalcDRCSize(GX2DrcRenderMode m, GX2SurfaceFormat f, GX2BufferingMode b,
                                  uint32_t *sz, uint32_t *unk) {
    (void)m; (void)f; (void)b;
    if (sz)  *sz  = 4096u;
    if (unk) *unk = 0u;
}
static inline void GX2SetDRCBuffer(void *buf, uint32_t sz, GX2DrcRenderMode m,
                                   GX2SurfaceFormat f, GX2BufferingMode b) {
    (void)buf; (void)sz; (void)m; (void)f; (void)b;
}
static inline void GX2SetDRCScale(uint32_t w, uint32_t h) { (void)w; (void)h; }
static inline void GX2SetDRCEnable(GX2Bool e) { (void)e; }
static inline void GX2CalcSurfaceSizeAndAlignment(GX2Surface *s) {
    s->imageSize = 4096u;
    s->alignment = 256u;
    s->pitch     = s->width ? s->width : 64u;
}
static inline void GX2InitColorBufferRegs(GX2ColorBuffer *cb) { (void)cb; }
static inline void GX2InitDepthBufferRegs(GX2DepthBuffer *db) { (void)db; }
static inline void GX2InitDepthBufferHiZEnable(GX2DepthBuffer *db, GX2Bool e) { (void)db; (void)e; }
static inline void GX2InitTextureRegs(GX2Texture *t) { (void)t; }
static inline void GX2Invalidate(GX2InvalidateMode m, void *p, uint32_t sz) {
    (void)m; (void)p; (void)sz;
}
static inline void GX2InitSampler(GX2Sampler *s, GX2TexClampMode c, GX2TexXYFilterMode f) {
    (void)s; (void)c; (void)f;
}
static inline void GX2InitSamplerLOD(GX2Sampler *s, float a, float b, float c) {
    (void)s; (void)a; (void)b; (void)c;
}
static inline void GX2InitSamplerZMFilter(GX2Sampler *s, GX2TexZFilterMode z, GX2TexMipFilterMode m) {
    (void)s; (void)z; (void)m;
}
static inline void GX2SetColorBuffer(GX2ColorBuffer *cb, GX2RenderTarget rt) { (void)cb; (void)rt; }
static inline void GX2SetDepthBuffer(GX2DepthBuffer *db) { (void)db; }
static inline void GX2SetDepthOnlyControl(GX2Bool a, GX2Bool b, GX2CompareFunction f) {
    (void)a; (void)b; (void)f;
}
static inline void GX2SetViewport(float x, float y, float w, float h, float n, float f) {
    (void)x; (void)y; (void)w; (void)h; (void)n; (void)f;
}
static inline void GX2SetScissor(uint32_t x, uint32_t y, uint32_t w, uint32_t h) {
    (void)x; (void)y; (void)w; (void)h;
}
static inline void GX2SetRasterizerClipControlHalfZ(GX2Bool a, GX2Bool b, GX2Bool c) {
    (void)a; (void)b; (void)c;
}
static inline void GX2SetShaderModeEx(GX2ShaderMode m, uint32_t a, uint32_t b, uint32_t c,
                                      uint32_t d, uint32_t e, uint32_t f) {
    (void)m; (void)a; (void)b; (void)c; (void)d; (void)e; (void)f;
}
static inline void GX2SetSwapInterval(uint32_t i) { (void)i; }
static inline void GX2SetPolygonControl(GX2FrontFace ff, GX2Bool cf, GX2Bool cb, GX2Bool pm,
                                        GX2PolygonMode pmf, GX2PolygonMode pmb,
                                        GX2Bool pof, GX2Bool pob, GX2Bool por) {
    (void)ff; (void)cf; (void)cb; (void)pm; (void)pmf; (void)pmb; (void)pof; (void)pob; (void)por;
}
static inline void GX2SetAlphaTest(GX2Bool e, GX2CompareFunction f, float r) {
    (void)e; (void)f; (void)r;
}
static inline void GX2SetAlphaToMask(GX2Bool e, GX2AlphaToMaskMode m) { (void)e; (void)m; }
static inline void GX2SetColorControl(GX2LogicOp op, uint8_t b, GX2Bool a, GX2Bool c) {
    (void)op; (void)b; (void)a; (void)c;
}
static inline void GX2SetTargetChannelMasks(GX2ChannelMask m0, GX2ChannelMask m1,
                                            GX2ChannelMask m2, GX2ChannelMask m3,
                                            GX2ChannelMask m4, GX2ChannelMask m5,
                                            GX2ChannelMask m6, GX2ChannelMask m7) {
    (void)m0; (void)m1; (void)m2; (void)m3; (void)m4; (void)m5; (void)m6; (void)m7;
}
static inline void GX2SetFetchShader(GX2FetchShader *fs) { (void)fs; }
static inline void GX2SetVertexShader(GX2VertexShader *vs) { (void)vs; }
static inline void GX2SetPixelShader(GX2PixelShader *ps) { (void)ps; }
static inline void GX2SetAttribBuffer(uint32_t i, uint32_t sz, uint32_t st, void *b) {
    (void)i; (void)sz; (void)st; (void)b;
}
static inline void GX2SetPixelUniformBlock(uint32_t l, uint32_t sz, const void *b) {
    (void)l; (void)sz; (void)b;
}
static inline void GX2SetPixelTexture(const GX2Texture *t, uint32_t u) { (void)t; (void)u; }
static inline void GX2SetPixelSampler(const GX2Sampler *s, uint32_t u) { (void)s; (void)u; }
static inline void GX2DrawEx(GX2PrimitiveMode m, uint32_t c, uint32_t o, uint32_t n) {
    (void)m; (void)c; (void)o; (void)n;
}
static inline void GX2CopySurface(GX2Surface *s, uint32_t sm, uint32_t ss,
                                  GX2Surface *d, uint32_t dm, uint32_t ds) {
    (void)s; (void)sm; (void)ss; (void)d; (void)dm; (void)ds;
}
static inline void GX2CopyColorBufferToScanBuffer(const GX2ColorBuffer *cb, GX2ScanTarget t) {
    (void)cb; (void)t;
}
static inline void GX2GetSwapStatus(uint32_t *sc, uint32_t *fc, OSTime *lf, OSTime *lv) {
    if (sc) *sc = 1u;
    if (fc) *fc = 1u;
    if (lf) *lf = 1;
    if (lv) *lv = 1;
}
static inline void GX2SwapScanBuffers(void) {}
