// GPU kernels for Qwen4-35B-A3B, tuned for a Blackwell laptop part (36 SMs, 8 GB).
// Every activation is f32 and laid out [token][feature]. See AGENTS.md for the shapes.
#include <cuda_fp16.h>
#include <stdint.h>
typedef unsigned long long u64;
typedef uint32_t u32;
#define K extern "C" __global__ void
#define DEV static __device__ __forceinline__

DEV float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
DEV float silu(float x) { return x * sigm(x); }
DEV float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
DEV float bf(uint16_t v) { return __uint_as_float((u32)v << 16); }

// ---------------------------------------------------------------- weight formats
// Each format yields the 8 weights [i, i+8) of a row; `d` points at the data, `s` at the f16 scales.
struct Q8 { // int8 rows, one f16 scale per 32
    static const int U = 32;
    template <int G> DEV void acc(const void* d, const void* s, int nin, int row, int c, const float* x, int ldx, float* a) {
        const int2* p = (const int2*)((const char*)d + (size_t)row * nin + c * 32);
        float sc = __half2float(((const __half*)s)[(size_t)row * (nin / 32) + c]);
        float t[G]; for (int g = 0; g < G; g++) t[g] = 0;
        int4 w0 = *(const int4*)p, w1 = *(const int4*)(p + 2);
        int w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        for (int i = 0; i < 8; i++) {
            float f0 = (float)(int8_t)(w[i]), f1 = (float)(int8_t)(w[i] >> 8), f2 = (float)(int8_t)(w[i] >> 16), f3 = (float)(w[i] >> 24);
            for (int g = 0; g < G; g++) { float4 v = *(const float4*)(x + g * ldx + c * 32 + i * 4); t[g] += f0 * v.x + f1 * v.y + f2 * v.z + f3 * v.w; }
        }
        for (int g = 0; g < G; g++) a[g] += t[g] * sc;
    }
};
struct Q4 { // Q4_0 split into nibbles (16 bytes per 32 weights) and f16 scales
    static const int U = 32;
    template <int G> DEV void acc(const void* d, const void* s, int nin, int row, int c, const float* x, int ldx, float* a) {
        int4 w0 = *(const int4*)((const char*)d + (size_t)row * (nin / 2) + c * 16);
        float sc = __half2float(((const __half*)s)[(size_t)row * (nin / 32) + c]);
        int w[4] = {w0.x, w0.y, w0.z, w0.w};
        float t[G]; for (int g = 0; g < G; g++) t[g] = 0;
        for (int hi = 0; hi < 2; hi++) for (int i = 0; i < 4; i++) {
            u32 q = ((u32)w[i] >> (4 * hi)) & 0x0f0f0f0fu;
            float f0 = (float)(int)(q & 255) - 8, f1 = (float)(int)((q >> 8) & 255) - 8, f2 = (float)(int)((q >> 16) & 255) - 8, f3 = (float)(int)(q >> 24) - 8;
            for (int g = 0; g < G; g++) { float4 v = *(const float4*)(x + g * ldx + c * 32 + hi * 16 + i * 4); t[g] += f0 * v.x + f1 * v.y + f2 * v.z + f3 * v.w; }
        }
        for (int g = 0; g < G; g++) a[g] += t[g] * sc;
    }
};
struct B16 {
    static const int U = 8;
    template <int G> DEV void acc(const void* d, const void*, int nin, int row, int c, const float* x, int ldx, float* a) {
        int4 w0 = *(const int4*)((const uint16_t*)d + (size_t)row * nin + c * 8);
        u32 w[4] = {(u32)w0.x, (u32)w0.y, (u32)w0.z, (u32)w0.w};
        for (int g = 0; g < G; g++) {
            float4 v0 = *(const float4*)(x + g * ldx + c * 8), v1 = *(const float4*)(x + g * ldx + c * 8 + 4);
            a[g] += __uint_as_float(w[0] << 16) * v0.x + __uint_as_float(w[0] & 0xffff0000u) * v0.y + __uint_as_float(w[1] << 16) * v0.z + __uint_as_float(w[1] & 0xffff0000u) * v0.w
                  + __uint_as_float(w[2] << 16) * v1.x + __uint_as_float(w[2] & 0xffff0000u) * v1.y + __uint_as_float(w[3] << 16) * v1.z + __uint_as_float(w[3] & 0xffff0000u) * v1.w;
        }
    }
};
struct F32 {
    static const int U = 4;
    template <int G> DEV void acc(const void* d, const void*, int nin, int row, int c, const float* x, int ldx, float* a) {
        float4 w = *(const float4*)((const float*)d + (size_t)row * nin + c * 4);
        for (int g = 0; g < G; g++) { float4 v = *(const float4*)(x + g * ldx + c * 4); a[g] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w; }
    }
};

// y[g][row] = mul * W[row] . x[g], one warp per row, G tokens share one pass over the weights.
// Rows below nsilu go through SiLU. Q8 rows of 256 use 8 lanes only, which is fine: they are latency bound.
template <class W, int G> DEV void mm_body(const void* d, const void* s, const float* x, float* y, int nin, int nout, int ldx, int ldy, float mul, int nsilu) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (row >= nout) return;
    float a[G]; for (int g = 0; g < G; g++) a[g] = 0;
    for (int c = lane; c < nin / W::U; c += 32) W::template acc<G>(d, s, nin, row, c, x, ldx, a);
    for (int g = 0; g < G; g++) {
        float v = wsum(a[g]) * mul;
        if (lane == 0) y[g * ldy + row] = row < nsilu ? silu(v) : v;
    }
}
#define MM(name, W) \
    K name##_1(const void* d, const void* s, const float* x, float* y, int nin, int nout, int ldx, int ldy, float mul, int ns) { mm_body<W, 1>(d, s, x, y, nin, nout, ldx, ldy, mul, ns); } \
    K name##_2(const void* d, const void* s, const float* x, float* y, int nin, int nout, int ldx, int ldy, float mul, int ns) { mm_body<W, 2>(d, s, x, y, nin, nout, ldx, ldy, mul, ns); } \
    K name##_3(const void* d, const void* s, const float* x, float* y, int nin, int nout, int ldx, int ldy, float mul, int ns) { mm_body<W, 3>(d, s, x, y, nin, nout, ldx, ldy, mul, ns); } \
    K name##_4(const void* d, const void* s, const float* x, float* y, int nin, int nout, int ldx, int ldy, float mul, int ns) { mm_body<W, 4>(d, s, x, y, nin, nout, ldx, ldy, mul, ns); }
MM(mm_q8, Q8) MM(mm_q4, Q4) MM(mm_bf, B16) MM(mm_f32, F32)

// ---------------------------------------------------------------- helpers for the cuBLAS (large batch) path
K to_f16(const float* x, __half* y, u64 n) { for (u64 i = blockIdx.x * 256ull + threadIdx.x; i < n; i += (u64)gridDim.x * 256) y[i] = __float2half(x[i]); }
K dq_q8(const int8_t* d, const __half* s, __half* y, u64 n) { for (u64 i = blockIdx.x * 256ull + threadIdx.x; i < n; i += (u64)gridDim.x * 256) y[i] = __float2half(d[i] * __half2float(s[i / 32])); }
K dq_q4(const uint8_t* d, const __half* s, __half* y, u64 n) {
    for (u64 i = blockIdx.x * 256ull + threadIdx.x; i < n; i += (u64)gridDim.x * 256) {
        u64 b = i / 32; int k = i % 32; int q = (d[b * 16 + k % 16] >> (k >= 16 ? 4 : 0)) & 15;
        y[i] = __float2half((q - 8) * __half2float(s[b]));
    }
}
K dq_bf(const uint16_t* d, const void*, __half* y, u64 n) { for (u64 i = blockIdx.x * 256ull + threadIdx.x; i < n; i += (u64)gridDim.x * 256) y[i] = __float2half(bf(d[i])); }
K dq_f32(const float* d, const void*, __half* y, u64 n) { for (u64 i = blockIdx.x * 256ull + threadIdx.x; i < n; i += (u64)gridDim.x * 256) y[i] = __float2half(d[i]); }
K silu_rows(float* y, int ldy, int nsilu, int T) {
    int t = blockIdx.x; for (int i = threadIdx.x; i < nsilu; i += 256) y[(size_t)t * ldy + i] = silu(y[(size_t)t * ldy + i]);
}

// ---------------------------------------------------------------- hyper-connections
// res += (out + out2) * 2*sigmoid(inj), then xn = rmsnorm(res) * gamma. One block per (token, stream).
K hc_norm(float* res, const float* out, const float* out2, const float* inj, int ldi, const float* gamma, float* xn, int do_norm) {
    __shared__ float sq[8];
    int t = blockIdx.x / 4, c = blockIdx.x % 4, th = threadIdx.x;
    float* r = res + ((size_t)t * 4 + c) * 2048;
    float w = out ? 2.0f * sigm(inj[(size_t)t * ldi + c]) : 0.0f, v[8], q = 0;
    for (int i = 0; i < 8; i++) {
        int k = i * 256 + th; v[i] = r[k];
        if (out) { float o = out[(size_t)t * 2048 + k]; if (out2) o += out2[(size_t)t * 2048 + k]; v[i] += o * w; r[k] = v[i]; }
        q += v[i] * v[i];
    }
    if (!do_norm) return;
    q = wsum(q); if (th % 32 == 0) sq[th / 32] = q;
    __syncthreads();
    q = 0; for (int i = 0; i < 8; i++) q += sq[i];
    float n = rsqrtf(q / 2048 + 1e-6f);
    float* o = xn + ((size_t)t * 4 + c) * 2048; const float* g = gamma + c * 2048;
    for (int i = 0; i < 8; i++) { int k = i * 256 + th; o[k] = v[i] * n * g[k]; }
}
K hc_mix(const float* xn, const float* gate, float* out) {
    size_t t = blockIdx.x;
    for (int k = threadIdx.x; k < 2048; k += 256) {
        float a = 0; for (int c = 0; c < 4; c++) { size_t j = t * 8192 + c * 2048 + k; a += xn[j] * sigm(gate[j]); }
        out[t * 2048 + k] = a * 0.25f;
    }
}
K hc_init(const float* e, float* res) { size_t t = blockIdx.x; for (int k = threadIdx.x; k < 8192; k += 256) res[t * 8192 + k] = e[t * 2048 + k % 2048]; }

// ---------------------------------------------------------------- PLE n-gram memory
// kv holds [key 8192 | value 2048].hist keeps 9 committed rows followed by the rows of this batch.
K ple_gate(const float* kv, float* res, const float* wk, const float* wq, const float* wc, float* gated, float* hist_new) {
    __shared__ float sh[3][8];
    int t = blockIdx.x / 4, c = blockIdx.x % 4, th = threadIdx.x;
    const float* key = kv + (size_t)t * 10240 + c * 2048; const float* val = kv + (size_t)t * 10240 + 8192;
    float* r = res + ((size_t)t * 4 + c) * 2048;
    float a = 0, b = 0, d = 0;
    for (int k = th; k < 2048; k += 256) { a += key[k] * key[k]; b += r[k] * r[k]; d += key[k] * wk[c * 2048 + k] * r[k] * wq[c * 2048 + k]; }
    a = wsum(a); b = wsum(b); d = wsum(d);
    if (th % 32 == 0) { sh[0][th / 32] = a; sh[1][th / 32] = b; sh[2][th / 32] = d; }
    __syncthreads();
    a = b = d = 0; for (int i = 0; i < 8; i++) { a += sh[0][i]; b += sh[1][i]; d += sh[2][i]; }
    __syncthreads();
    float s = d * rsqrtf(a / 2048 + 1e-6f) * rsqrtf(b / 2048 + 1e-6f) / sqrtf(2048.0f);
    float m = sqrtf(fmaxf(fabsf(s), 1e-6f)), g = sigm(s > 0 ? m : s < 0 ? -m : 0.0f), q = 0;
    for (int k = th; k < 2048; k += 256) { float v = val[k] * g; q += v * v; }
    q = wsum(q); if (th % 32 == 0) sh[0][th / 32] = q;
    __syncthreads();
    q = 0; for (int i = 0; i < 8; i++) q += sh[0][i];
    float n = rsqrtf(q / 2048 + 1e-6f);
    for (int k = th; k < 2048; k += 256) { size_t j = ((size_t)t * 4 + c) * 2048 + k; float v = val[k] * g; gated[j] = v; hist_new[j] = v * n * wc[c * 2048 + k]; }
}
K ple_conv(const float* old, const float* cur, const float* gated, const uint16_t* w, float* res) { // old: the 9 rows before token 0
    int t = blockIdx.x;
    for (int c = threadIdx.x; c < 8192; c += 256) {
        float a = 0; for (int k = 0; k < 4; k++) { int r = t + 3 * k - 9; a += bf(w[c * 4 + k]) * (r < 0 ? old[(r + 9) * 8192 + c] : cur[(size_t)r * 8192 + c]); }
        res[(size_t)t * 8192 + c] += gated[(size_t)t * 8192 + c] + silu(a);
    }
}
// convolution history: rows start.. of the sequence [nh old rows | current rows], one block per row
K hist_keep(const float* old, const float* cur, int stride, int nh, int start, float* dst) {
    int i = blockIdx.x, r = i - nh + start;
    for (int c = threadIdx.x; c < 8192; c += 256) dst[i * 8192 + c] = r < 0 ? old[(r + nh) * 8192 + c] : cur[(size_t)r * stride + c];
}
K copy_rows(const float* src, float* dst, int n) { for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256) dst[i] = src[i]; }

// ---------------------------------------------------------------- gated delta net (linear attention)
// old: the 3 raw projection rows before token 0. Writes q, k (unit norm per head) and v.
K gdn_conv(const float* old, const float* qkvz, const float* w, float* q, float* kk, float* v) { // block per (token, group of 256 channels = 2 heads)
    __shared__ float sh[8];
    size_t t = blockIdx.x / 32; int g = blockIdx.x % 32, th = threadIdx.x, c = g * 256 + th;
    float4 ww = ((const float4*)w)[c];
    float r[4]; for (int i = 0; i < 4; i++) { int j = (int)t + i - 3; r[i] = j < 0 ? old[(j + 3) * 8192 + c] : qkvz[(size_t)j * 12288 + c]; }
    float a = silu(ww.x * r[0] + ww.y * r[1] + ww.z * r[2] + ww.w * r[3]);
    if (c >= 4096) { v[t * 4096 + c - 4096] = a; return; }
    float s = wsum(a * a); if (th % 32 == 0) sh[th / 32] = s;
    __syncthreads();
    int h = th / 128 * 4; s = sh[h] + sh[h + 1] + sh[h + 2] + sh[h + 3];
    a *= rsqrtf(s + 1e-6f);
    if (c < 2048) q[t * 2048 + c] = a; else kk[t * 2048 + c - 2048] = a;
}
// One warp owns one row of one head's 128x128 state, 4 floats per lane: rows evolve independently over time.
DEV void gdn_step(float4& s, const float* k, float v, float al, float be, int lane) {
    float4 kv = ((const float4*)k)[lane];
    s.x *= al; s.y *= al; s.z *= al; s.w *= al;
    float d = (v - wsum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w)) * be;
    s.x += d * kv.x; s.y += d * kv.y; s.z += d * kv.z; s.w += d * kv.w;
}
K gdn_state(float* S, const float* pk, const float* pv, const float* pba, int nrep,
            const float* q, const float* kk, const float* v, const float* ba, int T, int keep, const float* dt, const float* A, float* out) {
    int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32, h = row / 128, j = row % 128, hk = h % 16;
    float4* sp = (float4*)(S + (size_t)row * 128) + lane; float4 s = *sp;
    float bias = dt[h], a = A[h];
    for (int t = 0; t < nrep; t++) {
        float al = __expf(a * log1pf(__expf(pba[t * 64 + 32 + h] + bias))), be = sigm(pba[t * 64 + h]);
        gdn_step(s, pk + t * 2048 + hk * 128, pv[t * 4096 + h * 128 + j], al, be, lane);
    }
    if (keep) *sp = s;
    for (int t = 0; t < T; t++) {
        float al = __expf(a * log1pf(__expf(ba[(size_t)t * 64 + 32 + h] + bias))), be = sigm(ba[(size_t)t * 64 + h]);
        gdn_step(s, kk + (size_t)t * 2048 + hk * 128, v[(size_t)t * 4096 + h * 128 + j], al, be, lane);
        float4 qv = ((const float4*)(q + (size_t)t * 2048 + hk * 128))[lane];
        float o = wsum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) out[(size_t)t * 4096 + h * 128 + j] = o * 0.08838834764831845f;
    }
    if (!keep) *sp = s;
}
K gdn_out(float* o, const float* w, const float* qkvz) { // rmsnorm per head, gamma, sigmoid(z) gate
    __shared__ float sh[8];
    size_t t = blockIdx.x / 16; int g = blockIdx.x % 16, th = threadIdx.x, c = g * 256 + th;
    float v = o[t * 4096 + c], s = wsum(v * v); if (th % 32 == 0) sh[th / 32] = s;
    __syncthreads();
    int h = th / 128 * 4; s = sh[h] + sh[h + 1] + sh[h + 2] + sh[h + 3];
    o[t * 4096 + c] = v * rsqrtf(s / 128 + 1e-6f) * w[th % 128] * sigm(qkvz[t * 12288 + 8192 + c]);
}

// ---------------------------------------------------------------- sparse attention (QSA)
// KV lives in chunks of 1024 cells. Chunk layout per layer: data [k|v][head][cell][256] i8, scales [k|v][head][cell][8] f16.
#define KV_LAYER 1114112
DEV const int8_t* kv_d(const u64* tab, int layer, int kind, int head, int cell) { return (const int8_t*)(tab[cell >> 10] + (size_t)layer * KV_LAYER + ((kind * 2 + head) * 1024 + (cell & 1023)) * 256); }
DEV const __half* kv_s(const u64* tab, int layer, int kind, int head, int cell) { return (const __half*)(tab[cell >> 10] + (size_t)layer * KV_LAYER + 1048576 + ((kind * 2 + head) * 1024 + (cell & 1023)) * 16); }
// interleaved M-RoPE over the first 64 dims: pair i uses the t, h, w position for i%3 = 0, 1, 2 (sections 11, 11, 10)
DEV void rope_cs(const int* pos, int i, float& c, float& s) {
    int sec = i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0;
    float th = pos[sec] * __powf(1e7f, -i / 32.0f);
    sincosf(th, &s, &c);
}
// normalise, rotate; q goes to f32, k and v go quantised into the cache. blocks: per token 16 q heads, 2 k heads, 2 v heads
K qsa_qkv(const float* qkv, const float* wq, const float* wk, const int* pos, const u64* tab, int layer, int cell0, float* qo, int only_kv) {
    __shared__ float x[256]; __shared__ float sh[8];
    size_t t = blockIdx.x / 20; int b = blockIdx.x % 20, th = threadIdx.x;
    if (b < 16 && only_kv) return;
    const float* src = qkv + t * 9216 + (b < 16 ? b * 512 : 8192 + (b - 16) * 256);
    float v = src[th];
    if (b < 18) {
        float s = wsum(v * v); if (th % 32 == 0) sh[th / 32] = s;
        __syncthreads();
        s = 0; for (int i = 0; i < 8; i++) s += sh[i];
        v *= rsqrtf(s / 256 + 1e-6f) * (b < 16 ? wq : wk)[th];
        x[th] = v;
        __syncthreads();
        if (th < 64) { float c, s2; rope_cs(pos + t * 3, th % 32, c, s2); v = th < 32 ? x[th] * c - x[th + 32] * s2 : x[th - 32] * s2 + x[th] * c; }
    }
    if (b < 16) { qo[t * 4096 + b * 256 + th] = v; return; }
    int kind = b >= 18, head = b & 1, cell = cell0 + t;
    float m = fabsf(v); for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    __half sc = __float2half(m / 127.0f); float f = __half2float(sc);
    int q = f > 0 ? __float2int_rn(v / f) : 0; q = q > 127 ? 127 : q < -127 ? -127 : q;
    ((int8_t*)kv_d(tab, layer, kind, head, cell))[th] = q;
    if (th % 32 == 0) ((__half*)kv_s(tab, layer, kind, head, cell))[th / 32] = sc;
}
// indexer: idx = [q 512 | k 128]. Raw keys go in a ring of 64 cells (enough for the open block and any rollback).
K idx_q(const float* idx, const float* wq, const int* pos, float* qo) { // block per token, 512 threads = 4 heads
    __shared__ float x[512]; __shared__ float sh[16];
    size_t t = blockIdx.x; int th = threadIdx.x, h = th / 128;
    float v = idx[t * 640 + th], s = wsum(v * v); if (th % 32 == 0) sh[th / 32] = s;
    __syncthreads();
    s = sh[h * 4] + sh[h * 4 + 1] + sh[h * 4 + 2] + sh[h * 4 + 3];
    v *= rsqrtf(s / 128 + 1e-6f) * wq[th % 128]; x[th] = v;
    __syncthreads();
    int d = th % 128;
    if (d < 64) { float c, s2; rope_cs(pos + t * 3, d % 32, c, s2); v = d < 32 ? x[th] * c - x[th + 32] * s2 : x[th - 32] * s2 + x[th] * c; }
    qo[t * 512 + th] = v;
}
// pools blk0 + blockIdx.x: mean of 4 raw keys, norm, rotate to the position of the first member
K idx_pool(const float* idx, const float* ring, const float* wk, const int* pos, const int* pos_ring, int cell0, int blk0, __half* pool) {
    __shared__ float x[128]; __shared__ float sh[4];
    int b = blk0 + blockIdx.x, th = threadIdx.x; float v = 0;
    for (int i = 0; i < 4; i++) { int c = b * 4 + i; v += c >= cell0 ? idx[(size_t)(c - cell0) * 640 + 512 + th] : ring[(c & 63) * 128 + th]; }
    v *= 0.25f;
    float s = wsum(v * v); if (th % 32 == 0) sh[th / 32] = s;
    __syncthreads();
    v *= rsqrtf((sh[0] + sh[1] + sh[2] + sh[3]) / 128 + 1e-6f) * wk[th]; x[th] = v;
    __syncthreads();
    int c0 = b * 4; const int* p = c0 >= cell0 ? pos + (c0 - cell0) * 3 : pos_ring + (c0 & 63) * 3;
    if (th < 64) { float c, s2; rope_cs(p, th % 32, c, s2); v = th < 32 ? x[th] * c - x[th + 32] * s2 : x[th - 32] * s2 + x[th] * c; }
    pool[(size_t)b * 128 + th] = __float2half(v);
}
K idx_ring(const float* idx, float* ring, const int* pos, int* pos_ring, int cell0, int T) { // last min(T,64) rows
    int t = T - 1 - (int)blockIdx.x; if (t < 0) return;
    int c = (cell0 + t) & 63; ring[c * 128 + threadIdx.x] = idx[(size_t)t * 640 + 512 + threadIdx.x];
    if (threadIdx.x < 3) pos_ring[c * 3 + threadIdx.x] = pos[t * 3 + threadIdx.x];
}
// scores of every visible pool, one thread per (token, pool)
K idx_score(const float* q, const __half* pool, int cell0, int stride, float* score) {
    int t = blockIdx.y, p = blockIdx.x * 256 + threadIdx.x, nv = (cell0 + t + 1) / 4;
    if (nv <= 512 || p - (int)threadIdx.x >= nv) return;
    __shared__ float4 qs[128];
    if (threadIdx.x < 128) { const float* a = q + (size_t)t * 512 + threadIdx.x; qs[threadIdx.x] = make_float4(a[0], a[128], a[256], a[384]); }
    __syncthreads();
    if (p >= nv) return; // only after the shared query is filled
    float4 a = make_float4(0, 0, 0, 0); const u32* k = (const u32*)(pool + (size_t)p * 128);
    for (int i = 0; i < 32; i++) {
        uint2 w = ((const uint2*)k)[i];
        __half2 h0 = *(__half2*)&w.x, h1 = *(__half2*)&w.y; float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float f[4] = {f0.x, f0.y, f1.x, f1.y};
        for (int e = 0; e < 4; e++) { float4 v = qs[i * 4 + e]; a.x += f[e] * v.x; a.y += f[e] * v.y; a.z += f[e] * v.z; a.w += f[e] * v.w; }
    }
    score[(size_t)t * stride + p] = fmaxf(a.x, 0) + fmaxf(a.y, 0) + fmaxf(a.z, 0) + fmaxf(a.w, 0);
}
// the 512 best pools of a token: bisect the float bits for the cut, then compact in index order. sel = -1 pads
K idx_select(const float* score, int cell0, int stride, int* sel) {
    __shared__ int cnt[257];
    int t = blockIdx.x, th = threadIdx.x, nv = (cell0 + t + 1) / 4; int* o = sel + (size_t)t * 512;
    if (nv <= 512) { o[th] = th < nv ? th : -1; o[th + 256] = th + 256 < nv ? th + 256 : -1; return; }
    const u32* s = (const u32*)(score + (size_t)t * stride);
    int per = (nv + 255) / 256, b0 = th * per, b1 = min(nv, b0 + per);
    u32 lo = 0, hi = 0x7f800000u; // count(>= lo) >= 512, count(>= hi) < 512
    while (hi - lo > 1) {
        u32 mid = lo + (hi - lo) / 2; int c = 0;
        for (int i = b0; i < b1; i++) c += s[i] >= mid;
        for (int k = 16; k; k >>= 1) c += __shfl_xor_sync(~0u, c, k);
        if (th % 32 == 0) cnt[th / 32] = c;
        __syncthreads();
        c = 0; for (int i = 0; i < 8; i++) c += cnt[i];
        __syncthreads();
        if (c >= 512) lo = mid; else hi = mid;
        if (c == 512) break;
    }
    int above = 0, eq = 0; // everything >= hi' is taken, ties at lo fill the rest in index order
    u32 cut = lo; for (int i = b0; i < b1; i++) { above += s[i] > cut; eq += s[i] == cut; }
    cnt[th] = above; __syncthreads();
    int na = 0, tot = 0; for (int i = 0; i < 256; i++) { if (i < th) na += cnt[i]; tot += cnt[i]; }
    __syncthreads(); cnt[th] = eq; __syncthreads();
    int ne = tot; for (int i = 0; i < th; i++) ne += cnt[i];
    for (int i = b0; i < b1; i++) { if (s[i] > cut) o[na++] = i; else if (s[i] == cut) { if (ne < 512) o[ne] = i; ne++; } }
}
// attention cells of token t: 4 per selected pool, then the open block. slot in [0, 2051)
DEV int cell_of(const int* sel, int c, int slot) {
    if (slot < 2048) { int p = sel[slot >> 2]; return p < 0 ? -1 : p * 4 + (slot & 3); }
    int x = (c + 1) / 4 * 4 + slot - 2048; return x <= c ? x : -1;
}
#define NSLOT 2051
// one thread per cell scores the 8 query heads that share its key head. grid.x: 2 key heads * 9 blocks of 256 slots
K qsa_logits(const float* q, const int* sel, const u64* tab, int layer, int cell0, float* lg) {
    __shared__ float qs[8][256];
    int t = blockIdx.y, kh = blockIdx.x / 9, slot = blockIdx.x % 9 * 256 + threadIdx.x, c = cell0 + t;
    if (slot - threadIdx.x < 2048 && sel[(size_t)t * 512 + (slot - threadIdx.x) / 4] < 0) { for (int h = 0; h < 8; h++) lg[((size_t)t * 16 + kh * 8 + h) * NSLOT + slot] = -INFINITY; return; }
    for (int i = threadIdx.x; i < 2048; i += 256) qs[i / 256][i % 256] = q[(size_t)t * 4096 + kh * 2048 + i];
    __syncthreads();
    if (slot >= NSLOT) return;
    int cell = cell_of(sel + (size_t)t * 512, c, slot);
    float a[8]; for (int h = 0; h < 8; h++) a[h] = 0;
    if (cell >= 0) {
        const int4* k = (const int4*)kv_d(tab, layer, 0, kh, cell); const __half* s = kv_s(tab, layer, 0, kh, cell);
        for (int b = 0; b < 8; b++) {
            float sc = __half2float(s[b]);
            for (int j = 0; j < 2; j++) {
                int4 w4 = k[b * 2 + j]; int w[4] = {w4.x, w4.y, w4.z, w4.w};
                for (int i = 0; i < 4; i++) {
                    float f0 = (int8_t)w[i] * sc, f1 = (int8_t)(w[i] >> 8) * sc, f2 = (int8_t)(w[i] >> 16) * sc, f3 = (w[i] >> 24) * sc; int d = b * 32 + j * 16 + i * 4;
                    for (int h = 0; h < 8; h++) a[h] += f0 * qs[h][d] + f1 * qs[h][d + 1] + f2 * qs[h][d + 2] + f3 * qs[h][d + 3];
                }
            }
        }
    }
    for (int h = 0; h < 8; h++) lg[((size_t)t * 16 + kh * 8 + h) * NSLOT + slot] = cell >= 0 ? a[h] * 0.0625f : -INFINITY;
}
// softmax and value sum, block per (token, head); 8 warps split the cells, each lane sums 8 dims
K qsa_out(const float* lg, const int* sel, const u64* tab, int layer, int cell0, const float* qkv, float* out) {
    __shared__ float p[NSLOT + 1]; __shared__ float acc[8][256];
    int t = blockIdx.y, h = blockIdx.x, th = threadIdx.x, c = cell0 + t, wp = th / 32, lane = th % 32;
    const float* l = lg + ((size_t)t * 16 + h) * NSLOT; const int* sl = sel + (size_t)t * 512;
    float m = -INFINITY; for (int i = th; i < NSLOT; i += 256) m = fmaxf(m, l[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if (lane == 0) acc[0][wp] = m;
    __syncthreads();
    m = acc[0][0]; for (int i = 1; i < 8; i++) m = fmaxf(m, acc[0][i]);
    __syncthreads();
    float s = 0; for (int i = th; i < NSLOT; i += 256) { float e = __expf(l[i] - m); p[i] = e; s += e; }
    s = wsum(s); if (lane == 0) acc[0][wp] = s;
    __syncthreads();
    s = 0; for (int i = 0; i < 8; i++) s += acc[0][i];
    __syncthreads();
    float a[8]; for (int i = 0; i < 8; i++) a[i] = 0;
    for (int i = wp; i < NSLOT; i += 8) {
        float w = p[i]; if (w == 0) continue;
        int cell = cell_of(sl, c, i); if (cell < 0) continue;
        int2 v = ((const int2*)kv_d(tab, layer, 1, h / 8, cell))[lane]; w *= __half2float(kv_s(tab, layer, 1, h / 8, cell)[lane / 4]);
        a[0] += w * (int8_t)v.x; a[1] += w * (int8_t)(v.x >> 8); a[2] += w * (int8_t)(v.x >> 16); a[3] += w * (v.x >> 24);
        a[4] += w * (int8_t)v.y; a[5] += w * (int8_t)(v.y >> 8); a[6] += w * (int8_t)(v.y >> 16); a[7] += w * (v.y >> 24);
    }
    for (int i = 0; i < 8; i++) acc[wp][lane * 8 + i] = a[i];
    __syncthreads();
    float o = 0; for (int i = 0; i < 8; i++) o += acc[i][th];
    out[(size_t)t * 4096 + h * 256 + th] = o / s * sigm(qkv[(size_t)t * 9216 + h * 512 + 256 + th]);
}

// ---------------------------------------------------------------- experts
struct Q4K { // ggml Q4_K superblocks of 256 weights in 144 bytes; one lane handles 64 weights
    DEV float dot64(const void* base, int nin, int row, int c, const float* x) {
        const uint4* sb = (const uint4*)((const char*)base + ((size_t)row * (nin / 256) + c / 4) * 144);
        uint4 hd = sb[0]; int j = c % 4;
        u32 u0 = hd.y, u1 = hd.z, u2 = hd.w;
        u32 sc = j < 2 ? u0 & 0x3f3f3f3f : (u2 & 0x0f0f0f0f) | (((u0 >> 6) & 0x03030303) << 4);
        u32 mn = j < 2 ? u1 & 0x3f3f3f3f : ((u2 >> 4) & 0x0f0f0f0f) | (((u1 >> 6) & 0x03030303) << 4);
        int sh = (j & 1) * 16; float d = __half2float(*(__half*)&hd.x), dm = __half2float(((__half*)&hd.x)[1]);
        uint4 a = sb[1 + j * 2], b = sb[2 + j * 2]; u32 w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w}; float r = 0;
        for (int hi = 0; hi < 2; hi++) {
            float s = d * ((sc >> (sh + 8 * hi)) & 255), m = dm * ((mn >> (sh + 8 * hi)) & 255), t = 0, xs = 0;
            for (int i = 0; i < 8; i++) {
                u32 q = (w[i] >> (4 * hi)) & 0x0f0f0f0f; float4 v = *(const float4*)(x + c * 64 + hi * 32 + i * 4);
                t += (float)(q & 255) * v.x + (float)((q >> 8) & 255) * v.y + (float)((q >> 16) & 255) * v.z + (float)(q >> 24) * v.w; xs += v.x + v.y + v.z + v.w;
            }
            r += t * s - xs * m;
        }
        return r;
    }
};
struct Q40 { // ggml Q4_0 blocks repacked per matrix: nibbles, then f16 scales
    DEV float dot64(const void* base, int nin, int row, int c, const float* x) {
        float r = 0; const char* sc = (const char*)base + 524288; // 2048*512/2 bytes of nibbles
        for (int k = 0; k < 2; k++) { float a = 0; Q4::template acc<1>(base, sc, nin, row, c * 2 + k, x, 0, &a); r += a; }
        return r;
    }
};
struct Job { u64 w; int tok; float p; };
template <class W> DEV void gu_body(const Job* jobs, const float* x, float* h, size_t msz) {
    Job jb = jobs[blockIdx.y]; int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32; x += (size_t)jb.tok * 2048;
    float g = wsum(W::dot64((const char*)jb.w, 2048, row, lane, x)), u = wsum(W::dot64((const char*)jb.w + msz, 2048, row, lane, x));
    if (lane == 0) h[blockIdx.y * 512 + row] = silu(g) * u;
}
// out[tok][row] = sum of p * down . h over the jobs of the token (jobs are sorted by token, off has T+1 entries)
template <class W> DEV void down_body(const Job* jobs, const int* off, const float* h, float* out, size_t msz) {
    int t = blockIdx.y, r = blockIdx.x * 32 + threadIdx.x / 8, c = threadIdx.x % 8; float a = 0;
    for (int j = off[t]; j < off[t + 1]; j++) a += jobs[j].p * W::dot64((const char*)jobs[j].w + 2 * msz, 512, r, c, h + j * 512);
    for (int o = 4; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
    if (c == 0) out[(size_t)t * 2048 + r] += a;
}
K moe_gu_k(const Job* j, const float* x, float* h) { gu_body<Q4K>(j, x, h, 589824); }
K moe_gu_0(const Job* j, const float* x, float* h) { gu_body<Q40>(j, x, h, 589824); }
K moe_down_k(const Job* j, const int* off, const float* h, float* out) { down_body<Q4K>(j, off, h, out, 589824); }
K moe_down_0(const Job* j, const int* off, const float* h, float* out) { down_body<Q40>(j, off, h, out, 589824); }
// shared expert: gu = [gate | up], scaled by its own sigmoid gate (row 256 of the router output)
K shexp_glu(const float* gu, const float* route, float* h) { size_t t = blockIdx.x; int i = threadIdx.x; float s = sigm(route[t * 257 + 256]);
    for (; i < 512; i += 256) h[t * 512 + i] = silu(gu[t * 1024 + i]) * gu[t * 1024 + 512 + i] * s; }
// large batches: dequantise whole experts, run cuBLAS on token-sorted rows
K moe_dq(const u64* src, __half* dst) { // block per (expert, superblock run): 12288 superblocks per expert, 256 weights each
    int e = blockIdx.y, sb = blockIdx.x, th = threadIdx.x; const uint8_t* b = (const uint8_t*)src[e] + (size_t)sb * 144;
    u32 u0 = ((const u32*)b)[1], u1 = ((const u32*)b)[2], u2 = ((const u32*)b)[3]; int j = th / 32, sh = (j & 3) * 8;
    u32 sc = j < 4 ? u0 & 0x3f3f3f3f : (u2 & 0x0f0f0f0f) | (((u0 >> 6) & 0x03030303) << 4);
    u32 mn = j < 4 ? u1 & 0x3f3f3f3f : ((u2 >> 4) & 0x0f0f0f0f) | (((u1 >> 6) & 0x03030303) << 4);
    float d = __half2float(((const __half*)b)[0]), dm = __half2float(((const __half*)b)[1]);
    int q = (b[16 + (th / 64) * 32 + th % 32] >> (th % 64 >= 32 ? 4 : 0)) & 15;
    dst[(size_t)e * 3145728 + (size_t)sb * 256 + th] = __float2half(d * ((sc >> sh) & 255) * q - dm * ((mn >> sh) & 255));
}
K moe_gather(const float* x, const int* tok, __half* o) { size_t r = blockIdx.x; for (int i = threadIdx.x; i < 2048; i += 256) o[r * 2048 + i] = __float2half(x[(size_t)tok[r] * 2048 + i]); }
K moe_glu(const float* gu, __half* h) { size_t r = blockIdx.x; for (int i = threadIdx.x; i < 512; i += 256) h[r * 512 + i] = __float2half(silu(gu[r * 1024 + i]) * gu[r * 1024 + 512 + i]); }
K moe_scatter(const float* y, const int* tok, const float* p, float* out) { size_t r = blockIdx.x; for (int i = threadIdx.x; i < 2048; i += 256) atomicAdd(out + (size_t)tok[r] * 2048 + i, y[r * 2048 + i] * p[r]); }

// ---------------------------------------------------------------- MTP input and logits
K mtp_in(const float* e, const float* h0, const float* hs, const float* we, const float* wh, float* o) { // o[t*4+c] = [enorm(e) | hnorm(h)_c], h of the previous token
    __shared__ float a[8], b[8];
    size_t t = blockIdx.x; int th = threadIdx.x; float s = 0, r = 0; const float* h = t ? hs + (t - 1) * 8192 : h0;
    for (int k = th; k < 2048; k += 256) s += e[t * 2048 + k] * e[t * 2048 + k];
    for (int k = th; k < 8192; k += 256) r += h[k] * h[k];
    s = wsum(s); r = wsum(r); if (th % 32 == 0) { a[th / 32] = s; b[th / 32] = r; }
    __syncthreads();
    s = r = 0; for (int i = 0; i < 8; i++) { s += a[i]; r += b[i]; }
    s = rsqrtf(s / 2048 + 1e-6f); r = rsqrtf(r / 8192 + 1e-6f);
    for (int k = th; k < 8192; k += 256) { int c = k / 2048, i = k % 2048; float* d = o + (t * 4 + c) * 4096; d[i] = e[t * 2048 + i] * s * we[i]; d[2048 + i] = h[k] * r * wh[k]; }
}

// ---------------------------------------------------------------- vision tower
K v_ln(const float* x, const float* w, const float* b, __half* o, int n) { // layer norm, eps 1e-6
    __shared__ float a[8][2]; size_t t = blockIdx.x; int th = threadIdx.x; float m = 0, s = 0; x += t * n; o += t * n;
    for (int i = th; i < n; i += 256) m += x[i];
    m = wsum(m); if (th % 32 == 0) a[th / 32][0] = m;
    __syncthreads(); m = 0; for (int i = 0; i < 8; i++) m += a[i][0]; m /= n;
    for (int i = th; i < n; i += 256) { float d = x[i] - m; s += d * d; }
    s = wsum(s); if (th % 32 == 0) a[th / 32][1] = s;
    __syncthreads(); s = 0; for (int i = 0; i < 8; i++) s += a[i][1];
    s = rsqrtf(s / n + 1e-6f);
    for (int i = th; i < n; i += 256) o[i] = __float2half((x[i] - m) * s * w[i] + b[i]);
}
K v_qkv(const float* qkv, const float* bias, const int* pos, __half* q, __half* kk, __half* v) { // [n][3456] -> [head][n][72], q and k rotated
    int t = blockIdx.x, th = blockIdx.y * 576 + threadIdx.x, n = gridDim.x, h = th / 72, d = th % 72, p = d % 36;
    const float* a = qkv + (size_t)t * 3456; size_t o = ((size_t)h * n + t) * 72 + d;
    float s, c; sincosf(pos[t * 2 + p / 18] * __powf(1e4f, -(p % 18) / 18.0f), &s, &c);
    int lo = h * 72 + p, hi = lo + 36;
    float q0 = a[lo] + bias[lo], q1 = a[hi] + bias[hi], k0 = a[1152 + lo] + bias[1152 + lo], k1 = a[1152 + hi] + bias[1152 + hi];
    q[o] = __float2half(d < 36 ? q0 * c - q1 * s : q0 * s + q1 * c); kk[o] = __float2half(d < 36 ? k0 * c - k1 * s : k0 * s + k1 * c);
    v[o] = __float2half(a[2304 + th] + bias[2304 + th]);
}
K v_softmax(const float* l, __half* p, int n) { // rows of n logits, scaled by 1/sqrt(72)
    __shared__ float a[8]; size_t t = blockIdx.x; int th = threadIdx.x; float m = -INFINITY, s = 0; const float k = 0.11785113019775793f; l += t * n; p += t * n;
    for (int i = th; i < n; i += 256) m = fmaxf(m, l[i]);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    if (th % 32 == 0) a[th / 32] = m; __syncthreads(); m = a[0]; for (int i = 1; i < 8; i++) m = fmaxf(m, a[i]); __syncthreads();
    for (int i = th; i < n; i += 256) s += __expf((l[i] - m) * k);
    s = wsum(s); if (th % 32 == 0) a[th / 32] = s; __syncthreads(); s = 0; for (int i = 0; i < 8; i++) s += a[i];
    for (int i = th; i < n; i += 256) p[i] = __float2half(__expf((l[i] - m) * k) / s);
}
K v_merge(const float* o, float* y, int n, int h, int t0, int cnt) { // head outputs [cnt][72] into [n][1152]
    int t = blockIdx.x, th = threadIdx.x; if (th < 72) y[(size_t)(t0 + t) * 1152 + h * 72 + th] = o[(size_t)t * 72 + th]; }
K v_add(float* x, const float* y, const float* bias, int n, int T) { size_t t = blockIdx.x; for (int i = threadIdx.x; i < n; i += 256) x[t * n + i] += y[t * n + i] + bias[i]; }
K v_gelu(const float* x, const float* bias, __half* o, int n, int exact) { /* tanh form in the blocks, exact in the projector */ size_t t = blockIdx.x; for (int i = threadIdx.x; i < n; i += 256) { float v = x[t * n + i] + bias[i]; float g = exact ? erff(v * 0.7071067811865476f) : tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)); o[t * n + i] = __float2half(0.5f * v * (1 + g)); } }
K v_bias(float* x, const float* bias, int n) { size_t t = blockIdx.x; for (int i = threadIdx.x; i < n; i += 256) x[t * n + i] += bias[i]; }
