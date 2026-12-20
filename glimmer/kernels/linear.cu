// HIP/gfx1100 correctness-first fallback for glimmer15 linear kernels.
#include "linear.cuh"
#include <hip/hip_runtime.h>
#include <cmath>
#include <climits>
#include <cstdint>
#include <algorithm>

namespace glimmer::linear {
namespace {
__device__ __forceinline__ float bfval(bf x) { return __bfloat162float(x); }
__device__ __forceinline__ bf tobf(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float rounded(float x) { return bfval(tobf(x)); }
__device__ __forceinline__ float swishf(float g, float u, bool single) {
    g = rounded(g);
    if (single) return rounded((g * (1.f / (1.f + expf(-g)))) * rounded(u));
    return rounded(rounded(g / (1.f + expf(-g))) * rounded(u));
}
__device__ __forceinline__ float logit_val(float x, Head mode) {
    x = rounded(x);
    return mode == Head::draft16 ? x : 20.f * tanhf((x * 0.19611613513818404f) / 20.f);
}
__device__ __forceinline__ float2 decode(Params p) {
    return {__half2float(__ushort_as_half(p.scale)), __half2float(__ushort_as_half(p.offset))};
}
__device__ __forceinline__ const Params& param_at(const Weight& w, int row, int g) {
    const int G = w.l.groups();
    return w.meta[(size_t(row / 8) * G + g) * 8 + (row & 7)];
}
__device__ __forceinline__ float weight_at(const Weight& w, int row, int col) {
    const int g = (w.l.phase + col) / 256;
    const float2 p = decode(param_at(w, row, g));
    const size_t b = w.l.code(row, col);
    const unsigned nib = (w.codes[b] >> (4 * (col & 1))) & 0xf;
    return (float(nib) + p.y) * p.x;
}


__device__ __forceinline__ int dot4_u8s8(unsigned w, unsigned a, int acc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_sudot4(true, w, true, a, acc, false);
#else
    const signed char* wa = reinterpret_cast<const signed char*>(&w);
    const signed char* aa = reinterpret_cast<const signed char*>(&a);
    return acc + (int)wa[0]*(int)aa[0] + (int)wa[1]*(int)aa[1] + (int)wa[2]*(int)aa[2] + (int)wa[3]*(int)aa[3];
#endif
}


using v4i_t = int __attribute__((__vector_size__(4 * sizeof(int))));
using v8i_t = int __attribute__((__vector_size__(8 * sizeof(int))));
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define GLIMMER_HIP_WMMA_I8 1
__device__ __forceinline__ v8i_t wmma_i8(v4i_t a, v4i_t b, v8i_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#else
#define GLIMMER_HIP_WMMA_I8 1
__device__ __forceinline__ v8i_t wmma_i8(v4i_t a, v4i_t b, v8i_t c) { (void)a; (void)b; return c; }
#endif
__device__ __forceinline__ void load_a8_frag(const Weight& w, int row, int kb, v4i_t& a0, v4i_t& a1) {
#if GLIMMER_HIP_WMMA_I8
    unsigned words[8] = {0,0,0,0,0,0,0,0};
    if (row < w.l.n) {
        const int k = w.l.k;
        size_t tile = (size_t)(row >> 3) * (k / 32) + (kb >> 5);
        size_t base = tile * 128 + (row & 7) * 16;
        uint4 v = *reinterpret_cast<const uint4*>(w.codes + base);
        auto pack4 = [](unsigned two) -> unsigned {
            unsigned lo = two & 0xffu, hi = (two >> 8) & 0xffu;
            return (lo & 15u) | ((lo >> 4) << 8) | ((hi & 15u) << 16) | ((hi >> 4) << 24);
        };
        words[0] = pack4(v.x & 0xffffu); words[1] = pack4(v.y & 0xffffu);
        words[2] = pack4(v.z & 0xffffu); words[3] = pack4(v.w & 0xffffu);
        words[4] = pack4(v.x >> 16);     words[5] = pack4(v.y >> 16);
        words[6] = pack4(v.z >> 16);     words[7] = pack4(v.w >> 16);
    }
    a0[0] = (int)words[0]; a0[1] = (int)words[1]; a0[2] = (int)words[2]; a0[3] = (int)words[3];
    a1[0] = (int)words[4]; a1[1] = (int)words[5]; a1[2] = (int)words[6]; a1[3] = (int)words[7];
#endif
}


using bf16x16_t = __bf16 __attribute__((ext_vector_type(16)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
__device__ __forceinline__ f32x8_t wmma_bf16(bf16x16_t a, bf16x16_t b, f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
#else
__device__ __forceinline__ f32x8_t wmma_bf16(bf16x16_t a, bf16x16_t b, f32x8_t c) { (void)a; (void)b; return c; }
#endif
__device__ __forceinline__ void load_bf16_frag_x(const bf* x, int row, int k, int kt, int m, bf16x16_t& frag) {
    if (row < m) {
        const uint4* p = reinterpret_cast<const uint4*>(x + (size_t)row * k + kt);
        uint4 a = p[0], b = p[1];
        unsigned w[8] = {a.x,a.y,a.z,a.w,b.x,b.y,b.z,b.w};
        frag = __builtin_bit_cast(bf16x16_t, w);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) frag[i] = (__bf16)0.0f;
    }
}
__device__ __forceinline__ void load_bf16_frag_w(const Weight& w, int row, int kt, int phase, bf16x16_t& frag) {
    if (row >= w.l.n) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) frag[i] = (__bf16)0.0f;
        return;
    }
    const int g = (phase + kt) / 256;
    float2 p = decode(param_at(w, row, g));
    const int k = w.l.k;
    size_t tile = (size_t)(row >> 3) * (k / 32) + (kt >> 5);
    size_t base = tile * 128 + (row & 7) * 16;
    static const int offs0[4] = {0, 4, 8, 12};
    static const int offs1[4] = {2, 6, 10, 14};
    const int* offs = (kt & 16) ? offs1 : offs0;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const uint8_t* q = w.codes + base + offs[t];
        unsigned b0 = q[0], b1 = q[1];
        int n0 = b0 & 15, n1 = (b0 >> 4) & 15, n2 = b1 & 15, n3 = (b1 >> 4) & 15;
        frag[4*t+0] = (__bf16)((float(n0) + p.y) * p.x);
        frag[4*t+1] = (__bf16)((float(n1) + p.y) * p.x);
        frag[4*t+2] = (__bf16)((float(n2) + p.y) * p.x);
        frag[4*t+3] = (__bf16)((float(n3) + p.y) * p.x);
    }
}

__global__ void quant_kernel(const bf* x, int m, int k, int phase, A8 a, bf* qdq, const half* fs) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= m) return;
    float mx = 0.f;
    for (int i = 0; i < k; ++i) {
        float v = bfval(x[(size_t)row * k + i]);
        mx = fmaxf(mx, fabsf(v));
    }
    float s = fs ? __half2float(fs[row]) : fmaxf(0x1p-24f, mx / 127.f);
    if (!fs) a.scale[row] = __float2half_rn(s);
    for (int i = 0; i < k; ++i) {
        float v = bfval(x[(size_t)row * k + i]);
        int z = __float2int_rn(__fdiv_rn(v, s));
        z = max(-127, min(127, z));
        a.a[(size_t)row * k + i] = (int8_t)z;
        if (qdq) qdq[(size_t)row * k + i] = tobf(z * s);
    }
    if (a.sums) {
        const int G = (phase + k + 255) / 256;
        for (int g = 0; g < G; ++g) {
            int lo = g * 256 - phase, hi = lo + 256;
            lo = max(lo, 0); hi = min(hi, k);
            int sum = 0;
            for (int i = lo; i < hi; ++i) sum += (int)a.a[(size_t)row * k + i];
            a.sums[(size_t)row * G + g] = sum;
        }
    }
}

// One block computes 16 output rows for one output column (all rows reuse weight reads).
__global__ void gemv_kernel(Job job, float* tmp_logits) {
    const int row_base = blockIdx.y * 16;
    const int rows = min(16, job.m - row_base);
    if (rows <= 0) return;
    int wi = 0, col = blockIdx.x;
    int width = 0;
    if (job.swiglu) { wi = 0; col = blockIdx.x; width = job.w[0].l.n; }
    else {
        for (int i = 0; i < job.count; ++i) {
            if (col < job.w[i].l.n) { wi = i; break; }
            col -= job.w[i].l.n;
        }
        for (int i = 0; i < job.count; ++i) width += job.w[i].l.n;
    }
    const Weight& w0 = job.w[wi];
    const bool swi = job.swiglu;
    const int k = w0.l.k;
    float acc[16], acc2[16];
    for (int r = 0; r < 16; ++r) { acc[r] = 0.f; acc2[r] = 0.f; }
    for (int c = threadIdx.x; c < k; c += blockDim.x) {
        float wv = weight_at(w0, col, c);
        float wv2 = swi ? weight_at(job.w[1], col, c) : 0.f;
        if (job.a.a) {
            for (int r = 0; r < rows; ++r) {
                float av = float(job.a.a[(size_t)(row_base + r) * k + c]);
                acc[r] += wv * av;
                if (swi) acc2[r] += wv2 * av;
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                float xv = bfval(job.x[(size_t)(row_base + r) * k + c]);
                acc[r] += wv * xv;
                if (swi) acc2[r] += wv2 * xv;
            }
        }
    }
    __shared__ float sm[8][16], sm2[8][16];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = 0; r < rows; ++r) {
        float v = acc[r], v2 = acc2[r];
        for (int d = 16; d > 0; d >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, d);
            if (swi) v2 += __shfl_down_sync(0xffffffffu, v2, d);
        }
        if (lane == 0) { sm[warp][r] = v; if (swi) sm2[warp][r] = v2; }
    }
    __syncthreads();
    if (threadIdx.x < rows) {
        int r = row_base + threadIdx.x;
        float v = 0.f, v2 = 0.f;
        int nw = blockDim.x >> 5;
        for (int wp = 0; wp < nw; ++wp) { v += sm[wp][threadIdx.x]; if (swi) v2 += sm2[wp][threadIdx.x]; }
        if (job.a.a) { float sc = __half2float(job.a.scale[r]); v *= sc; v2 *= sc; }
        if (swi) {
            float sw = swishf(v, v2, job.single_silu);
            if (job.out) job.out[(size_t)r * width + col] = sw;
            if (job.rounded) job.rounded[(size_t)r * width + col] = tobf(sw);
            return;
        }
        int off = 0;
        for (int i = 0; i < wi; ++i) off += job.w[i].l.n;
        float vv = (job.head != Head::none) ? logit_val(v, job.head) : v;
        if (job.out) job.out[(size_t)r * width + off + col] = vv;
        if (job.direct[0]) job.direct[wi][(size_t)r * w0.l.n + col] = tobf(vv);
        else if (job.rounded) job.rounded[(size_t)r * width + off + col] = tobf(vv);
        if (job.head != Head::none && tmp_logits) tmp_logits[(size_t)r * width + off + col] = vv;
    }
}




template<bool SWI>
__global__ void gemv_bf16_wmma_kernel(Job job, float* tmp_logits, float* partial, int split) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int row_base = blockIdx.y * 16;
    if (row_base >= job.m) return;
    int width = 0;
    if (SWI) width = job.w[0].l.n;
    else for (int i = 0; i < job.count; ++i) width += job.w[i].l.n;
    const int block_global = blockIdx.x * 64;
    if (block_global >= width) return;
    int wi = 0, block_local = block_global;
    if (!SWI) {
        for (int i = 0; i < job.count; ++i) {
            if (block_local < job.w[i].l.n) { wi = i; break; }
            block_local -= job.w[i].l.n;
        }
    }
    const Weight& w0 = job.w[wi];
    const Weight* w1 = SWI ? &job.w[1] : nullptr;
    const int n_tile = block_local + wave * 16;
    if (n_tile >= w0.l.n) return;
    const int n_row = n_tile + lane_lo;
    const int a_row = row_base + lane_lo;
    const int k = w0.l.k;
    const int G = w0.l.groups();
    const int sp = (split > 1) ? (int)blockIdx.z : 0;
    const int g0 = (split > 1) ? (G * sp) / split : 0;
    const int g1 = (split > 1) ? (G * (sp + 1)) / split : G;
    int kt_lo = g0 * 256 - w0.l.phase; if (kt_lo < 0) kt_lo = 0;
    int kt_hi = g1 * 256 - w0.l.phase; if (kt_hi > k) kt_hi = k;
    kt_lo &= ~15; kt_hi &= ~15;
    f32x8_t acc = {0,0,0,0,0,0,0,0};
    f32x8_t accb = {0,0,0,0,0,0,0,0};
    for (int kt = kt_lo; kt < kt_hi; kt += 16) {
        bf16x16_t a_frag, b_frag, b_frag2;
        load_bf16_frag_x(job.x, a_row, k, kt, job.m, a_frag);
        load_bf16_frag_w(w0, n_row, kt, w0.l.phase, b_frag);
        acc = wmma_bf16(a_frag, b_frag, acc);
        if (SWI) {
            load_bf16_frag_w(*w1, n_row, kt, w1->l.phase, b_frag2);
            accb = wmma_bf16(a_frag, b_frag2, accb);
        }
    }
    const int out_n = n_tile + lane_lo;
    if (out_n >= w0.l.n) return;
    int off = 0; for (int i = 0; i < wi; ++i) off += job.w[i].l.n;
    const int out_w = SWI ? w0.l.n : width;
    const size_t stride = (size_t)job.m * out_w;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int out_m = row_base + 2 * i + lane_hi;
        if (out_m >= job.m) continue;
        int gcol = SWI ? out_n : (off + out_n);
        if (split > 1) {
            size_t pi = (size_t)sp * (SWI ? 2 : 1) * stride + (size_t)out_m * out_w + gcol;
            partial[pi] = acc[i];
            if (SWI) partial[pi + stride] = accb[i];
            continue;
        }
        if (SWI) {
            float sw = swishf(acc[i], accb[i], job.single_silu);
            if (job.out) job.out[(size_t)out_m * width + out_n] = sw;
            if (job.rounded) job.rounded[(size_t)out_m * width + out_n] = tobf(sw);
        } else {
            float v = (job.head != Head::none) ? logit_val(acc[i], job.head) : acc[i];
            size_t oi = (size_t)out_m * width + off + out_n;
            if (job.out) job.out[oi] = v;
            if (job.direct[0]) job.direct[wi][(size_t)out_m * w0.l.n + out_n] = tobf(v);
            else if (job.rounded) job.rounded[oi] = tobf(v);
            if (job.head != Head::none && tmp_logits) tmp_logits[oi] = v;
        }
    }
}


template<bool SWI>
__global__ void reduce_split_kernel(Job job, float* partial, int split, float* tmp_logits, int width) {
    const int out_w = width;
    size_t total = (size_t)job.m * out_w;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t)gridDim.x * blockDim.x) {
        const size_t stride = total;
        float v = 0.f, vb = 0.f;
        for (int sp = 0; sp < split; ++sp) {
            v += partial[(size_t)sp * (SWI ? 2 : 1) * stride + idx];
            if (SWI) vb += partial[(size_t)sp * (SWI ? 2 : 1) * stride + stride + idx];
        }
        int row = (int)(idx / out_w);
        int col = (int)(idx % out_w);
        if (SWI) {
            float sw = swishf(v, vb, job.single_silu);
            if (job.out) job.out[idx] = sw;
            if (job.rounded) job.rounded[idx] = tobf(sw);
            continue;
        }
        int wi = 0, local = col;
        for (int i = 0; i < job.count; ++i) {
            if (local < job.w[i].l.n) { wi = i; break; }
            local -= job.w[i].l.n;
        }
        float vv = (job.head != Head::none) ? logit_val(v, job.head) : v;
        if (job.out) job.out[idx] = vv;
        if (job.direct[0]) job.direct[wi][(size_t)row * job.w[wi].l.n + local] = tobf(vv);
        else if (job.rounded) job.rounded[idx] = tobf(vv);
        if (job.head != Head::none && tmp_logits) tmp_logits[idx] = vv;
    }
}
static float* g_partial = nullptr;
static size_t g_partial_bytes = 0;
static float* partial_buffer(size_t need) {
    if (need > g_partial_bytes) {
        if (g_partial) hipFree(g_partial);
        g_partial = nullptr; g_partial_bytes = 0;
        if (hipMalloc(&g_partial, need) != hipSuccess) { g_partial = nullptr; return nullptr; }
        g_partial_bytes = need;
    }
    return g_partial;
}

template<bool SWI>
__global__ void gemv_a8_wmma_kernel(Job job, float* tmp_logits, float* partial, int split) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;
    const int half = lane >> 4;
    const int row_base = blockIdx.y * 16;
    const int rows = min(16, job.m - row_base);
    if (rows <= 0) return;
    int width = 0;
    if (SWI) width = job.w[0].l.n;
    else for (int i = 0; i < job.count; ++i) width += job.w[i].l.n;
    const int block_global = blockIdx.x * 64;
    if (block_global >= width) return;
    int wi = 0, block_local = block_global;
    if (!SWI) {
        for (int i = 0; i < job.count; ++i) {
            if (block_local < job.w[i].l.n) { wi = i; break; }
            block_local -= job.w[i].l.n;
        }
    }
    const Weight& w0 = job.w[wi];
    const Weight* w1 = SWI ? &job.w[1] : nullptr;
    const int local_row0 = block_local + wave * 16;
    if (local_row0 >= w0.l.n) return;
    const int k = w0.l.k;
    const int G = w0.l.groups();
    const int out_row_off = 0; (void)out_row_off;
    float acc[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float accb[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    const int tok = r16;
    const int rr = row_base + tok;
    const bool valid_tok = tok < rows;
    const int8_t* arow = valid_tok ? (job.a.a + (size_t)rr * k) : nullptr;
    const int sp = (split > 1) ? (int)blockIdx.z : 0;
    const int g0 = (split > 1) ? (G * sp) / split : 0;
    const int g1 = (split > 1) ? (G * (sp + 1)) / split : G;
    for (int g = g0; g < g1; ++g) {
        int lo = g * 256 - w0.l.phase;
        int hi = lo + 256;
        lo = max(lo, 0); hi = min(hi, k);
        v8i_t ci = {0,0,0,0,0,0,0,0};
        v8i_t cib = {0,0,0,0,0,0,0,0};
        for (int kb = lo; kb < hi; kb += 32) {
            v4i_t a0 = {0,0,0,0}, a1 = {0,0,0,0};
            load_a8_frag(w0, local_row0 + r16, kb, a0, a1);
            v4i_t b0 = {0,0,0,0}, b1 = {0,0,0,0};
            if (valid_tok) {
                const int* ap = reinterpret_cast<const int*>(arow + kb);
                b0[0] = ap[0]; b0[1] = ap[1]; b0[2] = ap[2]; b0[3] = ap[3];
                b1[0] = ap[4]; b1[1] = ap[5]; b1[2] = ap[6]; b1[3] = ap[7];
            }
            ci = wmma_i8(a0, b0, ci);
            ci = wmma_i8(a1, b1, ci);
            if (SWI) {
                v4i_t c0 = {0,0,0,0}, c1 = {0,0,0,0};
                load_a8_frag(*w1, local_row0 + r16, kb, c0, c1);
                cib = wmma_i8(c0, b0, cib);
                cib = wmma_i8(c1, b1, cib);
            }
        }
        int asum = (valid_tok && job.a.sums) ? job.a.sums[(size_t)rr * G + g] : 0;
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            int out_row = local_row0 + 2 * kk + half;
            if (out_row < w0.l.n) {
                float2 p0 = decode(param_at(w0, out_row, g));
                acc[kk] += p0.x * (float(ci[kk]) + p0.y * float(asum));
                if (SWI) {
                    float2 p1 = decode(param_at(*w1, out_row, g));
                    accb[kk] += p1.x * (float(cib[kk]) + p1.y * float(asum));
                }
            }
        }
    }
    if (!valid_tok) return;
    float sc = __half2float(job.a.scale[rr]);
    int off = 0;
    for (int i = 0; i < wi; ++i) off += job.w[i].l.n;
    const int out_w = SWI ? w0.l.n : width;
    const size_t stride = (size_t)job.m * out_w;
    #pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        int out_row = local_row0 + 2 * kk + half;
        if (out_row >= w0.l.n) continue;
        float v = acc[kk] * sc;
        int gcol = SWI ? out_row : (off + out_row);
        if (split > 1) {
            size_t pi = (size_t)sp * (SWI ? 2 : 1) * stride + (size_t)rr * out_w + gcol;
            partial[pi] = v;
            if (SWI) partial[pi + stride] = accb[kk] * sc;
            continue;
        }
        if (SWI) {
            float sw = swishf(v, accb[kk] * sc, job.single_silu);
            if (job.out) job.out[(size_t)rr * width + out_row] = sw;
            if (job.rounded) job.rounded[(size_t)rr * width + out_row] = tobf(sw);
            continue;
        }
        float vv = (job.head != Head::none) ? logit_val(v, job.head) : v;
        size_t oi = (size_t)rr * width + off + out_row;
        if (job.out) job.out[oi] = vv;
        if (job.direct[0]) job.direct[wi][(size_t)rr * w0.l.n + out_row] = tobf(vv);
        else if (job.rounded) job.rounded[oi] = tobf(vv);
        if (job.head != Head::none && tmp_logits) tmp_logits[oi] = vv;
    }
}

template<bool SWI>
__global__ void gemv_a8_kernel(Job job, float* tmp_logits) {
    const int row_base = blockIdx.y * 16;
    const int rows = min(16, job.m - row_base);
    if (rows <= 0) return;
    const int col = blockIdx.x * 16 + (threadIdx.x >> 4);
    const int r = threadIdx.x & 15;
    int width = 0;
    if (SWI) width = job.w[0].l.n;
    else for (int i = 0; i < job.count; ++i) width += job.w[i].l.n;
    if (col >= width || r >= rows) return;
    int wi = 0, local_col = col;
    if (!SWI) {
        for (int i = 0; i < job.count; ++i) {
            if (local_col < job.w[i].l.n) { wi = i; break; }
            local_col -= job.w[i].l.n;
        }
    }
    const Weight& w0 = job.w[wi];
    const Weight* w1 = SWI ? &job.w[1] : nullptr;
    const int k = w0.l.k;
    const int G = w0.l.groups();
    const int rr = row_base + r;
    const int8_t* arow = job.a.a + (size_t)rr * k;
    float acc = 0.f, accb = 0.f;
    for (int g = 0; g < G; ++g) {
        int lo = g * 256 - w0.l.phase;
        int hi = lo + 256;
        lo = max(lo, 0); hi = min(hi, k);
        int dot = 0, dotb = 0;
        for (int c = lo; c < hi; c += 4) {
            size_t off0 = w0.l.code(local_col, c);
            unsigned x0 = w0.codes[off0], x1 = w0.codes[off0 + 1];
            unsigned w4 = (x0 & 15u) | ((x0 >> 4) & 15u) << 8 | ((x1 & 15u) << 16) | (((x1 >> 4) & 15u) << 24);
            unsigned a4 = *reinterpret_cast<const unsigned*>(arow + c);
            dot = dot4_u8s8(w4, a4, dot);
            if (SWI) {
                size_t o1 = w1->l.code(local_col, c);
                unsigned y0 = w1->codes[o1], y1 = w1->codes[o1 + 1];
                unsigned w4b = (y0 & 15u) | ((y0 >> 4) & 15u) << 8 | ((y1 & 15u) << 16) | (((y1 >> 4) & 15u) << 24);
                dotb = dot4_u8s8(w4b, a4, dotb);
            }
        }
        float2 p0 = decode(param_at(w0, local_col, g));
        int asum = job.a.sums ? job.a.sums[(size_t)rr * G + g] : 0;
        acc += p0.x * (float(dot) + p0.y * float(asum));
        if (SWI) {
            float2 p1 = decode(param_at(*w1, local_col, g));
            accb += p1.x * (float(dotb) + p1.y * float(asum));
        }
    }
    float sc = __half2float(job.a.scale[rr]);
    float v = acc * sc;
    if (SWI) {
        float sw = swishf(v, accb * sc, job.single_silu);
        if (job.out) job.out[(size_t)rr * width + col] = sw;
        if (job.rounded) job.rounded[(size_t)rr * width + col] = tobf(sw);
        return;
    }
    int off = 0; for (int i = 0; i < wi; ++i) off += job.w[i].l.n;
    float vv = (job.head != Head::none) ? logit_val(v, job.head) : v;
    if (job.out) job.out[(size_t)rr * width + off + local_col] = vv;
    if (job.direct[0]) job.direct[wi][(size_t)rr * w0.l.n + local_col] = tobf(vv);
    else if (job.rounded) job.rounded[(size_t)rr * width + off + local_col] = tobf(vv);
    if (job.head != Head::none && tmp_logits) tmp_logits[(size_t)rr * width + off + local_col] = vv;
}

__global__ void select_top_kernel(Job job, const float* logits) {
    const int row = blockIdx.x;
    if (row >= job.m || !job.top) return;
    const int L = (job.head == Head::draft16) ? 16 : 1;
    const int n = job.w[0].l.n;
    const float* src = job.out ? job.out : logits;
    const int tid = threadIdx.x;
    __shared__ float sm_s[8];
    __shared__ int sm_i[8];
    __shared__ float win_s;
    __shared__ int win_i;
    if (L == 1) {
        const float* rowp = src + (size_t)row * n;
        float best = -CUDART_INF_F; int bid = INT_MAX;
        for (int c = tid; c < n; c += blockDim.x) {
            float sc = rowp[c];
            if (sc > best || (sc == best && c < bid)) { best = sc; bid = c; }
        }
        for (int d = 16; d > 0; d >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, best, d);
            int oi = __shfl_xor_sync(0xffffffffu, bid, d);
            if (os > best || (os == best && oi < bid)) { best = os; bid = oi; }
        }
        int lane = tid & 31, warp = tid >> 5;
        if (lane == 0) { sm_s[warp] = best; sm_i[warp] = bid; }
        __syncthreads();
        if (tid == 0) {
            float b = -CUDART_INF_F; int bi = INT_MAX;
            int nw = blockDim.x >> 5;
            for (int wp = 0; wp < nw; ++wp) {
                if (sm_s[wp] > b || (sm_s[wp] == b && sm_i[wp] < bi)) { b = sm_s[wp]; bi = sm_i[wp]; }
            }
            job.top[row] = Hit{b, job.base_id + bi};
        }
        return;
    }
    Hit local[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) local[i] = Hit{-CUDART_INF_F, INT_MAX};
    const float* rowp = src + (size_t)row * n;
    for (int c = tid; c < n; c += blockDim.x) {
        float sc = rowp[c];
        const Hit& last = local[15];
        if (sc > last.score || (sc == last.score && c < last.id)) {
            Hit h{sc, c};
            int pos = 15;
            while (pos > 0 && (h.score > local[pos - 1].score ||
                   (h.score == local[pos - 1].score && h.id < local[pos - 1].id))) {
                local[pos] = local[pos - 1];
                --pos;
            }
            local[pos] = h;
        }
    }
    __shared__ Hit cand[4096];
    #pragma unroll
    for (int i = 0; i < 16; ++i) cand[tid * 16 + i] = local[i];
    __syncthreads();
    int lane = tid & 31, warp = tid >> 5;
    for (int pass = 0; pass < 16; ++pass) {
        Hit best{-CUDART_INF_F, INT_MAX};
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            Hit h = cand[tid * 16 + j];
            if (h.score > best.score || (h.score == best.score && h.id < best.id)) best = h;
        }
        for (int d = 16; d > 0; d >>= 1) {
            float os = __shfl_xor_sync(0xffffffffu, best.score, d);
            int oi = __shfl_xor_sync(0xffffffffu, best.id, d);
            if (os > best.score || (os == best.score && oi < best.id)) { best.score = os; best.id = oi; }
        }
        if (lane == 0) { sm_s[warp] = best.score; sm_i[warp] = best.id; }
        __syncthreads();
        if (tid == 0) {
            float b = -CUDART_INF_F; int bi = INT_MAX;
            int nw = blockDim.x >> 5;
            for (int wp = 0; wp < nw; ++wp) {
                if (sm_s[wp] > b || (sm_s[wp] == b && sm_i[wp] < bi)) { b = sm_s[wp]; bi = sm_i[wp]; }
            }
            win_s = b; win_i = bi;
            job.top[row * 16 + pass] = Hit{b, job.base_id + bi};
        }
        __syncthreads();
        float ws = win_s; int wi = win_i;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int idx = tid * 16 + j;
            if (cand[idx].id == wi && cand[idx].score == ws) cand[idx].score = -CUDART_INF_F;
        }
        __syncthreads();
    }
}

__global__ void conv_wmma_kernel(const bf* x, const bf* w, bf* y, int m, int n, int k) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    const int row_base = blockIdx.y * 16;
    if (row_base >= m) return;
    const int n_tile = blockIdx.x * 64 + wave * 16;
    if (n_tile >= n) return;
    const int a_row = row_base + lane_lo;
    const int n_row = n_tile + lane_lo;
    f32x8_t acc = {0,0,0,0,0,0,0,0};
    for (int kt = 0; kt < k; kt += 16) {
        bf16x16_t a_frag, b_frag;
        load_bf16_frag_x(x, a_row, k, kt, m, a_frag);
        if (n_row < n) {
            const uint4* p = reinterpret_cast<const uint4*>(w + (size_t)n_row * k + kt);
            uint4 u0 = p[0], u1 = p[1];
            unsigned ww[8] = {u0.x,u0.y,u0.z,u0.w,u1.x,u1.y,u1.z,u1.w};
            b_frag = __builtin_bit_cast(bf16x16_t, ww);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) b_frag[i] = (__bf16)0.0f;
        }
        acc = wmma_bf16(a_frag, b_frag, acc);
    }
    const int out_n = n_tile + lane_lo;
    if (out_n >= n) return;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int out_m = row_base + 2 * i + lane_hi;
        if (out_m < m) y[(size_t)out_m * n + out_n] = tobf(acc[i]);
    }
}

__global__ void conv_kernel(const bf* x, const bf* w, bf* y, int m, int n, int k) {
    const int col = blockIdx.x;
    const int row_base = blockIdx.y * 16;
    const int rows = min(16, m - row_base);
    if (rows <= 0 || col >= n) return;
    float acc[16];
    for (int r = 0; r < 16; ++r) acc[r] = 0.f;
    for (int c = threadIdx.x; c < k; c += blockDim.x) {
        float wv = bfval(w[(size_t)col * k + c]);
        for (int r = 0; r < rows; ++r) acc[r] += wv * bfval(x[(size_t)(row_base + r) * k + c]);
    }
    __shared__ float sm[8][16];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int r = 0; r < rows; ++r) {
        float v = acc[r];
        for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (lane == 0) sm[warp][r] = v;
    }
    __syncthreads();
    if (threadIdx.x < rows) {
        float v = 0.f;
        int nw = blockDim.x >> 5;
        for (int wp = 0; wp < nw; ++wp) v += sm[wp][threadIdx.x];
        y[(size_t)(row_base + threadIdx.x) * n + col] = tobf(v);
    }
}
} // namespace

cudaError_t quantize(const bf* x, int m, int k, int phase, A8 a, bf* qdq,
                     const half* fixed_scale, cudaStream_t stream) {
    quant_kernel<<<(m + 255) / 256, 256, 0, stream>>>(x, m, k, phase, a, qdq, fixed_scale);
    return hipGetLastError();
}

size_t workspace(const Job& job) {
    if (job.m < 1 || job.count < 1) return 0;
    int width = 0;
    if (job.swiglu) width = job.w[0].l.n;
    else for (int i = 0; i < job.count; ++i) width += job.w[i].l.n;
    if (width <= 0) return 0;
    size_t need = 0;
    // Head without a full-logit buffer stages its [M,N] logits in scratch.
    if (job.head != Head::none && !job.out) need += (size_t)job.m * width * sizeof(float);
    // Split-K partials: mirror the split choice in launch().
    int split = 1;
    if (job.head == Head::none) {
        if (job.a.a) {
            if (width <= 512) split = 8;
            else if (width <= 8192) split = 4;
            else if (width < 16000) split = 4;
        } else {
            if (width <= 8192) split = 4;
            else if (width < 16000) split = 2;
        }
        int G = job.w[0].l.groups();
        if (split > G) split = G;
    }
    need += (size_t)split * (job.swiglu ? 2 : 1) * (size_t)job.m * width * sizeof(float);
    return need;
}


static int8_t* g_fast_q8 = nullptr;
static half* g_fast_q8_scale = nullptr;
static int* g_fast_q8_sums = nullptr;
void hip_prepare() {
    if (g_fast_q8) return;
    hipSetDevice(0);
    if (hipMalloc((void**)&g_fast_q8, 4u << 20) != hipSuccess) g_fast_q8 = nullptr;
    if (hipMalloc((void**)&g_fast_q8_scale, 1024 * sizeof(half)) != hipSuccess) g_fast_q8_scale = nullptr;
    if (hipMalloc((void**)&g_fast_q8_sums, 8192 * sizeof(int)) != hipSuccess) g_fast_q8_sums = nullptr;
}

cudaError_t launch(const Job& job, void* scratch, size_t bytes, cudaStream_t stream) {
    if (job.m < 1 || job.count < 1) return hipErrorInvalidValue;
    int width = 0;
    if (job.swiglu) width = job.w[0].l.n;
    else for (int i = 0; i < job.count; ++i) width += job.w[i].l.n;
    if (width <= 0) return hipErrorInvalidValue;
    float* tmp = nullptr;
    if (job.head != Head::none && !job.out) {
        if (!scratch || bytes < (size_t)job.m * width * sizeof(float)) return hipErrorInvalidValue;
        tmp = reinterpret_cast<float*>(scratch);
    }
    bool fast_head = false;
    Job fast_job;
    if (!job.a.a && job.head == Head::draft16 && job.x && job.count == 1 &&
        job.m <= 16 && job.w[0].l.k <= 16384 && g_fast_q8 && g_fast_q8_scale && g_fast_q8_sums) {
        fast_job = job;
        fast_job.a.a = g_fast_q8;
        fast_job.a.scale = g_fast_q8_scale;
        fast_job.a.sums = g_fast_q8_sums;
        quant_kernel<<<1, 32, 0, stream>>>(job.x, job.m, job.w[0].l.k, 0, fast_job.a, nullptr, nullptr);
        fast_head = true;
    }
    if (fast_head) {
        dim3 grid_w((width + 63) / 64, (job.m + 15) / 16, 1);
        gemv_a8_wmma_kernel<false><<<grid_w, 128, 0, stream>>>(fast_job, tmp, nullptr, 1);
    } else if (job.a.a) {
#if GLIMMER_HIP_WMMA_I8
        int G = job.w[0].l.groups();
        int split = 1;
        if (job.head == Head::none && !job.swiglu) {
            if (width <= 512) split = 8; else if (width <= 8192) split = 4; else if (width < 16000) split = 4;
            if (split > G) split = G;
        }
        float* part = nullptr;
        if (split > 1) {
            size_t need = (size_t)split * (size_t)job.m * width * sizeof(float);
            if (scratch && bytes >= need) part = reinterpret_cast<float*>(scratch);
            else split = 1;
        }
        dim3 grid_w((width + 63) / 64, (job.m + 15) / 16, split);
        if (job.swiglu) gemv_a8_wmma_kernel<true><<<grid_w, 128, 0, stream>>>(job, tmp, part, split);
        else gemv_a8_wmma_kernel<false><<<grid_w, 128, 0, stream>>>(job, tmp, part, split);
        if (split > 1) {
            size_t total = (size_t)job.m * width;
            unsigned blocks = (unsigned)((total + 255) / 256);
            if (blocks > 4096) blocks = 4096;
            if (job.swiglu) reduce_split_kernel<true><<<blocks, 256, 0, stream>>>(job, part, split, tmp, width);
            else reduce_split_kernel<false><<<blocks, 256, 0, stream>>>(job, part, split, tmp, width);
        }
#else
        dim3 grid_a8((width + 15) / 16, (job.m + 15) / 16);
        if (job.swiglu) gemv_a8_kernel<true><<<grid_a8, 256, 0, stream>>>(job, tmp);
        else gemv_a8_kernel<false><<<grid_a8, 256, 0, stream>>>(job, tmp);
#endif
    } else {
        int G = job.w[0].l.groups();
        int split = 1;
        if (job.head == Head::none) {
            if (width <= 8192) split = 4; else if (width < 16000) split = 2;
            if (split > G) split = G;
        }
        float* part = nullptr;
        if (split > 1) {
            size_t need = (size_t)split * (job.swiglu ? 2 : 1) * (size_t)job.m * width * sizeof(float);
            if (scratch && bytes >= need) part = reinterpret_cast<float*>(scratch);
            else split = 1;
        }
        dim3 grid_b((width + 63) / 64, (job.m + 15) / 16, split);
        if (job.swiglu) gemv_bf16_wmma_kernel<true><<<grid_b, 128, 0, stream>>>(job, tmp, part, split);
        else gemv_bf16_wmma_kernel<false><<<grid_b, 128, 0, stream>>>(job, tmp, part, split);
        if (split > 1) {
            size_t total = (size_t)job.m * width;
            unsigned blocks = (unsigned)((total + 255) / 256);
            if (blocks > 4096) blocks = 4096;
            if (job.swiglu) reduce_split_kernel<true><<<blocks, 256, 0, stream>>>(job, part, split, tmp, width);
            else reduce_split_kernel<false><<<blocks, 256, 0, stream>>>(job, part, split, tmp, width);
        }
    }
    auto e = hipGetLastError();
    if (e != hipSuccess) return e;
    if (job.head != Head::none && job.top) {
        select_top_kernel<<<job.m, 256, 0, stream>>>(job, tmp);
        e = hipGetLastError();
    }
    return e;
}

cudaError_t swiglu_a8(const Job&, A8, float*, cudaStream_t) { return hipErrorNotSupported; }

cudaError_t conv_projection(const bf* x, const bf* w, bf* y, int n, int k, cudaStream_t stream) {
    return conv_prefill(x, w, y, 16, n, k, stream);
}

cudaError_t conv_prefill(const bf* x, const bf* w, bf* y, int m, int n, int k, cudaStream_t stream) {
    if (m < 1 || n < 1) return hipErrorInvalidValue;
    dim3 grid(n, (m + 15) / 16);
    if (n >= 64) {
        dim3 g((n + 63) / 64, (m + 15) / 16);
        conv_wmma_kernel<<<g, 128, 0, stream>>>(x, w, y, m, n, k);
    } else {
        conv_kernel<<<grid, 256, 0, stream>>>(x, w, y, m, n, k);
    }
    return hipGetLastError();
}
} // namespace glimmer::linear
