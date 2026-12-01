// Seppia — kernel CUDA per gli esperti MoE di Inkling 2 Mini su Ampere (RTX 3080 Ti, sm_86).
//
// Ampere non ha tensor core FP4/FP8: i pesi restano NVFP4/MXFP8 in VRAM (4,5 / 8,2 MB per esperto) e vengono
// decompressi nei registri (W4A16 / W8A16). Il decode è limitato dalla banda (912 GB/s), quindi conta solo leggere
// ogni byte una volta, in modo coalescente.
//
// * moe_gateup: un warp per coppia di righe (gate j, up j: righe interlacciate 2j/2j+1 del checkpoint), SwiGLU con
//   softcap fuso nell'epilogo -> h[A, I] fp32. A = token * top-k assegnazioni.
// * moe_down: mezzo warp per riga -> y[A, H] fp32, già moltiplicato per peso di routing e fattore dell'esperto.
// * moe_reduce: somma delle top-k uscite (+ eventuale contributo calcolato dalla CPU) -> bf16.
// * dequant: record -> bf16 per il prefill, dove si usa una GEMM cuBLAS sui tensor core.
//
// Un esperto non presente in VRAM ha slot = -1: il kernel scrive zeri e il contributo arriva dalla CPU.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace seppia {

constexpr int FMT_NVFP4 = 0;
constexpr int FMT_MXFP8 = 1;

__constant__ float kE2M1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// E4M3 -> float diviso 2^8 (stessi bit spostati in un FP16; vale anche per i subnormali)
__device__ __forceinline__ float e4m3_div256(uint32_t b) {
  const unsigned short h = (unsigned short)(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7));
  return __half2float(__ushort_as_half(h));
}
__device__ __forceinline__ float e8m0_mul256(uint32_t s) { return __int_as_float((int)((s + 8u) << 23)); }

__device__ __forceinline__ float softcapf(float v, float cap) { return tanhf(v / cap) * cap; }

__device__ __forceinline__ void load8(const __nv_bfloat16* p, float* v) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}
__device__ __forceinline__ void load8(const float* p, float* v) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  const float4 b = *reinterpret_cast<const float4*>(p + 4);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void load4(const __nv_bfloat16* p, float* v) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(b[0]), f1 = __bfloat1622float2(b[1]);
  v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}
__device__ __forceinline__ void load4(const float* p, float* v) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
}

// Prodotto scalare di una riga quantizzata con x, distribuito su LANES thread (ritorna la somma parziale del thread).
template <int FMT, int LANES, typename TX>
__device__ __forceinline__ float row_dot(const uint8_t* __restrict__ wsec, const uint8_t* __restrict__ ssec,
                                         int64_t row, int C, const TX* __restrict__ x, const float* lut, int lane) {
  float acc = 0.f;
  if (FMT == FMT_NVFP4) {
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(wsec + row * (C / 2));
    const uint8_t* sr = ssec + row * (C / 16);
    for (int w = lane; w < C / 8; w += LANES) {
      const uint32_t wd = __ldg(wr + w);
      float xv[8];
      load8(x + 8 * w, xv);
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) s = fmaf(lut[(wd >> (4 * k)) & 0xFu], xv[k], s);
      acc = fmaf(s, e4m3_div256(__ldg(sr + (w >> 1))), acc);
    }
    return acc * 256.f;
  } else {
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(wsec + row * C);
    const uint8_t* sr = ssec + row * (C / 32);
    for (int w = lane; w < C / 4; w += LANES) {
      const uint32_t wd = __ldg(wr + w);
      float xv[4];
      load4(x + 4 * w, xv);
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) s = fmaf(e4m3_div256((wd >> (8 * k)) & 0xFFu), xv[k], s);
      acc = fmaf(s, e8m0_mul256(__ldg(sr + (w >> 3))), acc);
    }
    return acc;
  }
}

template <int WIDTH>
__device__ __forceinline__ float group_sum(float v, unsigned mask) {
#pragma unroll
  for (int o = WIDTH / 2; o > 0; o >>= 1) v += __shfl_xor_sync(mask, v, o);
  return v;
}

struct Sections {
  int64_t gu_w, gu_s, dn_w, dn_s;
};

constexpr int PAIRS_PER_WARP = 4;
constexpr int ROWS_PER_HALF = 4;
constexpr int THREADS = 256;

template <int FMT>
__global__ void __launch_bounds__(THREADS) gateup_kernel(const uint8_t* __restrict__ pool, int64_t stride,
                                                         const int* __restrict__ slot_map, const int* __restrict__ ids,
                                                         const __nv_bfloat16* __restrict__ x,
                                                         const float* __restrict__ factors, float* __restrict__ hout,
                                                         int H, int I, int topk, Sections sec, float gcap, float ucap) {
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = kE2M1[threadIdx.x];
  __syncthreads();
  const int a = blockIdx.y;
  const int e = ids[a];
  const int slot = slot_map[e];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int j0 = (blockIdx.x * (THREADS / 32) + warp) * PAIRS_PER_WARP;
  float* hrow = hout + (int64_t)a * I;
  if (slot < 0) {
    if (lane < PAIRS_PER_WARP && j0 + lane < I) hrow[j0 + lane] = 0.f;
    return;
  }
  const uint8_t* rec = pool + (int64_t)slot * stride;
  const __nv_bfloat16* xr = x + (int64_t)(a / topk) * H;
  const float f0 = FMT == FMT_NVFP4 ? factors[2 * e] : 1.f;
#pragma unroll
  for (int p = 0; p < PAIRS_PER_WARP; ++p) {
    const int j = j0 + p;
    if (j >= I) break;  // uniforme nel warp
    float g = row_dot<FMT, 32>(rec + sec.gu_w, rec + sec.gu_s, 2LL * j, H, xr, lut, lane);
    float u = row_dot<FMT, 32>(rec + sec.gu_w, rec + sec.gu_s, 2LL * j + 1, H, xr, lut, lane);
    g = group_sum<32>(g, 0xffffffffu) * f0;
    u = group_sum<32>(u, 0xffffffffu) * f0;
    if (lane == 0) hrow[j] = softcapf(g, gcap) * (1.f / (1.f + __expf(-g))) * softcapf(u, ucap);
  }
}

template <int FMT>
__global__ void __launch_bounds__(THREADS) down_kernel(const uint8_t* __restrict__ pool, int64_t stride,
                                                       const int* __restrict__ slot_map, const int* __restrict__ ids,
                                                       const float* __restrict__ h, const float* __restrict__ factors,
                                                       const float* __restrict__ wts, float* __restrict__ y, int H,
                                                       int I, Sections sec) {
  __shared__ float lut[16];
  if (threadIdx.x < 16) lut[threadIdx.x] = kE2M1[threadIdx.x];
  __syncthreads();
  const int a = blockIdx.y;
  const int e = ids[a];
  const int slot = slot_map[e];
  const int half = threadIdx.x >> 4, hl = threadIdx.x & 15;
  const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
  const int r0 = (blockIdx.x * (THREADS / 16) + half) * ROWS_PER_HALF;
  float* yrow = y + (int64_t)a * H;
  if (slot < 0) {
    if (hl < ROWS_PER_HALF && r0 + hl < H) yrow[r0 + hl] = 0.f;
    return;
  }
  const uint8_t* rec = pool + (int64_t)slot * stride;
  const float scale = (FMT == FMT_NVFP4 ? factors[2 * e + 1] : 1.f) * wts[a];
  const float* hr = h + (int64_t)a * I;
#pragma unroll
  for (int p = 0; p < ROWS_PER_HALF; ++p) {
    const int r = r0 + p;
    if (r >= H) break;  // uniforme nel mezzo warp
    float v = row_dot<FMT, 16>(rec + sec.dn_w, rec + sec.dn_s, r, I, hr, lut, hl);
    v = group_sum<16>(v, mask);
    if (hl == 0) yrow[r] = v * scale;
  }
}

__global__ void reduce_kernel(const float* __restrict__ y, const float* __restrict__ cpu, __nv_bfloat16* __restrict__ out,
                              int T, int H, int topk) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (int64_t)T * H) return;
  const int64_t t = i / H, c = i % H;
  float s = cpu ? cpu[i] : 0.f;
  for (int k = 0; k < topk; ++k) s += y[(t * topk + k) * H + c];
  out[i] = __float2bfloat16(s);
}

template <int FMT>
__global__ void dequant_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ s, int rows, int cols,
                               float factor, __nv_bfloat16* __restrict__ out) {
  const int vals = FMT == FMT_NVFP4 ? 8 : 4;
  const int64_t words = (int64_t)rows * cols / vals;
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= words) return;
  const uint32_t wd = reinterpret_cast<const uint32_t*>(w)[i];
  const int64_t first = i * vals;  // indice del primo elemento (righe contigue)
  if (FMT == FMT_NVFP4) {
    const float sc = e4m3_div256(s[first / 16]) * 256.f * factor;
    __align__(16) __nv_bfloat16 o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = __float2bfloat16(kE2M1[(wd >> (4 * k)) & 0xFu] * sc);
    *reinterpret_cast<uint4*>(out + first) = *reinterpret_cast<uint4*>(o);
  } else {
    const float sc = e8m0_mul256(s[first / 32]);
    __align__(8) __nv_bfloat16 o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = __float2bfloat16(e4m3_div256((wd >> (8 * k)) & 0xFFu) * sc);
    *reinterpret_cast<uint2*>(out + first) = *reinterpret_cast<uint2*>(o);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Launcher (puntatori grezzi, stream esplicito)
// ---------------------------------------------------------------------------------------------------------------

void launch_moe_gemv(int fmt, const uint8_t* pool, int64_t stride, const int* slot_map, const int* ids,
                     const __nv_bfloat16* x, const float* factors, const float* wts, float* h, float* y, int A, int H,
                     int I, int topk, int64_t gu_w, int64_t gu_s, int64_t dn_w, int64_t dn_s, float gcap, float ucap,
                     cudaStream_t stream) {
  if (A == 0) return;
  const Sections sec{gu_w, gu_s, dn_w, dn_s};
  const dim3 g1((I + (THREADS / 32) * PAIRS_PER_WARP - 1) / ((THREADS / 32) * PAIRS_PER_WARP), A);
  const dim3 g2((H + (THREADS / 16) * ROWS_PER_HALF - 1) / ((THREADS / 16) * ROWS_PER_HALF), A);
  if (fmt == FMT_NVFP4) {
    gateup_kernel<FMT_NVFP4><<<g1, THREADS, 0, stream>>>(pool, stride, slot_map, ids, x, factors, h, H, I, topk, sec,
                                                         gcap, ucap);
    down_kernel<FMT_NVFP4><<<g2, THREADS, 0, stream>>>(pool, stride, slot_map, ids, h, factors, wts, y, H, I, sec);
  } else {
    gateup_kernel<FMT_MXFP8><<<g1, THREADS, 0, stream>>>(pool, stride, slot_map, ids, x, factors, h, H, I, topk, sec,
                                                         gcap, ucap);
    down_kernel<FMT_MXFP8><<<g2, THREADS, 0, stream>>>(pool, stride, slot_map, ids, h, factors, wts, y, H, I, sec);
  }
}

void launch_moe_reduce(const float* y, const float* cpu, __nv_bfloat16* out, int T, int H, int topk,
                       cudaStream_t stream) {
  const int64_t n = (int64_t)T * H;
  if (n == 0) return;
  reduce_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(y, cpu, out, T, H, topk);
}

void launch_dequant(int fmt, const uint8_t* w, const uint8_t* s, int rows, int cols, float factor,
                    __nv_bfloat16* out, cudaStream_t stream) {
  const int vals = fmt == FMT_NVFP4 ? 8 : 4;
  const int64_t words = (int64_t)rows * cols / vals;
  const unsigned blocks = (unsigned)((words + 255) / 256);
  if (fmt == FMT_NVFP4)
    dequant_kernel<FMT_NVFP4><<<blocks, 256, 0, stream>>>(w, s, rows, cols, factor, out);
  else
    dequant_kernel<FMT_MXFP8><<<blocks, 256, 0, stream>>>(w, s, rows, cols, factor, out);
}

}  // namespace seppia
