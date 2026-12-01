// Seppia — prodotto matrice-vettore con pesi int8 per riga (W8A16) per il decode di un token.
//
// y[n] = scale[n] * sum_k q[n, k] * x[k]      q int8 [N, K], scale fp32 [N], x bf16 [K], y bf16 [N]
//
// Il decode è limitato dalla banda: i pesi densi (attention, gate, lm_head) in bf16 pesano 2,3 GB e vengono riletti
// per ogni applicazione di layer (48 per token). In int8 si leggono la metà dei byte. Un warp legge una riga con
// caricamenti da 16 byte contigui fra le corsie; i 16*ceil(K/512) valori di x che servono a una corsia restano nei
// registri per tutte le righe che il warp elabora. Vale per K <= 3072 e multiplo di 16.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace seppia {

constexpr int W8_WARPS = 8;
constexpr int W8_MAX_CHUNKS = 6;  // chunk da 16 valori per corsia: K <= 6 * 32 * 16 = 3072

template <int ROWS>
__global__ void __launch_bounds__(W8_WARPS * 32)
w8_gemv_kernel(const int8_t* __restrict__ q, const float* __restrict__ scale, const __nv_bfloat16* __restrict__ x,
               __nv_bfloat16* __restrict__ y, int N, int K) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int nchunk = K / 16;
  float xr[W8_MAX_CHUNKS][16];
#pragma unroll
  for (int i = 0; i < W8_MAX_CHUNKS; ++i) {
    const int c = lane + 32 * i;
#pragma unroll
    for (int j = 0; j < 16; ++j) xr[i][j] = 0.f;
    if (c < nchunk) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint4 raw = *reinterpret_cast<const uint4*>(x + 16 * c + 8 * h);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
          const float2 f = __bfloat1622float2(b[t]);
          xr[i][8 * h + 2 * t] = f.x;
          xr[i][8 * h + 2 * t + 1] = f.y;
        }
      }
    }
  }
  const int64_t first = ((int64_t)blockIdx.x * W8_WARPS + warp) * ROWS;
#pragma unroll 1
  for (int r = 0; r < ROWS; ++r) {
    const int64_t n = first + r;
    if (n >= N) break;  // uniforme nel warp
    const int8_t* row = q + n * K;
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < W8_MAX_CHUNKS; ++i) {
      const int c = lane + 32 * i;
      if (c < nchunk) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + 16 * c));
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 16; ++j) acc = fmaf((float)b[j], xr[i][j], acc);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[n] = __float2bfloat16(acc * scale[n]);
  }
}

bool launch_w8_gemv(const int8_t* q, const float* scale, const __nv_bfloat16* x, __nv_bfloat16* y, int N, int K,
                    cudaStream_t stream) {
  if (K % 16 != 0 || K > W8_MAX_CHUNKS * 32 * 16 || N <= 0) return false;
  // matrici piccole: una riga per warp, per riempire la GPU; grandi (lm_head): più righe, x caricato una volta
  if (N <= 8192) {
    w8_gemv_kernel<1><<<(N + W8_WARPS - 1) / W8_WARPS, W8_WARPS * 32, 0, stream>>>(q, scale, x, y, N, K);
  } else {
    w8_gemv_kernel<4><<<(N + 4 * W8_WARPS - 1) / (4 * W8_WARPS), W8_WARPS * 32, 0, stream>>>(q, scale, x, y, N, K);
  }
  return true;
}

}  // namespace seppia
