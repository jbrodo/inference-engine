// Seppia — attention per il decode (1 query) in stile flash-decoding, per Inkling 2.
//
// Perché un kernel dedicato: con una sola query il kernel "efficient" di PyTorch parallelizza solo sulle teste
// (24 blocchi per 32k chiavi) e il percorso matmul bf16 arrotonda i logit (|logit| fino a ~45) a 8 bit di mantissa.
// Qui: split-K sulle chiavi, una CTA per (blocco di chiavi, testa KV) che serve tutte le G teste query del gruppo
// (GQA: ogni chiave viene letta una volta), accumulo fp32 con softmax online, e nello stesso passaggio:
//   * maschera (slot vuoti, causalità, finestra scorrevole),
//   * bias di posizione relativa (tabella [nh, R] indicizzata dalla distanza),
//   * sink: un logit extra con valore nullo, aggiunto nella fase di combinazione.
// Le chiavi oltre la posizione corrente sono vuote (kpos = -1) e vengono saltate senza leggere K/V, quindi il costo
// segue la lunghezza reale del contesto anche quando il CUDA graph è catturato sul buffer massimo.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace seppia {

constexpr int ATT_HD = 128;      // head_dim di Inkling 2 Mini
constexpr int ATT_WARPS = 4;
constexpr int ATT_CHUNK = 256;   // chiavi per CTA
constexpr int ATT_MAXG = 8;      // teste query per testa KV

template <int G>
__global__ void __launch_bounds__(ATT_WARPS * 32)
decode_attn_partial(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ K,
                    const __nv_bfloat16* __restrict__ V, const int64_t* __restrict__ kpos,
                    const int64_t* __restrict__ qpos_ptr, const float* __restrict__ rel, int S, int64_t kvstride, int nkv, int R,
                    int window, float scale, float* __restrict__ part_m, float* __restrict__ part_l,
                    float* __restrict__ part_acc) {
  const int chunk = blockIdx.x, kvh = blockIdx.y, nh = nkv * G;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t qpos = *qpos_ptr;

  float qv[G][4];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const __nv_bfloat16* qh = q + (int64_t)(kvh * G + g) * ATT_HD + lane * 4;
#pragma unroll
    for (int d = 0; d < 4; ++d) qv[g][d] = __bfloat162float(qh[d]) * scale;
  }
  float m[G], l[G], acc[G][4];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    m[g] = -INFINITY; l[g] = 0.f;
#pragma unroll
    for (int d = 0; d < 4; ++d) acc[g][d] = 0.f;
  }

  const __nv_bfloat16* Kh = K + (int64_t)kvh * kvstride;
  const __nv_bfloat16* Vh = V + (int64_t)kvh * kvstride;
  const int j0 = chunk * ATT_CHUNK, j1 = min(S, j0 + ATT_CHUNK);
  for (int j = j0 + warp; j < j1; j += ATT_WARPS) {
    const int64_t kp = kpos[j];
    if (kp < 0) continue;  // vuoto o sink (gestito nella combinazione)
    const int64_t dist = qpos - kp;
    if (dist < 0 || (window > 0 && dist >= window)) continue;
    const uint2 kraw = *reinterpret_cast<const uint2*>(Kh + (int64_t)j * ATT_HD + lane * 4);
    const uint2 vraw = *reinterpret_cast<const uint2*>(Vh + (int64_t)j * ATT_HD + lane * 4);
    const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kraw);
    const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vraw);
    const float2 k01 = __bfloat1622float2(kb[0]), k23 = __bfloat1622float2(kb[1]);
    const float2 v01 = __bfloat1622float2(vb[0]), v23 = __bfloat1622float2(vb[1]);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float s = qv[g][0] * k01.x + qv[g][1] * k01.y + qv[g][2] * k23.x + qv[g][3] * k23.y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (dist < R) s += rel[(int64_t)(kvh * G + g) * R + dist];
      const float mn = fmaxf(m[g], s);
      const float corr = __expf(m[g] - mn), p = __expf(s - mn);
      l[g] = l[g] * corr + p;
      acc[g][0] = acc[g][0] * corr + p * v01.x;
      acc[g][1] = acc[g][1] * corr + p * v01.y;
      acc[g][2] = acc[g][2] * corr + p * v23.x;
      acc[g][3] = acc[g][3] * corr + p * v23.y;
      m[g] = mn;
    }
  }

  // combinazione dei warp della CTA
  __shared__ float sm[ATT_WARPS][G], sl[ATT_WARPS][G], sacc[ATT_WARPS][G][ATT_HD];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    if (lane == 0) { sm[warp][g] = m[g]; sl[warp][g] = l[g]; }
#pragma unroll
    for (int d = 0; d < 4; ++d) sacc[warp][g][lane * 4 + d] = acc[g][d];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < G * ATT_HD; idx += blockDim.x) {
    const int g = idx / ATT_HD, d = idx % ATT_HD;
    float M = -INFINITY;
    for (int w = 0; w < ATT_WARPS; ++w) M = fmaxf(M, sm[w][g]);
    float L = 0.f, A = 0.f;
    if (M > -INFINITY) {
      for (int w = 0; w < ATT_WARPS; ++w) {
        const float c = __expf(sm[w][g] - M);
        L += sl[w][g] * c;
        A += sacc[w][g][d] * c;
      }
    }
    const int h = kvh * G + g;
    const int64_t pi = (int64_t)chunk * nh + h;
    part_acc[pi * ATT_HD + d] = A;
    if (d == 0) { part_m[pi] = M; part_l[pi] = L; }
  }
}

__global__ void decode_attn_combine(const float* __restrict__ part_m, const float* __restrict__ part_l,
                                    const float* __restrict__ part_acc, const float* __restrict__ sinks, int nchunks,
                                    int nh, __nv_bfloat16* __restrict__ out) {
  const int h = blockIdx.x, d = threadIdx.x;
  const float sink = sinks[h];
  float M = sink;
  for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part_m[(int64_t)c * nh + h]);
  float L = __expf(sink - M), A = 0.f;  // il sink ha valore nullo: contribuisce solo al denominatore
  for (int c = 0; c < nchunks; ++c) {
    const int64_t pi = (int64_t)c * nh + h;
    const float pm = part_m[pi];
    if (pm == -INFINITY) continue;
    const float w = __expf(pm - M);
    L += part_l[pi] * w;
    A += part_acc[pi * ATT_HD + d] * w;
  }
  out[(int64_t)h * ATT_HD + d] = __float2bfloat16(A / L);
}

int decode_attn_chunks(int S) { return (S + ATT_CHUNK - 1) / ATT_CHUNK; }

bool launch_decode_attention(const __nv_bfloat16* q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                             const int64_t* kpos, const int64_t* qpos, const float* rel, const float* sinks, int S,
                             int64_t kvstride, int nh, int nkv, int hd, int R, int window, float scale, float* part_m, float* part_l,
                             float* part_acc, __nv_bfloat16* out, cudaStream_t stream) {
  if (hd != ATT_HD || nh % nkv != 0) return false;
  const int G = nh / nkv;
  const dim3 grid(decode_attn_chunks(S), nkv);
  const int threads = ATT_WARPS * 32;
#define SEPPIA_ATT_CASE(GG)                                                                                      \
  case GG:                                                                                                       \
    decode_attn_partial<GG><<<grid, threads, 0, stream>>>(q, K, V, kpos, qpos, rel, S, kvstride, nkv, R, window, scale, \
                                                          part_m, part_l, part_acc);                             \
    break;
  switch (G) {
    SEPPIA_ATT_CASE(1)
    SEPPIA_ATT_CASE(2)
    SEPPIA_ATT_CASE(3)
    SEPPIA_ATT_CASE(4)
    SEPPIA_ATT_CASE(6)
    SEPPIA_ATT_CASE(8)
    default:
      return false;
  }
#undef SEPPIA_ATT_CASE
  decode_attn_combine<<<nh, ATT_HD, 0, stream>>>(part_m, part_l, part_acc, sinks, grid.x, nh, out);
  return true;
}

}  // namespace seppia
