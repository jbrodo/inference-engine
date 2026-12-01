// Binding torch per i kernel CUDA di Seppia.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

namespace seppia {
void launch_moe_gemv(int fmt, const uint8_t* pool, int64_t stride, const int* slot_map, const int* ids,
                     const __nv_bfloat16* x, const float* factors, const float* wts, float* h, float* y, int A, int H,
                     int I, int topk, int64_t gu_w, int64_t gu_s, int64_t dn_w, int64_t dn_s, float gcap, float ucap,
                     cudaStream_t stream);
void launch_moe_reduce(const float* y, const float* cpu, __nv_bfloat16* out, int T, int H, int topk,
                       cudaStream_t stream);
void launch_dequant(int fmt, const uint8_t* w, const uint8_t* s, int rows, int cols, float factor, __nv_bfloat16* out,
                    cudaStream_t stream);
int decode_attn_chunks(int S);
bool launch_decode_attention(const __nv_bfloat16* q, const __nv_bfloat16* K, const __nv_bfloat16* V,
                             const int64_t* kpos, const int64_t* qpos, const float* rel, const float* sinks, int S,
                             int64_t kvstride, int nh, int nkv, int hd, int R, int window, float scale, float* part_m, float* part_l,
                             float* part_acc, __nv_bfloat16* out, cudaStream_t stream);
bool launch_w8_gemv(const int8_t* q, const float* scale, const __nv_bfloat16* x, __nv_bfloat16* y, int N, int K,
                    cudaStream_t stream);
}  // namespace seppia

#define CHECK_CUDA(t) TORCH_CHECK((t).is_cuda() && (t).is_contiguous(), #t " deve essere CUDA e contiguo")

// Esperti in VRAM per un layer. pool u8[S, stride]; slot_map i32[E]; ids i32[T, k]; x bf16[T, H]; wts f32[T, k].
// Ritorna y f32[T*k, H] (zeri per gli esperti non in VRAM).
torch::Tensor moe_gemv(torch::Tensor pool, torch::Tensor slot_map, torch::Tensor ids, torch::Tensor x,
                       torch::Tensor factors, torch::Tensor wts, int64_t fmt, int64_t H, int64_t I, int64_t gu_w,
                       int64_t gu_s, int64_t dn_w, int64_t dn_s, double gcap, double ucap) {
  CHECK_CUDA(pool); CHECK_CUDA(slot_map); CHECK_CUDA(ids); CHECK_CUDA(x); CHECK_CUDA(factors); CHECK_CUDA(wts);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16, "x deve essere bf16");
  TORCH_CHECK(ids.scalar_type() == at::kInt && slot_map.scalar_type() == at::kInt);
  TORCH_CHECK(H % 32 == 0 && I % 32 == 0);
  const at::cuda::CUDAGuard guard(x.device());
  const int T = x.size(0), k = ids.size(1), A = T * k;
  auto opts = x.options().dtype(at::kFloat);
  auto h = torch::empty({A, I}, opts);
  auto y = torch::empty({A, H}, opts);
  seppia::launch_moe_gemv((int)fmt, pool.data_ptr<uint8_t>(), pool.size(1), slot_map.data_ptr<int>(),
                          ids.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                          factors.data_ptr<float>(), wts.data_ptr<float>(), h.data_ptr<float>(), y.data_ptr<float>(),
                          A, (int)H, (int)I, k, gu_w, gu_s, dn_w, dn_s, (float)gcap, (float)ucap,
                          at::cuda::getCurrentCUDAStream());
  return y;
}

// out bf16[T, H] = somma delle top-k righe di y (+ cpu f32[T, H] opzionale)
torch::Tensor moe_reduce(torch::Tensor y, int64_t topk, c10::optional<torch::Tensor> cpu) {
  CHECK_CUDA(y);
  const at::cuda::CUDAGuard guard(y.device());
  const int H = y.size(1), T = y.size(0) / topk;
  auto out = torch::empty({T, H}, y.options().dtype(at::kBFloat16));
  const float* cp = nullptr;
  if (cpu.has_value()) {
    CHECK_CUDA(*cpu);
    cp = cpu->data_ptr<float>();
  }
  seppia::launch_moe_reduce(y.data_ptr<float>(), cp, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, H,
                            (int)topk, at::cuda::getCurrentCUDAStream());
  return out;
}

// Dequantizza una sezione (pesi + scale) di un record già in VRAM -> bf16[rows, cols]
torch::Tensor dequant(torch::Tensor w, torch::Tensor s, int64_t fmt, int64_t rows, int64_t cols, double factor) {
  CHECK_CUDA(w); CHECK_CUDA(s);
  const at::cuda::CUDAGuard guard(w.device());
  auto out = torch::empty({rows, cols}, w.options().dtype(at::kBFloat16));
  seppia::launch_dequant((int)fmt, w.data_ptr<uint8_t>(), s.data_ptr<uint8_t>(), (int)rows, (int)cols,
                         (float)factor, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                         at::cuda::getCurrentCUDAStream());
  return out;
}

// Attention di decode (1 query). q bf16[nh, hd]; K, V bf16[nkv, S, hd]; kpos i64[S]; qpos i64[1];
// rel f32[nh, R]; sinks f32[nh]. Ritorna bf16[nh, hd].
torch::Tensor decode_attention(torch::Tensor q, torch::Tensor K, torch::Tensor V, torch::Tensor kpos, torch::Tensor qpos,
                               torch::Tensor rel, torch::Tensor sinks, int64_t window, double scale) {
  CHECK_CUDA(q); CHECK_CUDA(kpos); CHECK_CUDA(qpos); CHECK_CUDA(rel); CHECK_CUDA(sinks);
  TORCH_CHECK(K.is_cuda() && V.is_cuda(), "K/V devono essere CUDA");
  TORCH_CHECK(K.stride(2) == 1 && K.stride(1) == K.size(2) && V.strides() == K.strides(),
              "K/V: layout [nkv, S, hd] con righe contigue (anche come vista [:, :S])");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && K.scalar_type() == at::kBFloat16, "q, K, V devono essere bf16");
  TORCH_CHECK(rel.scalar_type() == at::kFloat && sinks.scalar_type() == at::kFloat);
  const at::cuda::CUDAGuard guard(q.device());
  const int nh = q.size(0), hd = q.size(1), nkv = K.size(0), S = K.size(1), R = rel.size(1);
  const int nch = seppia::decode_attn_chunks(S);
  auto f = q.options().dtype(at::kFloat);
  auto pm = torch::empty({nch, nh}, f), pl = torch::empty({nch, nh}, f), pa = torch::empty({nch, nh, hd}, f);
  auto out = torch::empty({nh, hd}, q.options());
  const bool ok = seppia::launch_decode_attention(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()), kpos.data_ptr<int64_t>(), qpos.data_ptr<int64_t>(),
      rel.data_ptr<float>(), sinks.data_ptr<float>(), S, K.stride(0), nh, nkv, hd, R, (int)window, (float)scale,
      pm.data_ptr<float>(), pl.data_ptr<float>(), pa.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(ok, "decode_attention: configurazione non supportata (hd=", hd, ", nh=", nh, ", nkv=", nkv, ")");
  return out;
}

// y bf16 [1, N] = scale * (q int8 [N, K] @ x bf16 [1, K]); pesi int8 per riga (vedi w8.cu)
torch::Tensor w8_gemv(torch::Tensor x, torch::Tensor q, torch::Tensor scale) {
  CHECK_CUDA(x); CHECK_CUDA(q); CHECK_CUDA(scale);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.dim() == 2 && x.size(0) == 1, "x deve essere bf16 [1, K]");
  TORCH_CHECK(q.scalar_type() == at::kChar && q.dim() == 2 && q.size(1) == x.size(1), "q deve essere int8 [N, K]");
  TORCH_CHECK(scale.scalar_type() == at::kFloat && scale.numel() == q.size(0), "scale deve essere fp32 [N]");
  const at::cuda::CUDAGuard guard(x.device());
  auto y = torch::empty({1, q.size(0)}, x.options());
  const bool ok = seppia::launch_w8_gemv(q.data_ptr<int8_t>(), scale.data_ptr<float>(),
                                         reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                                         reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (int)q.size(0),
                                         (int)q.size(1), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(ok, "w8_gemv: K deve essere multiplo di 16 e al massimo 3072 (K=", q.size(1), ")");
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("w8_gemv", &w8_gemv);
  m.def("decode_attention", &decode_attention);
  m.def("moe_gemv", &moe_gemv);
  m.def("moe_reduce", &moe_reduce, py::arg("y"), py::arg("topk"), py::arg("cpu") = py::none());
  m.def("dequant", &dequant);
}
