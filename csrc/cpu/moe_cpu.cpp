// Seppia — kernel CPU per gli esperti MoE di Inkling 2 Mini (NVFP4 / MXFP8).
//
// Decode MoE su CPU = lettura dei pesi dalla RAM: il limite è la banda DDR4 (~40 GB/s in dual channel), quindi i
// pesi restano compressi e vengono decompressi nei registri:
//
// * NVFP4: i nibble E2M1 diventano int8 (valori x2: 0,1,2,3,4,6,8,12) con una LUT in `pshufb`; l'attivazione è
//   quantizzata in int8 per gruppi di 16 (stessa granularità delle scale dei pesi) e il prodotto scalare è intero
//   (maddubs, oppure dpbusd con AVX-VNNI su Alder Lake e successivi). Il layout dell'attivazione è permutato
//   (pari poi dispari in ogni gruppo) per combaciare con lo spacchettamento dei nibble. Veloce ma introduce ~1% di
//   errore relativo per layer: è il percorso opzionale `precise=false`.
// * NVFP4 esatto (default): nibble -> float con permutevar8x32, FMA fp32. Su un i9 desktop con 6+ core è comunque
//   limitato dalla banda della RAM, quindi l'esattezza non costa velocità.
// * MXFP8: E4M3 -> FP16 con soli shift (il bias dell'esponente differisce di 8, compensato nella scala), poi
//   F16C + FMA in fp32.
//
// Parallelismo: OpenMP su (esperto, blocco di righe). Il GIL viene rilasciato: Python può lanciare lavoro sulla
// GPU mentre la CPU calcola i suoi esperti.

#include <torch/extension.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {

// Numero di thread OpenMP richiesto. `omp_set_num_threads` vale solo per il thread che lo chiama: un thread creato
// dopo (come quello del prefill in Python) riparte dal default, cioè tutti i processori logici. Per questo il valore
// si tiene qui e si applica a ogni chiamata, da qualunque thread arrivi.
std::atomic<int> g_threads{0};

void apply_threads() {
#ifdef _OPENMP
  const int n = g_threads.load();
  if (n > 0) omp_set_num_threads(n);
#endif
}

constexpr int ALIGN = 256;
constexpr int FMT_NVFP4 = 0;
constexpr int FMT_MXFP8 = 1;

inline int64_t align_up(int64_t n) { return (n + ALIGN - 1) / ALIGN * ALIGN; }

struct Layout {
  int fmt, H, I;
  int64_t gu_w, gu_s, dn_w, dn_s, record;
  Layout(int fmt_, int H_, int I_) : fmt(fmt_), H(H_), I(I_) {
    const int g = fmt == FMT_NVFP4 ? 16 : 32;
    auto wb = [&](int64_t r, int64_t c) { return fmt == FMT_NVFP4 ? r * c / 2 : r * c; };
    auto sb = [&](int64_t r, int64_t c) { return r * c / g; };
    int64_t off = 0;
    gu_w = off; off = align_up(off + wb(2LL * I, H));
    gu_s = off; off = align_up(off + sb(2LL * I, H));
    dn_w = off; off = align_up(off + wb(H, I));
    dn_s = off; off = align_up(off + sb(H, I));
    record = off;
  }
};

float E4M3[256];
const int8_t E2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

void init_tables() {
  static bool done = false;
  if (done) return;
  for (int b = 0; b < 256; ++b) {
    const int s = b >> 7, e = (b >> 3) & 0xF, m = b & 7;
    float v = e == 0 ? std::ldexp(m / 8.0f, -6) : std::ldexp(1.0f + m / 8.0f, e - 7);
    if (e == 15 && m == 7) v = 0.0f;  // NaN -> 0
    E4M3[b] = s ? -v : v;
  }
  done = true;
}

inline float e8m0(uint8_t s) { return std::ldexp(1.0f, int(s) - 127); }

// ------------------------------------------------------------------------------------------------------------
// Quantizzazione dell'attivazione (NVFP4): int8 per gruppi di 16, layout permutato pari|dispari.
// ------------------------------------------------------------------------------------------------------------
void quantize_act(const float* x, int n, int8_t* q, float* s) {
  for (int g = 0; g < n / 16; ++g) {
    const float* xg = x + g * 16;
    float amax = 0.f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(xg[i]));
    const float d = amax / 127.f;
    const float id = d > 0 ? 1.f / d : 0.f;
    s[g] = d;
    int8_t* qg = q + g * 16;
    for (int i = 0; i < 8; ++i) {
      qg[i] = (int8_t)std::lrintf(xg[2 * i] * id);
      qg[8 + i] = (int8_t)std::lrintf(xg[2 * i + 1] * id);
    }
  }
}

// prodotto scalare riga NVFP4 · attivazione quantizzata. Ritorna la somma senza il fattore per esperto.
inline float dot_nvfp4(const uint8_t* w, const uint8_t* ws, const int8_t* xq, const float* xs, int C) {
  const int G = C / 16;
#if defined(__AVX2__)
  const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12, 0, 1, 2, 3, 4, 6,
                                       8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m128i m4 = _mm_set1_epi8(0x0F);
  __m256 acc = _mm256_setzero_ps();
  int g = 0;
  for (; g + 1 < G; g += 2) {
    const __m128i v = _mm_loadu_si128((const __m128i*)(w + g * 8));
    const __m128i lo = _mm_and_si128(v, m4);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
    __m256i wv = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
    wv = _mm256_shuffle_epi8(lut, wv);
    const __m256i xv = _mm256_loadu_si256((const __m256i*)(xq + g * 16));
    const __m256i ax = _mm256_sign_epi8(wv, wv);
    const __m256i sx = _mm256_sign_epi8(xv, wv);
#if defined(__AVXVNNI__)
    const __m256i sum = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ax, sx);
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
    const __m256i sum = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax, sx);
#else
    const __m256i p16 = _mm256_maddubs_epi16(ax, sx);
    const __m256i sum = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
#endif
    const __m256 sc = _mm256_set_m128(_mm_set1_ps(E4M3[ws[g + 1]] * xs[g + 1]), _mm_set1_ps(E4M3[ws[g]] * xs[g]));
    acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), sc, acc);
  }
  __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  r = _mm_add_ps(r, _mm_movehl_ps(r, r));
  r = _mm_add_ss(r, _mm_movehdup_ps(r));
  float total = _mm_cvtss_f32(r);
#else
  float total = 0.f;
  int g = 0;
#endif
  for (; g < G; ++g) {  // coda scalare (e percorso senza AVX2)
    int isum = 0;
    for (int i = 0; i < 8; ++i) {
      const uint8_t b = w[g * 8 + i];
      isum += E2M1x2[b & 0xF] * xq[g * 16 + i] + E2M1x2[b >> 4] * xq[g * 16 + 8 + i];
    }
    total += isum * E4M3[ws[g]] * xs[g];
  }
  return total * 0.5f;  // la LUT contiene i valori x2
}

// variante esatta: nibble -> float (permutevar8x32 + bit di segno), FMA in fp32 con l'attivazione non quantizzata
inline float dot_nvfp4_f32(const uint8_t* w, const uint8_t* ws, const float* x, int C) {
  const int G = C / 16;
#if defined(__AVX2__)
  const __m256 lut = _mm256_setr_ps(0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f);
  const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
  const __m256i m7 = _mm256_set1_epi32(7), m8 = _mm256_set1_epi32(8);
  __m256 acc = _mm256_setzero_ps();
  for (int g = 0; g < G; ++g) {
    __m256 part = _mm256_setzero_ps();
#pragma GCC unroll 2
    for (int h = 0; h < 2; ++h) {
      uint32_t wd;
      std::memcpy(&wd, w + g * 8 + h * 4, 4);
      const __m256i v = _mm256_srlv_epi32(_mm256_set1_epi32((int)wd), shifts);
      __m256 f = _mm256_permutevar8x32_ps(lut, _mm256_and_si256(v, m7));
      f = _mm256_xor_ps(f, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(v, m8), 28)));
      part = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + g * 16 + h * 8), part);
    }
    acc = _mm256_fmadd_ps(part, _mm256_set1_ps(E4M3[ws[g]]), acc);
  }
  __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
  r = _mm_add_ps(r, _mm_movehl_ps(r, r));
  r = _mm_add_ss(r, _mm_movehdup_ps(r));
  return _mm_cvtss_f32(r);
#else
  static const float V[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
  float total = 0.f;
  for (int g = 0; g < G; ++g) {
    float a = 0.f;
    for (int i = 0; i < 8; ++i) {
      const uint8_t b = w[g * 8 + i];
      a += V[b & 0xF] * x[g * 16 + 2 * i] + V[b >> 4] * x[g * 16 + 2 * i + 1];
    }
    total += a * E4M3[ws[g]];
  }
  return total;
#endif
}

inline float dot_mxfp8(const uint8_t* w, const uint8_t* ws, const float* x, int C) {
  const int G = C / 32;
  float total = 0.f;
#if defined(__AVX2__) && defined(__F16C__)
  const __m128i m80 = _mm_set1_epi16(0x80), m7f = _mm_set1_epi16(0x7F);
  for (int g = 0; g < G; ++g) {
    __m256 acc = _mm256_setzero_ps();
    for (int c = 0; c < 4; ++c) {
      const __m128i b = _mm_cvtepu8_epi16(_mm_loadl_epi64((const __m128i*)(w + g * 32 + c * 8)));
      const __m128i h = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(b, m80), 8), _mm_slli_epi16(_mm_and_si128(b, m7f), 7));
      acc = _mm256_fmadd_ps(_mm256_cvtph_ps(h), _mm256_loadu_ps(x + g * 32 + c * 8), acc);
    }
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    total += _mm_cvtss_f32(r) * e8m0(ws[g]) * 256.0f;  // 2^8: differenza di bias E4M3 -> FP16
  }
#else
  for (int g = 0; g < G; ++g) {
    float a = 0.f;
    for (int i = 0; i < 32; ++i) a += E4M3[w[g * 32 + i]] * x[g * 32 + i];
    total += a * e8m0(ws[g]);
  }
#endif
  return total;
}

inline float softcap(float v, float cap) { return std::tanh(v / cap) * cap; }

struct Group {
  int expert;
  std::vector<int> assign;  // indici nell'elenco delle assegnazioni
};

}  // namespace

// x: f32[T, H]; ids: i32[T, k]; wts: f32[T, k]; on_cpu: bool[T, k]; out: f32[T, H] (sovrascritto)
void moe_forward(torch::Tensor records, int64_t fmt, int64_t H, int64_t I, torch::Tensor factors, torch::Tensor x,
                 torch::Tensor ids, torch::Tensor wts, torch::Tensor on_cpu, double gate_cap, double up_cap,
                 torch::Tensor out, bool precise) {
  TORCH_CHECK(records.dtype() == torch::kUInt8 && records.is_contiguous() && records.dim() == 2);
  TORCH_CHECK(x.dtype() == torch::kFloat32 && x.is_contiguous() && out.is_contiguous());
  TORCH_CHECK(ids.dtype() == torch::kInt32 && wts.dtype() == torch::kFloat32 && on_cpu.dtype() == torch::kBool);
  TORCH_CHECK(factors.dtype() == torch::kFloat32 && factors.is_contiguous());
  init_tables();
  apply_threads();
  const Layout L((int)fmt, (int)H, (int)I);
  TORCH_CHECK(records.size(1) == L.record, "dimensione record inattesa: ", records.size(1), " vs ", L.record);
  TORCH_CHECK(H % 32 == 0 && I % 32 == 0, "H e I devono essere multipli di 32");

  const int T = x.size(0), K = ids.size(1);
  const uint8_t* rec = records.data_ptr<uint8_t>();
  const int64_t stride = records.size(1);
  const float* xp = x.data_ptr<float>();
  const int32_t* idp = ids.contiguous().data_ptr<int32_t>();
  const float* wp = wts.contiguous().data_ptr<float>();
  const bool* cp = on_cpu.contiguous().data_ptr<bool>();
  const float* fp = factors.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const float gc = (float)gate_cap, uc = (float)up_cap;

  pybind11::gil_scoped_release no_gil;

  // assegnazioni (token, esperto, peso) raggruppate per esperto
  std::vector<int> a_tok, a_exp;
  std::vector<float> a_w;
  std::vector<int> first(records.size(0), -1);
  std::vector<Group> groups;
  for (int t = 0; t < T; ++t)
    for (int k = 0; k < K; ++k) {
      if (!cp[t * K + k]) continue;
      const int e = idp[t * K + k];
      a_tok.push_back(t); a_exp.push_back(e); a_w.push_back(wp[t * K + k]);
      if (first[e] < 0) { first[e] = (int)groups.size(); groups.push_back({e, {}}); }
      groups[first[e]].assign.push_back((int)a_tok.size() - 1);
    }
  const int A = (int)a_tok.size();
  std::fill(op, op + (int64_t)T * H, 0.f);
  if (A == 0) return;

  const bool nv = fmt == FMT_NVFP4;
  const bool q8 = nv && !precise;  // attivazioni int8 solo nel percorso veloce NVFP4
  // attivazioni d'ingresso quantizzate (solo NVFP4), una volta per token
  std::vector<int8_t> xq(q8 ? (size_t)T * H : 0);
  std::vector<float> xs(q8 ? (size_t)T * H / 16 : 0);
  std::vector<char> need(T, 0);
  for (int a = 0; a < A; ++a) need[a_tok[a]] = 1;
  if (q8) {
#pragma omp parallel for schedule(static)
    for (int t = 0; t < T; ++t)
      if (need[t]) quantize_act(xp + (size_t)t * H, H, xq.data() + (size_t)t * H, xs.data() + (size_t)t * H / 16);
  }

  // fase 1: gate_up + SwiGLU con softcap -> h[A, I]
  std::vector<float> h((size_t)A * I);
  constexpr int PB = 32;  // coppie di righe per work item
  const int nb1 = (int)(I + PB - 1) / PB;
  const int items1 = (int)groups.size() * nb1;
#pragma omp parallel for schedule(dynamic, 1)
  for (int it = 0; it < items1; ++it) {
    const Group& G = groups[it / nb1];
    const int j0 = (it % nb1) * PB, j1 = std::min<int>((int)I, j0 + PB);
    const uint8_t* r = rec + (int64_t)G.expert * stride;
    const float f0 = fp[G.expert * 2 + 0];
    for (int j = j0; j < j1; ++j) {
      const int64_t rg = 2LL * j, ru = 2LL * j + 1;
      for (int a : G.assign) {
        const int t = a_tok[a];
        float gv, uv;
        if (q8) {
          const int8_t* q = xq.data() + (size_t)t * H;
          const float* s = xs.data() + (size_t)t * H / 16;
          gv = dot_nvfp4(r + L.gu_w + rg * H / 2, r + L.gu_s + rg * H / 16, q, s, (int)H) * f0;
          uv = dot_nvfp4(r + L.gu_w + ru * H / 2, r + L.gu_s + ru * H / 16, q, s, (int)H) * f0;
        } else if (nv) {
          const float* xt = xp + (size_t)t * H;
          gv = dot_nvfp4_f32(r + L.gu_w + rg * H / 2, r + L.gu_s + rg * H / 16, xt, (int)H) * f0;
          uv = dot_nvfp4_f32(r + L.gu_w + ru * H / 2, r + L.gu_s + ru * H / 16, xt, (int)H) * f0;
        } else {
          const float* xt = xp + (size_t)t * H;
          gv = dot_mxfp8(r + L.gu_w + rg * H, r + L.gu_s + rg * H / 32, xt, (int)H);
          uv = dot_mxfp8(r + L.gu_w + ru * H, r + L.gu_s + ru * H / 32, xt, (int)H);
        }
        h[(size_t)a * I + j] = softcap(gv, gc) / (1.f + std::exp(-gv)) * softcap(uv, uc);
      }
    }
  }

  // attivazioni intermedie quantizzate (NVFP4)
  std::vector<int8_t> hq(q8 ? (size_t)A * I : 0);
  std::vector<float> hs(q8 ? (size_t)A * I / 16 : 0);
  if (q8) {
#pragma omp parallel for schedule(static)
    for (int a = 0; a < A; ++a)
      quantize_act(h.data() + (size_t)a * I, (int)I, hq.data() + (size_t)a * I, hs.data() + (size_t)a * I / 16);
  }

  // fase 2: down -> y[A, H] già pesato per il routing
  std::vector<float> y((size_t)A * H);
  constexpr int RB = 64;
  const int nb2 = (int)(H + RB - 1) / RB;
  const int items2 = (int)groups.size() * nb2;
#pragma omp parallel for schedule(dynamic, 1)
  for (int it = 0; it < items2; ++it) {
    const Group& G = groups[it / nb2];
    const int r0 = (it % nb2) * RB, r1 = std::min<int>((int)H, r0 + RB);
    const uint8_t* r = rec + (int64_t)G.expert * stride;
    const float f1 = fp[G.expert * 2 + 1];
    for (int row = r0; row < r1; ++row) {
      for (int a : G.assign) {
        float v;
        if (q8) {
          v = dot_nvfp4(r + L.dn_w + (int64_t)row * I / 2, r + L.dn_s + (int64_t)row * I / 16,
                        hq.data() + (size_t)a * I, hs.data() + (size_t)a * I / 16, (int)I) * f1;
        } else if (nv) {
          v = dot_nvfp4_f32(r + L.dn_w + (int64_t)row * I / 2, r + L.dn_s + (int64_t)row * I / 16,
                            h.data() + (size_t)a * I, (int)I) * f1;
        } else {
          v = dot_mxfp8(r + L.dn_w + (int64_t)row * I, r + L.dn_s + (int64_t)row * I / 32, h.data() + (size_t)a * I,
                        (int)I);
        }
        y[(size_t)a * H + row] = v * a_w[a];
      }
    }
  }

  // riduzione per token (ordine deterministico)
  std::vector<std::vector<int>> by_tok(T);
  for (int a = 0; a < A; ++a) by_tok[a_tok[a]].push_back(a);
#pragma omp parallel for schedule(static)
  for (int t = 0; t < T; ++t) {
    float* o = op + (size_t)t * H;
    for (int a : by_tok[t]) {
      const float* ya = y.data() + (size_t)a * H;
      for (int c = 0; c < H; ++c) o[c] += ya[c];
    }
  }
}

void set_threads(int64_t n) {
  g_threads.store((int)n);
  apply_threads();
}

// Thread che userebbe `moe_forward` se fosse chiamata ora da questo thread (per i test).
int64_t active_threads() {
  apply_threads();
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

std::string isa() {
  std::string s;
#if defined(__AVX512F__)
  s += "avx512 ";
#endif
#if defined(__AVX2__)
  s += "avx2 ";
#endif
#if defined(__AVXVNNI__)
  s += "avx-vnni ";
#elif defined(__AVX512VNNI__)
  s += "avx512-vnni ";
#endif
#if defined(__F16C__)
  s += "f16c ";
#endif
#ifdef _OPENMP
  s += "openmp(" + std::to_string(omp_get_max_threads()) + ")";
#else
  s += "no-openmp";
#endif
  return s;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_forward", &moe_forward, "Esperti MoE NVFP4/MXFP8 su CPU", py::arg("records"), py::arg("fmt"),
        py::arg("H"), py::arg("I"), py::arg("factors"), py::arg("x"), py::arg("ids"), py::arg("wts"), py::arg("on_cpu"),
        py::arg("gate_cap"), py::arg("up_cap"), py::arg("out"), py::arg("precise") = true);
  m.def("set_threads", &set_threads);
  m.def("active_threads", &active_threads);
  m.def("isa", &isa);
}
