// SPDX-License-Identifier: Apache-2.0
#include "kp/api.cuh"
#include "kp/common.cuh"
#include "kp/gemv.cuh"
#include "kp/gguf.cuh"
#include "kp/kquant.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace kp {
namespace {

constexpr int kSplit = 16;  // KV splits for the decode attention

__global__ void RmsNormQKernel(const float* __restrict__ x, const float* __restrict__ w,
                               float* __restrict__ y, block_q8_1* __restrict__ yq, int n,
                               float eps) {
  __shared__ float red[8];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int nwarp = blockDim.x >> 5;
  float ss = 0.0f;
  for (int i = tid; i < n; i += blockDim.x) ss += x[i] * x[i];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if (lane == 0) red[warp] = ss;
  __syncthreads();
  float total = 0.0f;
  for (int i = 0; i < nwarp; ++i) total += red[i];
  const float rstd = rsqrtf(total / static_cast<float>(n) + eps);
  for (int c = warp; c < n / 32; c += nwarp) {
    const int base = c * 32;
    const float v = x[base + lane] * rstd * w[base + lane];
    y[base + lane] = v;
    float amax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float d = amax / 127.0f;
    const float id = (amax > 0.0f) ? 1.0f / d : 0.0f;
    yq[c].qs[lane] = static_cast<std::int8_t>(
        max(-127, min(127, static_cast<int>(lrintf(v * id)))));
    if (lane == 0) {
      yq[c].d = FloatToHalfBits(d);
      yq[c].s = 0;
    }
  }
}

__global__ void RopeDecodeKernel(float* __restrict__ q, float* __restrict__ k, int pos,
                                 int n_heads, int n_kv, int hd, float theta) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int half = hd >> 1;
  if (i >= half) return;
  const float freq = powf(theta, -2.0f * static_cast<float>(i) / static_cast<float>(hd));
  const float ang = static_cast<float>(pos) * freq;
  const float c = cosf(ang), s = sinf(ang);
  const int which = blockIdx.y;
  float* base = (which == 0) ? q : k;
  const int heads = (which == 0) ? n_heads : n_kv;
  for (int h = 0; h < heads; ++h) {
    float* p = base + h * hd;
    const float a = p[i];
    const float b = p[i + half];
    p[i] = a * c - b * s;
    p[i + half] = a * s + b * c;
  }
}

// stride is the distance between KV heads in halves, i.e. ctx * hd.
__global__ void KvAppendKernel(std::uint16_t* __restrict__ kc, std::uint16_t* __restrict__ vc,
                               int stride, const float* __restrict__ k,
                               const float* __restrict__ v, int pos, int hd) {
  const int h = blockIdx.x;
  std::uint16_t* kbase = kc + static_cast<long long>(h) * stride + static_cast<long long>(pos) * hd;
  std::uint16_t* vbase = vc + static_cast<long long>(h) * stride + static_cast<long long>(pos) * hd;
  for (int i = threadIdx.x; i < hd; i += blockDim.x) {
    kbase[i] = FloatToHalfBits(k[h * hd + i]);
    vbase[i] = FloatToHalfBits(v[h * hd + i]);
  }
}

__global__ void EmbedRowKernel(const std::uint8_t* __restrict__ w, long long row_bytes,
                               GgmlType type, int K, const int* __restrict__ tok,
                               float* __restrict__ out) {
  DequantRow(w + row_bytes * static_cast<long long>(*tok), type, K, out, threadIdx.x, blockDim.x);
}

template <int SLOTS>
__device__ __forceinline__ void OnlineStepDec(const float* __restrict__ q,
                                              const std::uint16_t* __restrict__ kt,
                                              const std::uint16_t* __restrict__ vt, float scale,
                                              float* m, float* l, float* acc, int lane) {
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < SLOTS; ++i) {
    const int idx = lane + 32 * i;
    s += q[idx] * HalfToFloat(kt[idx]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  s *= scale;
  const float m_new = fmaxf(*m, s);
  const float c = __expf((*m) - m_new);
  const float p = __expf(s - m_new);
  *l = (*l) * c + p;
  *m = m_new;
#pragma unroll
  for (int i = 0; i < SLOTS; ++i) {
    const int idx = lane + 32 * i;
    acc[i] = acc[i] * c + p * HalfToFloat(vt[idx]);
  }
}

template <int SLOTS>
__global__ void AttnSplitKernel(const float* __restrict__ q, const std::uint16_t* __restrict__ kc,
                                const std::uint16_t* __restrict__ vc, float* __restrict__ part,
                                int n_heads, int n_kv, int seq, int kvstride, int hd, int nsplit,
                                float scale) {
  const int h = blockIdx.x;
  const int sp = blockIdx.y;
  const int lane = threadIdx.x & 31;
  const int groups = n_heads / n_kv;
  const int kvh = h / groups;
  const std::uint16_t* kb = kc + static_cast<long long>(kvh) * kvstride;
  const std::uint16_t* vb = vc + static_cast<long long>(kvh) * kvstride;
  const float* qh = q + h * hd;
  const int t0 = static_cast<int>(static_cast<long long>(seq) * sp / nsplit);
  const int t1 = static_cast<int>(static_cast<long long>(seq) * (sp + 1) / nsplit);

  float acc[SLOTS];
#pragma unroll
  for (int i = 0; i < SLOTS; ++i) acc[i] = 0.0f;
  float m = kNegMax, l = 0.0f;
  for (int t = t0; t < t1; ++t)
    OnlineStepDec<SLOTS>(qh, kb + static_cast<long long>(t) * hd,
                         vb + static_cast<long long>(t) * hd, scale, &m, &l, acc, lane);

  float* dst = part + static_cast<long long>(h * nsplit + sp) * (hd + 2);
  if (lane == 0) {
    dst[0] = m;
    dst[1] = l;
  }
#pragma unroll
  for (int i = 0; i < SLOTS; ++i) dst[2 + lane + 32 * i] = acc[i];
}

__global__ void AttnCombineKernel(const float* __restrict__ part, float* __restrict__ out,
                                  int hd, int nsplit) {
  const int h = blockIdx.x;
  const int idx = threadIdx.x;
  if (idx >= hd) return;
  const float* base = part + static_cast<long long>(h) * nsplit * (hd + 2);
  float mx = kNegMax;
  for (int sp = 0; sp < nsplit; ++sp) mx = fmaxf(mx, base[sp * (hd + 2)]);
  float sum = 0.0f, a = 0.0f;
  for (int sp = 0; sp < nsplit; ++sp) {
    const float m = base[sp * (hd + 2)];
    const float l = base[sp * (hd + 2) + 1];
    if (!(l > 0.0f)) continue;
    const float c = __expf(m - mx);
    sum += l * c;
    a += base[sp * (hd + 2) + 2 + idx] * c;
  }
  out[h * hd + idx] = (sum > 0.0f) ? (a / sum) : 0.0f;
}

void LaunchAttnDecode(const float* q, const std::uint16_t* kc, const std::uint16_t* vc, float* part,
                      float* out, int n_heads, int n_kv, int seq, int kvstride, int hd, int nsplit,
                      float scale, cudaStream_t s) {
  const dim3 grid(n_heads, nsplit);
  switch (hd / 32) {
    case 1:
      AttnSplitKernel<1><<<grid, 32, 0, s>>>(q, kc, vc, part, n_heads, n_kv, seq, kvstride, hd, nsplit, scale);
      break;
    case 2:
      AttnSplitKernel<2><<<grid, 32, 0, s>>>(q, kc, vc, part, n_heads, n_kv, seq, kvstride, hd, nsplit, scale);
      break;
    case 4:
      AttnSplitKernel<4><<<grid, 32, 0, s>>>(q, kc, vc, part, n_heads, n_kv, seq, kvstride, hd, nsplit, scale);
      break;
    case 8:
      AttnSplitKernel<8><<<grid, 32, 0, s>>>(q, kc, vc, part, n_heads, n_kv, seq, kvstride, hd, nsplit, scale);
      break;
    default:
      break;
  }
  AttnCombineKernel<<<n_heads, hd, 0, s>>>(part, out, hd, nsplit);
}

__global__ void SiluMulKernel(const float* __restrict__ g, const float* __restrict__ u,
                              float* __restrict__ out, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x)
    out[i] = (g[i] / (1.0f + __expf(-g[i]))) * u[i];
}

__global__ void ArgMaxPartKernel(const float* __restrict__ v, int n, float* best, int* bidx) {
  __shared__ float sv[256];
  __shared__ int si[256];
  const int b = blockIdx.x;
  float mv = kNegMax;
  int mi = 0;
  for (int i = b * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
    if (v[i] > mv) {
      mv = v[i];
      mi = i;
    }
  }
  sv[threadIdx.x] = mv;
  si[threadIdx.x] = mi;
  __syncthreads();
  for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s && sv[threadIdx.x + s] > sv[threadIdx.x]) {
      sv[threadIdx.x] = sv[threadIdx.x + s];
      si[threadIdx.x] = si[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    best[b] = sv[0];
    bidx[b] = si[0];
  }
}

__global__ void ArgMaxFinalKernel(const float* __restrict__ best, const int* __restrict__ bidx,
                                  int n, int* tok) {
  float mv = kNegMax;
  int mi = 0;
  for (int i = 0; i < n; ++i) {
    if (best[i] > mv) {
      mv = best[i];
      mi = bidx[i];
    }
  }
  *tok = mi;
}

struct TensorRef {
  const GgmlTensor* t = nullptr;
  GgmlType type = GgmlType::Unknown;
  int K = 0;
  int M = 0;
  const void* d = nullptr;  // device copy
  std::size_t bytes = 0;    // per row times rows
};

struct Runner {
  GgufFile g;
  int n_layers = 0, n_heads = 0, n_kv = 0, hidden = 0, ffn = 0, hd = 0, vocab = 0, groups = 0;
  float eps = 1e-6f, theta = 1e4f;
  TensorRef embed, wout;
  std::vector<TensorRef> wq, wk, wv, wo, wgate, wup, wdown;
  std::vector<const GgmlTensor*> bq_t, bk_t, bv_t, an_t, fn_t;
  const GgmlTensor* nf_t = nullptr;
  std::vector<const float*> bq, bk, bv, attn_norm, ffn_norm;
  const float* norm_final = nullptr;
  std::map<const GgmlTensor*, const void*> dev;
  std::vector<void*> owned;

  bool Load(const char* path);
  bool Upload();
  bool CheckShapes() const;
  int SelfCheck();
};

bool Runner::Load(const char* path) {
  std::string err;
  if (!LoadGguf(path, &g, &err)) {
    std::printf("[decode] %s\n", err.c_str());
    return false;
  }
  n_layers = static_cast<int>(g.Num("block_count"));
  n_heads = static_cast<int>(g.Num("attention.head_count"));
  n_kv = static_cast<int>(g.Num("attention.head_count_kv", n_heads));
  hidden = static_cast<int>(g.Num("embedding_length"));
  ffn = static_cast<int>(g.Num("feed_forward_length"));
  if (n_layers <= 0 || n_heads <= 0 || hidden <= 0 || ffn <= 0 || n_kv <= 0) {
    std::printf("[decode] missing hyperparameters\n");
    return false;
  }
  hd = hidden / n_heads;
  groups = n_heads / n_kv;
  eps = static_cast<float>(g.Num("attention.layer_norm_rms_epsilon"));
  theta = static_cast<float>(g.Num("rope.freq_base", 10000.0));

  bool ok = true;
  auto need = [&](const std::string& name) -> const GgmlTensor* {
    const GgmlTensor* t = g.Find(name);
    if (t == nullptr) {
      std::printf("[decode] missing tensor %s\n", name.c_str());
      ok = false;
    }
    return t;
  };
  auto ref = [&](const GgmlTensor* t) {
    TensorRef r;
    r.t = t;
    r.type = t->type;
    r.K = static_cast<int>(t->ne[0]);
    r.M = static_cast<int>(t->ne[1]);
    r.bytes = RowBytes(t->type, t->ne[0]) * static_cast<std::size_t>(t->ne[1]);
    return r;
  };

  const GgmlTensor* emb = need("token_embd.weight");
  if (!ok) return false;
  embed = ref(emb);
  vocab = static_cast<int>(emb->ne[1]);
  const GgmlTensor* outw = g.Find("output.weight");
  if (outw == nullptr) outw = emb;
  wout = ref(outw);
  nf_t = need("output_norm.weight");
  if (!ok) return false;

  for (int i = 0; i < n_layers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    const GgmlTensor* q = need(p + "attn_q.weight");
    const GgmlTensor* k = need(p + "attn_k.weight");
    const GgmlTensor* v = need(p + "attn_v.weight");
    const GgmlTensor* o = need(p + "attn_output.weight");
    const GgmlTensor* gt = need(p + "ffn_gate.weight");
    const GgmlTensor* up = need(p + "ffn_up.weight");
    const GgmlTensor* dn = need(p + "ffn_down.weight");
    const GgmlTensor* an = need(p + "attn_norm.weight");
    const GgmlTensor* fn = need(p + "ffn_norm.weight");
    if (!ok) return false;
    wq.push_back(ref(q));
    wk.push_back(ref(k));
    wv.push_back(ref(v));
    wo.push_back(ref(o));
    wgate.push_back(ref(gt));
    wup.push_back(ref(up));
    wdown.push_back(ref(dn));
    an_t.push_back(an);
    fn_t.push_back(fn);
    bq_t.push_back(g.Find(p + "attn_q.bias"));
    bk_t.push_back(g.Find(p + "attn_k.bias"));
    bv_t.push_back(g.Find(p + "attn_v.bias"));
  }
  return true;
}

bool Runner::CheckShapes() const {
  auto one = [](const char* nm, const TensorRef& r) {
    if (r.type == GgmlType::Q4_K || r.type == GgmlType::Q6_K) {
      if (r.K % 256 != 0) {
        std::printf("[decode] %s has K=%d, which is not a multiple of 256\n", nm, r.K);
        return false;
      }
    } else if (r.type == GgmlType::Q8_0) {
      if (r.K % 32 != 0) {
        std::printf("[decode] %s has K=%d, which is not a multiple of 32\n", nm, r.K);
        return false;
      }
    }
    return true;
  };
  bool ok = one("token_embd", embed) && one("output", wout);
  for (int i = 0; i < n_layers && ok; ++i) {
    ok = one("attn_q", wq[i]) && one("attn_k", wk[i]) && one("attn_v", wv[i]) &&
         one("attn_output", wo[i]) && one("ffn_gate", wgate[i]) && one("ffn_up", wup[i]) &&
         one("ffn_down", wdown[i]);
  }
  if (hd % 32 != 0 || hd / 32 > 8) {
    std::printf("[decode] head_dim %d is not a supported multiple of 32 (up to 256)\n", hd);
    ok = false;
  }
  if (n_heads % n_kv != 0) {
    std::printf("[decode] head_count %d is not a multiple of kv heads %d\n", n_heads, n_kv);
    ok = false;
  }
  return ok;
}

bool Runner::Upload() {
  for (const GgmlTensor& t : g.tensors) {
    const std::size_t bytes = RowBytes(t.type, t.ne[0]) * static_cast<std::size_t>(t.ne[1]);
    void* d = nullptr;
    if (cudaMalloc(&d, bytes) != cudaSuccess) {
      std::printf("[decode] out of device memory on %s (%.1f MiB)\n", t.name.c_str(),
                  bytes / 1048576.0);
      return false;
    }
    if (cudaMemcpy(d, g.Data(t), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
      std::printf("[decode] upload failed on %s\n", t.name.c_str());
      return false;
    }
    owned.push_back(d);
    dev[&t] = d;
  }
  auto res = [&](TensorRef* r) { r->d = dev[r->t]; };
  res(&embed);
  res(&wout);
  for (auto* vec : {&wq, &wk, &wv, &wo, &wgate, &wup, &wdown}) {
    for (TensorRef& r : *vec) res(&r);
  }
  auto push = [&](const std::vector<const GgmlTensor*>& src, std::vector<const float*>* dst) {
    for (const GgmlTensor* t : src)
      dst->push_back(t == nullptr ? nullptr : reinterpret_cast<const float*>(dev[t]));
  };
  push(bq_t, &bq);
  push(bk_t, &bk);
  push(bv_t, &bv);
  push(an_t, &attn_norm);
  push(fn_t, &ffn_norm);
  norm_final = reinterpret_cast<const float*>(dev[nf_t]);
  return true;
}

// Every quantised matvec is checked per op by `kp qcheck`. Attention is checked
// here against an fp64 softmax, because a broken attention still produces
// plausible logits and would silently invalidate the tok/s number.
int Runner::SelfCheck() {
  const int seq = 37;
  const int nsplit = std::min(kSplit, seq);
  std::mt19937 rng(777u);
  std::normal_distribution<float> nrm(0.0f, 0.5f);

  std::vector<float> hq(static_cast<std::size_t>(n_heads) * hd);
  for (float& v : hq) v = nrm(rng);
  std::vector<std::uint16_t> hk(static_cast<std::size_t>(n_kv) * seq * hd);
  std::vector<std::uint16_t> hv(hk.size());
  std::vector<float> kf(hk.size()), vf(hv.size());
  for (std::size_t i = 0; i < hk.size(); ++i) {
    const std::uint16_t a = FloatToHalfBits(nrm(rng));
    const std::uint16_t b = FloatToHalfBits(nrm(rng));
    hk[i] = a;
    hv[i] = b;
    kf[i] = HalfToFloat(a);
    vf[i] = HalfToFloat(b);
  }

  void *dq = nullptr, *dk = nullptr, *dv = nullptr, *dpart = nullptr, *dout = nullptr;
  cudaMalloc(&dq, sizeof(float) * hq.size());
  cudaMalloc(&dk, 2 * hk.size());
  cudaMalloc(&dv, 2 * hv.size());
  cudaMalloc(&dpart, sizeof(float) * n_heads * nsplit * (hd + 2));
  cudaMalloc(&dout, sizeof(float) * n_heads * hd);
  cudaMemcpy(dq, hq.data(), sizeof(float) * hq.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dk, hk.data(), 2 * hk.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dv, hv.data(), 2 * hv.size(), cudaMemcpyHostToDevice);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  LaunchAttnDecode(static_cast<const float*>(dq), static_cast<const std::uint16_t*>(dk),
                   static_cast<const std::uint16_t*>(dv), static_cast<float*>(dpart),
                   static_cast<float*>(dout), n_heads, n_kv, seq, seq * hd, hd, nsplit, scale,
                   nullptr);
  std::vector<float> got(static_cast<std::size_t>(n_heads) * hd);
  cudaMemcpy(got.data(), dout, sizeof(float) * got.size(), cudaMemcpyDeviceToHost);

  double worst = 0.0;
  std::vector<double> p(static_cast<std::size_t>(seq));
  for (int h = 0; h < n_heads; ++h) {
    const int kvh = h / groups;
    double mx = -1e30;
    for (int t = 0; t < seq; ++t) {
      double s = 0.0;
      for (int i = 0; i < hd; ++i)
        s += static_cast<double>(hq[static_cast<std::size_t>(h) * hd + i]) *
             static_cast<double>(kf[(static_cast<std::size_t>(kvh) * seq + t) * hd + i]);
      p[static_cast<std::size_t>(t)] = s * scale;
      mx = std::max(mx, p[static_cast<std::size_t>(t)]);
    }
    double sum = 0.0;
    for (int t = 0; t < seq; ++t) {
      p[static_cast<std::size_t>(t)] = std::exp(p[static_cast<std::size_t>(t)] - mx);
      sum += p[static_cast<std::size_t>(t)];
    }
    for (int i = 0; i < hd; ++i) {
      double acc = 0.0;
      for (int t = 0; t < seq; ++t)
        acc += p[static_cast<std::size_t>(t)] / sum *
               static_cast<double>(vf[(static_cast<std::size_t>(kvh) * seq + t) * hd + i]);
      const double d = std::fabs(got[static_cast<std::size_t>(h) * hd + i] - acc);
      worst = std::max(worst, d / std::max(1e-3, std::fabs(acc)));
    }
  }
  cudaFree(dq);
  cudaFree(dk);
  cudaFree(dv);
  cudaFree(dpart);
  cudaFree(dout);
  const bool ok = worst < 1e-3;
  std::printf("[decode] attention self-check   heads %d  kv %d  hd %d  seq %d  splits %d  "
              "worst rel err %.2e  %s\n",
              n_heads, n_kv, hd, seq, nsplit, worst, ok ? "ok" : "FAIL");
  return ok ? 0 : 1;
}

double ReadCeiling() {
  FILE* f = std::fopen("data/roofline.json", "rb");
  if (f == nullptr) return 0.0;
  std::string txt;
  char buf[4096];
  std::size_t n = 0;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) txt.append(buf, n);
  std::fclose(f);
  for (const char* key : {"\"hbm_read_gbs\"", "\"hbm_bw_gbs\""}) {
    const std::size_t at = txt.find(key);
    if (at == std::string::npos) continue;
    const std::size_t colon = txt.find(':', at);
    if (colon == std::string::npos) continue;
    return std::atof(txt.c_str() + colon + 1);
  }
  return 0.0;
}

float Median(std::vector<float> v) {
  if (v.empty()) return 0.0f;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

float Percentile(std::vector<float> v, double p) {
  if (v.empty()) return 0.0f;
  std::sort(v.begin(), v.end());
  const std::size_t i = static_cast<std::size_t>(p * static_cast<double>(v.size() - 1));
  return v[i];
}

}  // namespace

int RunDecode(const char* model_path, int ctx, int steps, int warmup, int prefill) {
  Runner r;
  if (!r.Load(model_path)) return 1;
  if (!r.CheckShapes()) return 1;

  const double ceiling = ReadCeiling();
  const int qdim = r.n_heads * r.hd;
  const int kdim = r.n_kv * r.hd;
  const int nlay = r.n_layers;
  const int hid = r.hidden;
  const int ff = r.ffn;
  const int voc = r.vocab;
  const int hd = r.hd;

  std::printf("[decode] %s\n", model_path);
  std::printf("[decode] arch %s  layers %d  hidden %d  heads %d  kv %d  hd %d  ffn %d  vocab %d\n",
              r.g.Str("general.architecture").c_str(), nlay, hid, r.n_heads, r.n_kv, hd, ff, voc);
  if (r.SelfCheck() != 0) return 1;
  if (!r.Upload()) return 1;
  std::size_t resident = 0;
  for (void* p : r.owned) (void)p;
  for (const GgmlTensor& t : r.g.tensors)
    resident += RowBytes(t.type, t.ne[0]) * static_cast<std::size_t>(t.ne[1]);

  auto alloc = [&](std::size_t bytes) -> void* {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
      std::printf("[decode] out of device memory allocating %zu bytes\n", bytes);
      return nullptr;
    }
    r.owned.push_back(p);
    return p;
  };
  const std::size_t kv_layer = static_cast<std::size_t>(r.n_kv) * ctx * hd;
  std::uint16_t* kvk =
      static_cast<std::uint16_t*>(alloc(sizeof(std::uint16_t) * 2 * kv_layer * nlay));
  std::uint16_t* kvv = (kvk == nullptr) ? nullptr : kvk + kv_layer * nlay;
  float* x = static_cast<float*>(alloc(sizeof(float) * hid));
  float* hf = static_cast<float*>(alloc(sizeof(float) * hid));
  block_q8_1* hq = static_cast<block_q8_1*>(alloc(sizeof(block_q8_1) * (hid / 32)));
  float* qv = static_cast<float*>(alloc(sizeof(float) * qdim));
  float* kv = static_cast<float*>(alloc(sizeof(float) * kdim));
  float* vv = static_cast<float*>(alloc(sizeof(float) * kdim));
  float* att = static_cast<float*>(alloc(sizeof(float) * qdim));
  float* gv = static_cast<float*>(alloc(sizeof(float) * ff));
  float* uv = static_cast<float*>(alloc(sizeof(float) * ff));
  float* act = static_cast<float*>(alloc(sizeof(float) * ff));
  block_q8_1* actq = static_cast<block_q8_1*>(alloc(sizeof(block_q8_1) * (ff / 32)));
  block_q8_1* attq = static_cast<block_q8_1*>(alloc(sizeof(block_q8_1) * (qdim / 32)));
  float* logits = static_cast<float*>(alloc(sizeof(float) * voc));
  float* part = static_cast<float*>(alloc(sizeof(float) * r.n_heads * kSplit * (hd + 2)));
  float* best = static_cast<float*>(alloc(sizeof(float) * 128));
  int* bidx = static_cast<int*>(alloc(sizeof(int) * 128));
  int* tokd = static_cast<int*>(alloc(sizeof(int)));
  if (kvv == nullptr || x == nullptr || hf == nullptr || hq == nullptr || qv == nullptr ||
      kv == nullptr || vv == nullptr || att == nullptr || gv == nullptr || uv == nullptr ||
      act == nullptr || actq == nullptr || attq == nullptr || logits == nullptr ||
      part == nullptr ||
      best == nullptr || bidx == nullptr || tokd == nullptr)
    return 1;

  // Bytes each token has to move: every weight matrix exactly once, plus the KV
  // cache entry read and written, plus the small stuff (norms, activations).
  std::size_t w_bytes = 0;
  for (int L = 0; L < nlay; ++L)
    w_bytes += r.wq[L].bytes + r.wk[L].bytes + r.wv[L].bytes + r.wo[L].bytes +
               r.wgate[L].bytes + r.wup[L].bytes + r.wdown[L].bytes;
  w_bytes += r.wout.bytes;
  const long long depth_mean = prefill + std::max(1, warmup) + steps / 2;
  const std::size_t kv_read =
      static_cast<std::size_t>(nlay) * 2 * static_cast<std::size_t>(depth_mean) * kdim * 2;
  const double act_bytes = 4.0 * static_cast<double>(nlay) * (4.0 * hid + 4.0 * qdim +
                                                              3.0 * ff + 2.0 * kdim);
  const double tokens_bytes = static_cast<double>(w_bytes + kv_read) + act_bytes;

  std::printf("[decode] weights %.1f MiB resident, %.1f MiB per token at depth %d\n",
              static_cast<double>(resident) / 1048576.0,
              static_cast<double>(w_bytes + kv_read) / 1048576.0, static_cast<int>(depth_mean));

  const int start_token = 1;  // <|im_end|>-adjacent filler; identity does not matter for timing
  cudaMemcpy(tokd, &start_token, sizeof(int), cudaMemcpyHostToDevice);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const long long embed_rb = static_cast<long long>(RowBytes(r.embed.type, r.embed.K));
  const int silu_blocks = std::min(64, (ff + 255) / 256);
  const dim3 rope_grid((hd / 2 + 127) / 128, 2);

  // Optional per-group breakdown (KP_BREAKDOWN=1): 8 CUDA events per layer,
  // recorded on the last timed step only, so the medians stay clean.
  const bool brk = std::getenv("KP_BREAKDOWN") != nullptr;
  const int kPer = 8;
  std::vector<cudaEvent_t> bev;
  bool brk_now = false;
  if (brk) {
    bev.resize(static_cast<std::size_t>(kPer) * nlay + 2);
    for (auto& e : bev) cudaEventCreate(&e);
  }
  auto mark = [&](std::size_t k) {
    if (brk_now) cudaEventRecord(bev[k], nullptr);
  };

  // Paired A/B: alternate the fused and split launches from one token to the next inside a
  // single process. A cross-process comparison cannot resolve a 1-2% effect here -- the SM
  // clock wanders between roughly 1.4 and 1.9 GHz with chassis temperature, which moves a
  // whole-model time by up to 9% -- so the only comparable pair is one that runs in the
  // same state. The A side is always the shipped fused path; KP_AB picks which groups the
  // B side splits: 1 = all, 2 = only gate/up, 3 = only q/k/v.
  const char* ab_env = std::getenv("KP_AB");
  const int ab = ab_env != nullptr ? std::atoi(ab_env) : 0;
  int nofuse = 0;  // B side of the A/B: 1 = split q/k/v, 2 = split gate/up, 3 = both
  auto step = [&](int pos) {
    EmbedRowKernel<<<1, 256>>>(static_cast<const std::uint8_t*>(r.embed.d), embed_rb,
                               r.embed.type, hid, tokd, x);
    // Splitting the KV range pays for itself only once there are enough positions to
    // fill the card; below that the split partials cost more than the parallelism buys.
    const int nsplit = std::min<int>(kSplit, std::max(1, (pos + 1) / 8));
    for (int L = 0; L < nlay; ++L) {
      const std::size_t b = static_cast<std::size_t>(kPer) * L;
      mark(b);
      RmsNormQKernel<<<1, 256>>>(x, r.attn_norm[L], hf, hq, hid, r.eps);
      mark(b + 1);
      GemvArgs a{};
      a.xq = hq;
      a.xf = hf;
      a.K = hid;
      a.w = r.wq[L].d;
      a.type = r.wq[L].type;
      a.M = r.wq[L].M;
      a.bias = r.bq[L];
      a.y = qv;
      GemvArgs ak = a;
      ak.w = r.wk[L].d;
      ak.type = r.wk[L].type;
      ak.M = r.wk[L].M;
      ak.bias = r.bk[L];
      ak.y = kv;
      GemvArgs av = a;
      av.w = r.wv[L].d;
      av.type = r.wv[L].type;
      av.M = r.wv[L].M;
      av.bias = r.bv[L];
      av.y = vv;
      if (nofuse & 1) {
        LaunchGemv(a, nullptr);
        LaunchGemv(ak, nullptr);
        LaunchGemv(av, nullptr);
      } else {
        LaunchGemv3(a, ak, av, nullptr);
      }
      mark(b + 2);
      RopeDecodeKernel<<<rope_grid, 128>>>(qv, kv, pos, r.n_heads, r.n_kv, hd, r.theta);
      std::uint16_t* kc = kvk + kv_layer * L;
      std::uint16_t* vc = kvv + kv_layer * L;
      KvAppendKernel<<<r.n_kv, std::min(hd, 128)>>>(kc, vc, ctx * hd, kv, vv, pos, hd);
      mark(b + 3);
      LaunchAttnDecode(qv, kc, vc, part, att, r.n_heads, r.n_kv, pos + 1, ctx * hd, hd, nsplit,
                       scale, nullptr);
      mark(b + 4);
      LaunchQuantize(att, attq, qdim, nullptr);
      a.w = r.wo[L].d;
      a.type = r.wo[L].type;
      a.M = r.wo[L].M;
      a.bias = nullptr;
      a.xq = attq;
      a.xf = att;
      a.y = x;
      a.accumulate = true;
      LaunchGemv(a, nullptr);
      mark(b + 5);
      a.accumulate = false;
      a.xq = hq;
      a.xf = hf;

      RmsNormQKernel<<<1, 256>>>(x, r.ffn_norm[L], hf, hq, hid, r.eps);
      mark(b + 6);
      a.w = r.wgate[L].d;
      a.type = r.wgate[L].type;
      a.M = r.wgate[L].M;
      a.y = gv;
      {
        GemvArgs gu = a;
        gu.w = r.wup[L].d;
        gu.type = r.wup[L].type;
        gu.M = r.wup[L].M;
        gu.y = uv;
        GemvArgs pad = a;  // third slot unused: M = 0 keeps its rows out of the grid
        pad.M = 0;
        if (nofuse & 2) {
          LaunchGemv(a, nullptr);
          LaunchGemv(gu, nullptr);
        } else {
          LaunchGemv3(a, gu, pad, nullptr);
        }
      }
      SiluMulKernel<<<silu_blocks, 256>>>(gv, uv, act, ff);
      LaunchQuantize(act, actq, ff, nullptr);
      a.w = r.wdown[L].d;
      a.type = r.wdown[L].type;
      a.M = r.wdown[L].M;
      a.K = ff;
      a.xq = actq;
      a.xf = act;
      a.y = x;
      a.accumulate = true;
      LaunchGemv(a, nullptr);
      mark(b + 7);
      a.accumulate = false;
      a.K = hid;
      a.xq = hq;
      a.xf = hf;
    }
    mark(static_cast<std::size_t>(kPer) * nlay);
    RmsNormQKernel<<<1, 256>>>(x, r.norm_final, hf, hq, hid, r.eps);
    GemvArgs a{};
    a.w = r.wout.d;
    a.type = r.wout.type;
    a.M = r.wout.M;
    a.K = hid;
    a.xq = hq;
    a.xf = hf;
    a.y = logits;
    LaunchGemv(a, nullptr);
    ArgMaxPartKernel<<<128, 256>>>(logits, voc, best, bidx);
    ArgMaxFinalKernel<<<1, 1>>>(best, bidx, 128, tokd);
    mark(static_cast<std::size_t>(kPer) * nlay + 1);
  };

  RampClocks(600);
  std::vector<float> hl(voc);
  for (int i = 0; i < std::max(1, warmup); ++i) {
    step(prefill + i);
    cudaDeviceSynchronize();
    int t = -1;
    cudaMemcpy(&t, tokd, sizeof(int), cudaMemcpyDeviceToHost);
    std::printf("[decode] warmup pos %d -> token %d\n", prefill + i, t);
    if (i + 1 == std::max(1, warmup)) {
      cudaMemcpy(hl.data(), logits, sizeof(float) * voc, cudaMemcpyDeviceToHost);
      std::printf("[decode] top-5 logits at pos %d:", prefill + i);
      for (int k = 0; k < 5; ++k) {
        int bi = 0;
        for (int j = 1; j < voc; ++j)
          if (hl[j] > hl[bi]) bi = j;
        std::printf(" %d:%.4f", bi, hl[bi]);
        hl[bi] = -1e30f;
      }
      std::printf("\n");
    }
  }
  const int prof = prefill + std::max(1, warmup);
  std::vector<cudaEvent_t> e0(steps), e1(steps);
  for (int i = 0; i < steps; ++i) {
    cudaEventCreate(&e0[i]);
    cudaEventCreate(&e1[i]);
    brk_now = brk && (i == steps - 1);
    // The two halves of the comparison alternate token by token, so they share one thermal
    // state. This is the only way to compare variants on this card.
    nofuse = (ab != 0 && ((i & 1) != 0)) ? ab : 0;
    cudaEventRecord(e0[i]);
    step(prof + i);
    brk_now = false;
    cudaEventRecord(e1[i]);
  }
  if (cudaDeviceSynchronize() != cudaSuccess) {
    std::printf("[decode] token loop failed: %s\n", cudaGetErrorString(cudaGetLastError()));
    return 1;
  }
  std::vector<float> ms(steps);
  for (int i = 0; i < steps; ++i) {
    cudaEventElapsedTime(&ms[i], e0[i], e1[i]);
    cudaEventDestroy(e0[i]);
    cudaEventDestroy(e1[i]);
  }

  const float med = Median(ms);
  const float p10 = Percentile(ms, 0.10);
  const float p90 = Percentile(ms, 0.90);
  const double tps = (med > 0.0f) ? 1000.0 / med : 0.0;
  const double gbs = (med > 0.0f) ? tokens_bytes / (static_cast<double>(med) * 1e-3) / 1e9 : 0.0;
  std::printf("[decode] depth %d..%d  splits up to %d  warmup %d  steps %d\n", prefill,
              prof + steps - 1, kSplit, std::max(1, warmup), steps);
  std::printf("[decode] %.2f ms/token  (p10 %.2f  p90 %.2f)  =  %.1f tok/s\n", med, p10, p90, tps);
  if (ab) {
    std::vector<float> va, vb;
    for (int i = 0; i < steps; ++i) ((i & 1) != 0 ? vb : va).push_back(ms[i]);
    int wins = 0;
    int pairs = 0;
    for (int i = 0; i + 1 < steps; i += 2) {
      ++pairs;
      if (ms[i] < ms[i + 1]) ++wins;
    }
    if (va.empty() || vb.empty()) return 1;
    const double ma = Median(va);
    const double mb = Median(vb);
    std::printf("[decode] paired A/B (%s)  %d steps each: A %.3f ms  B %.3f ms  =  A is %+.2f%%  (A faster in %d/%d pairs)\n",
                ab == 2 ? "gate/up fused vs split" : (ab == 3 ? "q/k/v fused vs split" : "all fused vs all split"),
                static_cast<int>(va.size()), ma, mb, 100.0 * (ma / mb - 1.0), wins, pairs);
  }
  if (steps >= 64) {
    const int w = 16;
    std::vector<float> f0(ms.begin(), ms.begin() + w), f1(ms.end() - w, ms.end());
    const double a0 = Median(f0), a1 = Median(f1);
    std::printf("[decode] drift: first %d steps %.2f ms  last %d steps %.2f ms  (%+.1f%%)\n", w,
                a0, w, a1, 100.0 * (a1 / a0 - 1.0));
  }
  if (ceiling > 0.0)
    std::printf("[decode] %.1f GB/s moved  =  %.1f%% of the %.1f GB/s measured ceiling\n", gbs,
                100.0 * gbs / ceiling, ceiling);
  else
    std::printf("[decode] %.1f GB/s moved  (no data/roofline.json, so no %% of ceiling)\n", gbs);

  if (brk) {
    const char* nm[7] = {"norm", "qkv", "rope+kv", "attn", "wo", "ffn_norm", "ffn"};
    double tot[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int L = 0; L < nlay; ++L) {
      const std::size_t b = static_cast<std::size_t>(kPer) * L;
      for (int k = 0; k < 7; ++k) {
        float t = 0.0f;
        cudaEventElapsedTime(&t, bev[b + k], bev[b + k + 1]);
        tot[k] += static_cast<double>(t);
      }
    }
    const std::size_t mid = static_cast<std::size_t>(kPer) * nlay;
    float tlayers = 0.0f, thead = 0.0f;
    cudaEventElapsedTime(&tlayers, bev[0], bev[mid]);
    cudaEventElapsedTime(&thead, bev[mid], bev[mid + 1]);
    const double stp = static_cast<double>(ms[steps - 1]);
    const double rest = stp - static_cast<double>(tlayers) - static_cast<double>(thead);
    std::printf("[decode] breakdown of the last step (%.2f ms):\n", stp);
    for (int k = 0; k < 7; ++k)
      std::printf("[decode]   %-9s %6.3f ms  %5.1f%%\n", nm[k], tot[k], 100.0 * tot[k] / stp);
    std::printf("[decode]   %-9s %6.3f ms  %5.1f%%\n", "layers", static_cast<double>(tlayers),
                100.0 * tlayers / stp);
    std::printf("[decode]   %-9s %6.3f ms  %5.1f%%   (final norm + lm_head + argmax)\n", "head",
                static_cast<double>(thead), 100.0 * thead / stp);
    std::printf("[decode]   %-9s %6.3f ms  %5.1f%%   (embed + launch gaps)\n", "rest", rest,
                100.0 * rest / stp);
  }

  int last = 0;
  cudaMemcpy(&last, tokd, sizeof(int), cudaMemcpyDeviceToHost);
  std::printf("[decode] greedy argmax is alive: next token id %d (logits at depth %d)\n", last,
              prof + steps);

  for (void* p : r.owned) cudaFree(p);
  return 0;
}

}  // namespace kp
