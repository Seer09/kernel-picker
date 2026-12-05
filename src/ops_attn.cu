#include "kp/ops.cuh"
#include "kp/bench.cuh"
#include "kp/q4k.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace kp {
namespace {

// =======================================================================
// attention_gqa : one query token attends over the KV cache.
//
// With 12 query heads and 2 KV heads, a single decode step has almost no
// parallelism: 12 heads = 12 warps. Variant 1 splits the KV range (flash-
// decoding) and merges the partial softmaxes, which is the only way to fill
// the SMs for one token.
// =======================================================================

constexpr int kMaxPer = 8;  // head_dim / 32 must stay <= 8

uint16_t QuantHalfBits(float f) {
  const __half h = __float2half(f);
  uint16_t r = 0;
  std::memcpy(&r, &h, 2);
  return r;
}

// PER is the number of head-dim elements per lane and must stay a compile-time
// constant: with a runtime bound the accumulators fall out of registers into
// local memory, which measured ~10x slower for the same math.
template <int PER>
__device__ __forceinline__ void OnlineStep(float s, float* m, float* l, float* acc,
                                           const uint16_t* vt) {
  const float m_new = fmaxf(*m, s);
  const float c = __expf(*m - m_new);
  const float e = __expf(s - m_new);
  *l = (*l) * c + e;
#pragma unroll
  for (int i = 0; i < PER; ++i) acc[i] = acc[i] * c + e * H2F(vt[i]);
  *m = m_new;
}

// Scores one query head against tokens [t0, t1) of its KV head.
template <int PER>
__device__ __forceinline__ void AttnRange(const uint16_t* __restrict__ kc,
                                          const uint16_t* __restrict__ vc, int kv_head,
                                          int seq, int hd, int lane, int t0, int t1,
                                          float scale, float* m, float* l, float* acc,
                                          const float* qv) {
  const uint16_t* kb = kc + static_cast<long long>(kv_head) * seq * hd;
  const uint16_t* vb = vc + static_cast<long long>(kv_head) * seq * hd;
  for (int t = t0; t < t1; ++t) {
    const uint16_t* kt = kb + static_cast<long long>(t) * hd + lane * PER;
    const uint16_t* vt = vb + static_cast<long long>(t) * hd + lane * PER;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < PER; ++i) dot += qv[i] * H2F(kt[i]);
    const float s = WarpSumAll(dot) * scale;
    OnlineStep<PER>(s, m, l, acc, vt);
  }
}

// ---- variant 0: one warp per head, whole KV range --------------------
template <int PER>
__global__ void AttnGqa_Warp(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                             const uint16_t* __restrict__ vc, float* __restrict__ out,
                             int n_heads, int n_kv, int seq, int hd, float scale) {
  const int warps = blockDim.x >> 5;
  const int head = blockIdx.x * warps + (threadIdx.x >> 5);
  if (head >= n_heads) return;
  const int lane = threadIdx.x & 31;
  const int kv_head = head / (n_heads / n_kv);
  const int base = head * hd + lane * PER;
  float qv[PER], acc[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    qv[i] = q[base + i];
    acc[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  AttnRange<PER>(kc, vc, kv_head, seq, hd, lane, 0, seq, scale, &m, &l, acc, qv);
  const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
#pragma unroll
  for (int i = 0; i < PER; ++i) out[base + i] = acc[i] * inv;
}

// ---- variant 1: split the KV range across blocks, then merge ---------
template <int PER>
__global__ void AttnGqa_Split(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                              const uint16_t* __restrict__ vc, float* __restrict__ part,
                              int n_heads, int n_kv, int seq, int hd, float scale,
                              int nsplit) {
  const int head = blockIdx.x / nsplit;
  const int sp = blockIdx.x - head * nsplit;
  const int lane = threadIdx.x & 31;
  const int kv_head = head / (n_heads / n_kv);
  const int t0 = static_cast<int>((static_cast<long long>(seq) * sp) / nsplit);
  const int t1 = static_cast<int>((static_cast<long long>(seq) * (sp + 1)) / nsplit);
  const int base = head * hd + lane * PER;
  float qv[PER], acc[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) {
    qv[i] = q[base + i];
    acc[i] = 0.0f;
  }
  float m = -INFINITY, l = 0.0f;
  AttnRange<PER>(kc, vc, kv_head, seq, hd, lane, t0, t1, scale, &m, &l, acc, qv);
  float* dst = part + (static_cast<long long>(head) * nsplit + sp) * (hd + 2);
  if (lane == 0) {
    dst[0] = m;
    dst[1] = l;
  }
#pragma unroll
  for (int i = 0; i < PER; ++i) dst[2 + lane * PER + i] = acc[i];
}

template <int PER>
__global__ void AttnGqa_Combine(const float* __restrict__ part, float* __restrict__ out,
                                int n_heads, int hd, int nsplit) {
  const int warps = blockDim.x >> 5;
  const int head = blockIdx.x * warps + (threadIdx.x >> 5);
  if (head >= n_heads) return;
  const int lane = threadIdx.x & 31;
  float acc[PER];
#pragma unroll
  for (int i = 0; i < PER; ++i) acc[i] = 0.0f;
  float m = -INFINITY, l = 0.0f;
  for (int sp = 0; sp < nsplit; ++sp) {
    const float* src = part + (static_cast<long long>(head) * nsplit + sp) * (hd + 2);
    const float m_p = src[0];
    const float l_p = src[1];
    const float m_new = fmaxf(m, m_p);
    const float c = __expf(m - m_new);
    const float cp = __expf(m_p - m_new);
    l = l * c + l_p * cp;
#pragma unroll
    for (int i = 0; i < PER; ++i) acc[i] = acc[i] * c + src[2 + lane * PER + i] * cp;
    m = m_new;
  }
  const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
  const int base = head * hd + lane * PER;
#pragma unroll
  for (int i = 0; i < PER; ++i) out[base + i] = acc[i] * inv;
}

void LaunchAttnWarp(const float* q, const uint16_t* kc, const uint16_t* vc, float* out,
                    int n_heads, int n_kv, int seq, int hd, float scale, cudaStream_t s) {
  const int blocks = (n_heads + 7) / 8;
  switch (hd >> 5) {
    case 1: AttnGqa_Warp<1><<<blocks, 256, 0, s>>>(q, kc, vc, out, n_heads, n_kv, seq, hd, scale); break;
    case 2: AttnGqa_Warp<2><<<blocks, 256, 0, s>>>(q, kc, vc, out, n_heads, n_kv, seq, hd, scale); break;
    case 4: AttnGqa_Warp<4><<<blocks, 256, 0, s>>>(q, kc, vc, out, n_heads, n_kv, seq, hd, scale); break;
    case 8: AttnGqa_Warp<8><<<blocks, 256, 0, s>>>(q, kc, vc, out, n_heads, n_kv, seq, hd, scale); break;
    default: break;
  }
}

void LaunchAttnSplit(const float* q, const uint16_t* kc, const uint16_t* vc, float* out,
                     float* part, int n_heads, int n_kv, int seq, int hd, float scale,
                     int nsplit, cudaStream_t s) {
  const int blocks = (n_heads + 7) / 8;
  switch (hd >> 5) {
    case 1: AttnGqa_Split<1><<<n_heads * nsplit, 32, 0, s>>>(q, kc, vc, part, n_heads, n_kv, seq, hd, scale, nsplit);
            AttnGqa_Combine<1><<<blocks, 256, 0, s>>>(part, out, n_heads, hd, nsplit); break;
    case 2: AttnGqa_Split<2><<<n_heads * nsplit, 32, 0, s>>>(q, kc, vc, part, n_heads, n_kv, seq, hd, scale, nsplit);
            AttnGqa_Combine<2><<<blocks, 256, 0, s>>>(part, out, n_heads, hd, nsplit); break;
    case 4: AttnGqa_Split<4><<<n_heads * nsplit, 32, 0, s>>>(q, kc, vc, part, n_heads, n_kv, seq, hd, scale, nsplit);
            AttnGqa_Combine<4><<<blocks, 256, 0, s>>>(part, out, n_heads, hd, nsplit); break;
    case 8: AttnGqa_Split<8><<<n_heads * nsplit, 32, 0, s>>>(q, kc, vc, part, n_heads, n_kv, seq, hd, scale, nsplit);
            AttnGqa_Combine<8><<<blocks, 256, 0, s>>>(part, out, n_heads, hd, nsplit); break;
    default: break;
  }
}

void AttnReference(const float* q, const uint16_t* kc, const uint16_t* vc, double* out,
                   int n_heads, int n_kv, int seq, int hd, float scale) {
  const int group = n_heads / n_kv;
  std::vector<double> s(seq);
  for (int h = 0; h < n_heads; ++h) {
    const int kv = h / group;
    double mx = -1e300;
    for (int t = 0; t < seq; ++t) {
      double dot = 0.0;
      for (int d = 0; d < hd; ++d) {
        dot += static_cast<double>(q[h * hd + d]) *
               static_cast<double>(HalfToFloat(kc[(static_cast<long long>(kv) * seq + t) * hd + d]));
      }
      s[t] = dot * scale;
      mx = std::max(mx, s[t]);
    }
    double sum = 0.0;
    for (int t = 0; t < seq; ++t) {
      s[t] = std::exp(s[t] - mx);
      sum += s[t];
    }
    for (int d = 0; d < hd; ++d) {
      double acc = 0.0;
      for (int t = 0; t < seq; ++t) {
        acc += s[t] * static_cast<double>(
                         HalfToFloat(vc[(static_cast<long long>(kv) * seq + t) * hd + d]));
      }
      out[h * hd + d] = acc / sum;
    }
  }
}

double AttnBytes(int n_kv, int seq, int hd, int n_heads) {
  // Logical minimum: every KV element read once (an ideal kernel shares a KV
  // head across its query heads). Read amplification shows up as >100%.
  return 2.0 * static_cast<double>(seq) * n_kv * hd * 2.0 +
         2.0 * static_cast<double>(n_heads) * hd * 4.0;
}

}  // namespace

std::vector<TimedOp> BuildAttnOps(const Dims& d) {
  std::vector<TimedOp> ops;
  const int hd = d.head_dim;
  const int q_elems = d.n_heads * hd;
  const int kv_elems = d.n_kv * d.seq * hd;
  auto* q = static_cast<float*>(TrackMalloc(sizeof(float) * q_elems));
  auto* kc = static_cast<uint16_t*>(TrackMalloc(sizeof(uint16_t) * kv_elems));
  auto* vc = static_cast<uint16_t*>(TrackMalloc(sizeof(uint16_t) * kv_elems));
  auto* out = static_cast<float*>(TrackMalloc(sizeof(float) * q_elems));
  const int kMaxSplit = 32;
  auto* part = static_cast<float*>(
      TrackMalloc(sizeof(float) * static_cast<size_t>(d.n_heads) * kMaxSplit * (hd + 2)));

  std::vector<float> hq(q_elems);
  for (int i = 0; i < q_elems; ++i) hq[i] = std::sin(0.031f * i);
  std::vector<uint16_t> kb(kv_elems), vb(kv_elems);
  for (int i = 0; i < kv_elems; ++i) {
    kb[i] = QuantHalfBits(std::sin(0.0073f * i));
    vb[i] = QuantHalfBits(std::cos(0.0051f * i));
  }
  KP_CHECK(cudaMemcpy(kc, kb.data(), sizeof(uint16_t) * kv_elems, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(vc, vb.data(), sizeof(uint16_t) * kv_elems, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(q, hq.data(), sizeof(float) * q_elems, cudaMemcpyHostToDevice));

  char shape[96];
  std::snprintf(shape, sizeof(shape), "h%d/kv%d/s%d/d%d", d.n_heads, d.n_kv, d.seq, hd);
  const double bytes = AttnBytes(d.n_kv, d.seq, hd, d.n_heads);
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  ops.push_back({"attention_gqa", "warp", shape, bytes, [=](cudaStream_t s) {
                   LaunchAttnWarp(q, kc, vc, out, d.n_heads, d.n_kv, d.seq, hd, scale, s);
                 }});
  ops.push_back({"attention_gqa", "split8", shape, bytes, [=](cudaStream_t s) {
                   LaunchAttnSplit(q, kc, vc, out, part, d.n_heads, d.n_kv, d.seq, hd, scale,
                                   8, s);
                 }});
  ops.push_back({"attention_gqa", "split32", shape, bytes, [=](cudaStream_t s) {
                   LaunchAttnSplit(q, kc, vc, out, part, d.n_heads, d.n_kv, d.seq, hd, scale,
                                   32, s);
                 }});
  return ops;
}

std::vector<CheckRow> CheckAttn() {
  std::vector<CheckRow> rows;
  const int n_heads = 4, n_kv = 2, seq = 64, hd = 64;
  const int q_elems = n_heads * hd, kv_elems = n_kv * seq * hd;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int nsplit = 8;

  std::vector<float> hq(q_elems);
  std::vector<uint16_t> hk(kv_elems), hv(kv_elems);
  for (int i = 0; i < q_elems; ++i) hq[i] = std::sin(0.031f * i);
  for (int i = 0; i < kv_elems; ++i) {
    hk[i] = QuantHalfBits(std::sin(0.0073f * i));
    hv[i] = QuantHalfBits(std::cos(0.0051f * i));
  }
  std::vector<double> ref(q_elems, 0.0);
  AttnReference(hq.data(), hk.data(), hv.data(), ref.data(), n_heads, n_kv, seq, hd, scale);

  auto* q = static_cast<float*>(TrackMalloc(sizeof(float) * q_elems));
  auto* kc = static_cast<uint16_t*>(TrackMalloc(sizeof(uint16_t) * kv_elems));
  auto* vc = static_cast<uint16_t*>(TrackMalloc(sizeof(uint16_t) * kv_elems));
  auto* out = static_cast<float*>(TrackMalloc(sizeof(float) * q_elems));
  auto* part = static_cast<float*>(
      TrackMalloc(sizeof(float) * static_cast<size_t>(n_heads) * nsplit * (hd + 2)));
  KP_CHECK(cudaMemcpy(q, hq.data(), sizeof(float) * q_elems, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(kc, hk.data(), sizeof(uint16_t) * kv_elems, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(vc, hv.data(), sizeof(uint16_t) * kv_elems, cudaMemcpyHostToDevice));

  std::vector<float> got(q_elems, 0.0f);
  struct V { const char* name; int nsplit; };
  const V variants[] = {{"warp", 0}, {"split8", 8}, {"split32", 32}};
  for (int v = 0; v < 3; ++v) {
    if (variants[v].nsplit == 0) {
      LaunchAttnWarp(q, kc, vc, out, n_heads, n_kv, seq, hd, scale, nullptr);
    } else {
      LaunchAttnSplit(q, kc, vc, out, part, n_heads, n_kv, seq, hd, scale,
                      variants[v].nsplit, nullptr);
    }
    KP_CHECK(cudaDeviceSynchronize());
    KP_CHECK(cudaMemcpy(got.data(), out, sizeof(float) * q_elems, cudaMemcpyDeviceToHost));
    CheckRow r;
    r.op = "attention_gqa";
    r.variant = variants[v].name;
    double sc = 0.0;
    for (int i = 0; i < q_elems; ++i) sc = std::max(sc, std::fabs(ref[i]));
    for (int i = 0; i < q_elems; ++i) {
      const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
      r.max_abs = std::max(r.max_abs, diff);
      if (sc > 0.0) r.max_rel = std::max(r.max_rel, diff / sc);
    }
    r.pass = (r.max_rel < 2e-3);
    rows.push_back(r);
  }
  return rows;
}

}  // namespace kp
