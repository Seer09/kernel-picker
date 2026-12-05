// SPDX-License-Identifier: Apache-2.0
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
// qkv_rope : the three input projections plus rotary embedding on q and k.
//
// Variant 0 is the obvious pipeline: three matvecs, write the results, then
// a separate RoPE pass that reads them back. Variant 1 keeps the pair
// (i, i + head_dim/2) inside one warp and rotates in registers, so q and k
// never round trip through memory.
// =======================================================================

// RoPE over one tensor laid out as [nheads][hd], NeoX half-split convention.
__global__ void RopeKernel(float* __restrict__ y, const float* __restrict__ cosv,
                           const float* __restrict__ sinv, int nheads, int half) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int npairs = nheads * half;
  if (idx >= npairs) return;
  const int head = idx / half;
  const int i = idx - head * half;
  float* b = y + head * (2 * half);
  const float a0 = b[i];
  const float a1 = b[i + half];
  const float c = cosv[i], s = sinv[i];
  b[i] = a0 * c - a1 * s;
  b[i + half] = a1 * c + a0 * s;
}

__global__ void QkvRopeFused(const block_q4_K* __restrict__ wq,
                             const block_q4_K* __restrict__ wk,
                             const block_q4_K* __restrict__ wv,
                             const float* __restrict__ x, const float* __restrict__ cosv,
                             const float* __restrict__ sinv, float* __restrict__ yq,
                             float* __restrict__ yk, float* __restrict__ yv, int nb, int half,
                             int qpairs, int kpairs, int total) {
  const int warps = blockDim.x >> 5;
  const int wid = blockIdx.x * warps + (threadIdx.x >> 5);
  if (wid >= total) return;
  const int lane = threadIdx.x & 31;
  const int hd = 2 * half;
  if (wid < qpairs + kpairs) {
    const bool is_q = (wid < qpairs);
    const int w = is_q ? wid : (wid - qpairs);
    const int head = w / half;
    const int i = w - head * half;
    const int row_a = head * hd + i;
    const int row_b = row_a + half;
    const block_q4_K* wt = is_q ? wq : wk;
    const float a = Q4KRowDot(wt + static_cast<long long>(row_a) * nb, x, nb, lane);
    const float b = Q4KRowDot(wt + static_cast<long long>(row_b) * nb, x, nb, lane);
    if (lane == 0) {
      const float c = cosv[i], s = sinv[i];
      float* dst = is_q ? yq : yk;
      dst[row_a] = a * c - b * s;
      dst[row_b] = b * c + a * s;
    }
  } else {
    const int row = wid - qpairs - kpairs;
    const float a = Q4KRowDot(wv + static_cast<long long>(row) * nb, x, nb, lane);
    if (lane == 0) yv[row] = a;
  }
}

void MakeRopeTables(int pos, int half, float theta, std::vector<float>* cosv,
                    std::vector<float>* sinv) {
  cosv->resize(half);
  sinv->resize(half);
  for (int i = 0; i < half; ++i) {
    const double freq = 1.0 / std::pow(static_cast<double>(theta),
                                       static_cast<double>(2 * i) / (2.0 * half));
    const double ang = static_cast<double>(pos) * freq;
    (*cosv)[i] = static_cast<float>(std::cos(ang));
    (*sinv)[i] = static_cast<float>(std::sin(ang));
  }
}

void QkvRopeReference(const block_q4_K* wq, const block_q4_K* wk, const block_q4_K* wv,
                      const float* x, const std::vector<float>& cosv,
                      const std::vector<float>& sinv, double* yq, double* yk, double* yv,
                      int qrows, int kvrows, int K, int half) {
  MatvecQ4KReference(wq, x, yq, qrows, K);
  MatvecQ4KReference(wk, x, yk, kvrows, K);
  MatvecQ4KReference(wv, x, yv, kvrows, K);
  const auto rope = [&](double* y, int nheads) {
    for (int h = 0; h < nheads; ++h) {
      double* b = y + h * (2 * half);
      for (int i = 0; i < half; ++i) {
        const double a0 = b[i], a1 = b[i + half];
        const double c = cosv[i], s = sinv[i];
        b[i] = a0 * c - a1 * s;
        b[i + half] = a1 * c + a0 * s;
      }
    }
  };
  rope(yq, qrows / (2 * half));
  rope(yk, kvrows / (2 * half));
}

double QkvBytes(int qrows, int kvrows, int K, int half) {
  const int rows = qrows + 2 * kvrows;
  return static_cast<double>(rows) * (K / QK_K) * sizeof(block_q4_K) +
         static_cast<double>(K) * 4.0 + static_cast<double>(rows) * 4.0 +
         2.0 * static_cast<double>(half) * 4.0 * 2.0;
}

}  // namespace

std::vector<TimedOp> BuildQkvOps(const Dims& d) {
  std::vector<TimedOp> ops;
  const int hd = d.head_dim;
  const int half = hd / 2;
  const int K = d.hidden;
  const int nb = K / QK_K;
  const int qrows = d.n_heads * hd;
  const int kvrows = d.n_kv * hd;
  const int qpairs = d.n_heads * half;
  const int kpairs = d.n_kv * half;
  const int total = qpairs + kpairs + kvrows;

  auto* wq = static_cast<block_q4_K*>(TrackMalloc(sizeof(block_q4_K) * qrows * nb));
  auto* wk = static_cast<block_q4_K*>(TrackMalloc(sizeof(block_q4_K) * kvrows * nb));
  auto* wv = static_cast<block_q4_K*>(TrackMalloc(sizeof(block_q4_K) * kvrows * nb));
  auto* x = static_cast<float*>(TrackMalloc(sizeof(float) * K));
  auto* yq = static_cast<float*>(TrackMalloc(sizeof(float) * qrows));
  auto* yk = static_cast<float*>(TrackMalloc(sizeof(float) * kvrows));
  auto* yv = static_cast<float*>(TrackMalloc(sizeof(float) * kvrows));
  auto* dcos = static_cast<float*>(TrackMalloc(sizeof(float) * half));
  auto* dsin = static_cast<float*>(TrackMalloc(sizeof(float) * half));

  std::vector<block_q4_K> hq(qrows * nb), hk(kvrows * nb), hv(kvrows * nb);
  FillRandomQ4K(hq.data(), qrows * nb);
  FillRandomQ4K(hk.data(), kvrows * nb);
  FillRandomQ4K(hv.data(), kvrows * nb);
  KP_CHECK(cudaMemcpy(wq, hq.data(), sizeof(block_q4_K) * qrows * nb, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(wk, hk.data(), sizeof(block_q4_K) * kvrows * nb, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(wv, hv.data(), sizeof(block_q4_K) * kvrows * nb, cudaMemcpyHostToDevice));
  std::vector<float> hx(K);
  for (int i = 0; i < K; ++i) hx[i] = std::sin(0.01f * i);
  KP_CHECK(cudaMemcpy(x, hx.data(), sizeof(float) * K, cudaMemcpyHostToDevice));
  std::vector<float> cosv, sinv;
  MakeRopeTables(d.seq - 1, half, 1e6f, &cosv, &sinv);
  KP_CHECK(cudaMemcpy(dcos, cosv.data(), sizeof(float) * half, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(dsin, sinv.data(), sizeof(float) * half, cudaMemcpyHostToDevice));

  char shape[96];
  std::snprintf(shape, sizeof(shape), "q%d/kv%d/k%d/d%d", qrows, kvrows, K, hd);
  const double bytes = QkvBytes(qrows, kvrows, K, half);

  ops.push_back({"qkv_rope", "split", shape, bytes, [=](cudaStream_t s) {
                   LaunchMatvecQ4K_WarpF32(wq, x, yq, qrows, K, s);
                   LaunchMatvecQ4K_WarpF32(wk, x, yk, kvrows, K, s);
                   LaunchMatvecQ4K_WarpF32(wv, x, yv, kvrows, K, s);
                   const int nq = d.n_heads * half;
                   RopeKernel<<<(nq + 127) / 128, 128, 0, s>>>(yq, dcos, dsin, d.n_heads, half);
                   const int nk = d.n_kv * half;
                   RopeKernel<<<(nk + 127) / 128, 128, 0, s>>>(yk, dcos, dsin, d.n_kv, half);
                 }});
  ops.push_back({"qkv_rope", "fused", shape, bytes, [=](cudaStream_t s) {
                   QkvRopeFused<<<(total + 7) / 8, 256, 0, s>>>(wq, wk, wv, x, dcos, dsin, yq,
                                                                yk, yv, nb, half, qpairs,
                                                                kpairs, total);
                 }});
  return ops;
}

std::vector<CheckRow> CheckQkv() {
  std::vector<CheckRow> rows;
  const int n_heads = 4, n_kv = 2, hd = 64, half = hd / 2, K = 256;
  const int nb = K / QK_K;
  const int qrows = n_heads * hd, kvrows = n_kv * hd;
  const int qpairs = n_heads * half, kpairs = n_kv * half;
  const int total = qpairs + kpairs + kvrows;

  std::vector<block_q4_K> hq(qrows * nb), hk(kvrows * nb), hv(kvrows * nb);
  FillRandomQ4K(hq.data(), qrows * nb);
  FillRandomQ4K(hk.data(), kvrows * nb);
  FillRandomQ4K(hv.data(), kvrows * nb);
  std::vector<float> hx(K);
  for (int i = 0; i < K; ++i) hx[i] = std::sin(0.013f * i) * 1.5f;
  std::vector<float> cosv, sinv;
  MakeRopeTables(37, half, 1e6f, &cosv, &sinv);

  std::vector<double> rq(qrows, 0.0), rk(kvrows, 0.0), rv(kvrows, 0.0);
  QkvRopeReference(hq.data(), hk.data(), hv.data(), hx.data(), cosv, sinv, rq.data(),
                   rk.data(), rv.data(), qrows, kvrows, K, half);

  auto* wq = static_cast<block_q4_K*>(TrackMalloc(sizeof(block_q4_K) * qrows * nb));
  auto* wk = static_cast<block_q4_K*>(TrackMalloc(sizeof(block_q4_K) * kvrows * nb));
  auto* wv = static_cast<block_q4_K*>(TrackMalloc(sizeof(block_q4_K) * kvrows * nb));
  auto* x = static_cast<float*>(TrackMalloc(sizeof(float) * K));
  auto* yq = static_cast<float*>(TrackMalloc(sizeof(float) * qrows));
  auto* yk = static_cast<float*>(TrackMalloc(sizeof(float) * kvrows));
  auto* yv = static_cast<float*>(TrackMalloc(sizeof(float) * kvrows));
  auto* dcos = static_cast<float*>(TrackMalloc(sizeof(float) * half));
  auto* dsin = static_cast<float*>(TrackMalloc(sizeof(float) * half));
  KP_CHECK(cudaMemcpy(wq, hq.data(), sizeof(block_q4_K) * qrows * nb, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(wk, hk.data(), sizeof(block_q4_K) * kvrows * nb, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(wv, hv.data(), sizeof(block_q4_K) * kvrows * nb, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(x, hx.data(), sizeof(float) * K, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(dcos, cosv.data(), sizeof(float) * half, cudaMemcpyHostToDevice));
  KP_CHECK(cudaMemcpy(dsin, sinv.data(), sizeof(float) * half, cudaMemcpyHostToDevice));

  std::vector<float> gq(qrows, 0.0f), gk(kvrows, 0.0f), gv(kvrows, 0.0f);
  const char* names[] = {"split", "fused"};
  for (int v = 0; v < 2; ++v) {
    if (v == 0) {
      LaunchMatvecQ4K_WarpF32(wq, x, yq, qrows, K, nullptr);
      LaunchMatvecQ4K_WarpF32(wk, x, yk, kvrows, K, nullptr);
      LaunchMatvecQ4K_WarpF32(wv, x, yv, kvrows, K, nullptr);
      RopeKernel<<<(qpairs + 127) / 128, 128>>>(yq, dcos, dsin, n_heads, half);
      RopeKernel<<<(kpairs + 127) / 128, 128>>>(yk, dcos, dsin, n_kv, half);
    } else {
      QkvRopeFused<<<(total + 7) / 8, 256>>>(wq, wk, wv, x, dcos, dsin, yq, yk, yv, nb, half,
                                             qpairs, kpairs, total);
    }
    KP_CHECK(cudaDeviceSynchronize());
    KP_CHECK(cudaMemcpy(gq.data(), yq, sizeof(float) * qrows, cudaMemcpyDeviceToHost));
    KP_CHECK(cudaMemcpy(gk.data(), yk, sizeof(float) * kvrows, cudaMemcpyDeviceToHost));
    KP_CHECK(cudaMemcpy(gv.data(), yv, sizeof(float) * kvrows, cudaMemcpyDeviceToHost));
    CheckRow r;
    r.op = "qkv_rope";
    r.variant = names[v];
    double sc = 0.0;
    for (int i = 0; i < qrows; ++i) sc = std::max(sc, std::fabs(rq[i]));
    for (int i = 0; i < kvrows; ++i) sc = std::max(sc, std::fabs(rk[i]));
    const auto cmp = [&](const std::vector<float>& got, const std::vector<double>& ref) {
      for (size_t i = 0; i < got.size(); ++i) {
        const double diff = std::fabs(static_cast<double>(got[i]) - ref[i]);
        r.max_abs = std::max(r.max_abs, diff);
        if (sc > 0.0) r.max_rel = std::max(r.max_rel, diff / sc);
      }
    };
    cmp(gq, rq);
    cmp(gk, rk);
    cmp(gv, rv);
    r.pass = (r.max_rel < 1e-3);
    rows.push_back(r);
  }
  return rows;
}

}  // namespace kp
