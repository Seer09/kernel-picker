// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kp/common.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <vector>

namespace kp {

struct Stats {
  double p10 = 0.0;
  double median = 0.0;
  double p90 = 0.0;
  double mean = 0.0;
};

inline Stats Summarize(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  const auto pick = [&v](double q) {
    if (v.size() == 1) return v[0];
    const double pos = q * static_cast<double>(v.size() - 1);
    const std::size_t i = static_cast<std::size_t>(pos);
    const std::size_t j = (i + 1 < v.size()) ? (i + 1) : i;
    const double f = pos - static_cast<double>(i);
    return v[i] * (1.0 - f) + v[j] * f;
  };
  s.p10 = pick(0.10);
  s.median = pick(0.50);
  s.p90 = pick(0.90);
  double sum = 0.0;
  for (double x : v) sum += x;
  s.mean = sum / static_cast<double>(v.size());
  return s;
}

// Evicts L2 between reps so a small kernel cannot inherit a warm cache.
// The eviction happens OUTSIDE the timed region.
class L2Flusher {
 public:
  explicit L2Flusher(std::size_t bytes);
  ~L2Flusher();
  L2Flusher(const L2Flusher&) = delete;
  L2Flusher& operator=(const L2Flusher&) = delete;

  void Flush(cudaStream_t s = nullptr);

 private:
  float* buf_ = nullptr;
  long long n4_ = 0;
};

// Launches launch(stream) `reps` times; returns per-rep GPU milliseconds.
template <typename Fn>
std::vector<double> TimeRepeated(Fn&& launch, int warmup, int reps,
                                 L2Flusher* flusher, cudaStream_t s = nullptr) {
  for (int i = 0; i < warmup; ++i) launch(s);
  KP_CHECK(cudaStreamSynchronize(s));

  cudaEvent_t e0{};
  cudaEvent_t e1{};
  KP_CHECK(cudaEventCreate(&e0));
  KP_CHECK(cudaEventCreate(&e1));

  std::vector<double> out;
  out.reserve(static_cast<std::size_t>(reps));
  for (int i = 0; i < reps; ++i) {
    if (flusher != nullptr) flusher->Flush(s);
    KP_CHECK(cudaEventRecord(e0, s));
    launch(s);
    KP_CHECK(cudaEventRecord(e1, s));
    KP_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    KP_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    out.push_back(static_cast<double>(ms));
  }
  KP_CHECK(cudaEventDestroy(e0));
  KP_CHECK(cudaEventDestroy(e1));
  KP_CHECK(cudaGetLastError());
  return out;
}

// Flat-JSON number lookup. Returns <0 when the key is absent.
double ReadJsonNumber(const char* path, const char* key);

}  // namespace kp
