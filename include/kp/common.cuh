// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define KP_CHECK(expr)                                                       \
  do {                                                                      \
    cudaError_t kp_err_ = (expr);                                           \
    if (kp_err_ != cudaSuccess) {                                           \
      std::fprintf(stderr, "[kp] CUDA error %s at %s:%d: %s\n",             \
                   cudaGetErrorName(kp_err_), __FILE__, __LINE__,           \
                   cudaGetErrorString(kp_err_));                            \
      std::exit(EXIT_FAILURE);                                              \
    }                                                                       \
  } while (0)

namespace kp {

// The online-softmax accumulators start here rather than at -INFINITY: nvcc expands
// INFINITY into an expression of its own that then trips warning #221, and -FLT_MAX
// behaves identically for a running max, since the first key seen replaces it.
constexpr float kNegMax = -3.402823466e+38f;  // -FLT_MAX

// GPU wall time via CUDA events.
class GpuTimer {
 public:
  GpuTimer() {
    KP_CHECK(cudaEventCreate(&start_));
    KP_CHECK(cudaEventCreate(&end_));
  }
  ~GpuTimer() {
    cudaEventDestroy(start_);
    cudaEventDestroy(end_);
  }
  GpuTimer(const GpuTimer&) = delete;
  GpuTimer& operator=(const GpuTimer&) = delete;

  void Start(cudaStream_t s = nullptr) { KP_CHECK(cudaEventRecord(start_, s)); }

  float StopMs(cudaStream_t s = nullptr) {
    KP_CHECK(cudaEventRecord(end_, s));
    KP_CHECK(cudaEventSynchronize(end_));
    float ms = 0.0f;
    KP_CHECK(cudaEventElapsedTime(&ms, start_, end_));
    return ms;
  }

 private:
  cudaEvent_t start_{};
  cudaEvent_t end_{};
};

}  // namespace kp
