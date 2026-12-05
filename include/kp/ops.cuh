// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kp/quant.cuh"

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace kp {

// Shapes of the Qwen2.5-1.5B attention/FFN block: the primary decode fixture.
struct Dims {
  int hidden = 1536;
  int n_heads = 12;
  int n_kv = 2;
  int head_dim = 128;
  int ffn = 8960;
  int vocab = 151936;
  int seq = 512;  // decode step: attend over this many past tokens
};

struct TimedOp {
  std::string op;
  std::string variant;
  std::string shape;
  double bytes = 0.0;
  std::function<void(cudaStream_t)> launch;
};

struct CheckRow {
  std::string op;
  std::string variant;
  double max_abs = 0.0;
  double max_rel = 0.0;
  bool pass = false;
};

// Device allocations tracked so the CLI can release them deterministically.
void* TrackMalloc(std::size_t bytes);
void FreeAllDeviceBuffers();

void QuantizeQ8_1(const float* x, block_q8_1* out, int k, cudaStream_t s);

// Shared Q4_K fixtures and reference used by several ops.
void FillRandomQ4K(block_q4_K* h, int nblocks);
void MatvecQ4KReference(const block_q4_K* w, const float* x, double* y, int M, int K);
void LaunchMatvecQ4K_WarpF32(const block_q4_K* w, const float* x, float* y, int M, int K,
                             cudaStream_t s);

std::vector<TimedOp> BuildMatvecOps(const Dims& d);
std::vector<CheckRow> CheckMatvec();
std::vector<TimedOp> BuildNormOps(const Dims& d);
std::vector<CheckRow> CheckNorm();
std::vector<TimedOp> BuildAttnOps(const Dims& d);
std::vector<CheckRow> CheckAttn();
std::vector<TimedOp> BuildQkvOps(const Dims& d);
std::vector<CheckRow> CheckQkv();

}  // namespace kp
