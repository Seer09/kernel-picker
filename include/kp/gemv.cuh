// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kp/gguf.cuh"
#include "kp/quant.cuh"

namespace kp {

struct GemvArgs {
  const void* w = nullptr;
  GgmlType type = GgmlType::Unknown;
  int M = 0;  // output rows
  int K = 0;  // reduction length
  // Exactly one of these feeds the dot: quantised formats use xq, float
  // formats use xf. Passing the wrong one for the format is a silent
  // numeric error, so callers must dispatch on type.
  const block_q8_1* xq = nullptr;
  const float* xf = nullptr;
  const float* bias = nullptr;
  float* y = nullptr;
  bool accumulate = false;  // y += result (residual add folded into the GEMV)
};

void LaunchGemv(const GemvArgs& a, cudaStream_t stream);

// Three independent matvecs over the same activation in one launch. Decode groups
// q/k/v (or gate/up) this way: the small members of the group are 16-block grids
// that cannot fill the card on their own, and fusing lets them ride behind the big
// member's rows in the same waves instead of costing a tail wave each.
// All three must share xq/xf and K; each keeps its own weights, type, bias and output.
void LaunchGemv3(const GemvArgs& a, const GemvArgs& b, const GemvArgs& c, cudaStream_t stream);

void LaunchQuantize(const float* x, block_q8_1* out, int k, cudaStream_t stream);
void LaunchDequantRow(const void* row, GgmlType type, int K, float* out, cudaStream_t stream);

// Verifies every quantised GEMV path against an fp64 dequantise-and-dot.
int RunGemvCheck();

}  // namespace kp
