// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>

#include "kp/gemv.cuh"

namespace kp {

// ---- P0: introspection -------------------------------------------------
void PrintDeviceProps();

// Analytic ceiling from clocks/bus width. ESTIMATE ONLY; the P2 probe
// replaces it with a measured value.
double EstimatedPeakBwGBs();

// Streaming copy, <bytes> per array. Returns achieved GB/s (read+write).
double SmokeCopyBench(std::size_t bytes, int iters = 20);

// ---- P1: harness -------------------------------------------------------
// Validates the measurement harness against known-good streaming kernels.
// Drags the SM + memory clocks to their boosted state before measuring; see
// bench.cu for why every measuring command calls this first.
void RampClocks(int millis);

int RunHarnessBench(const char* csv_path);

// ---- P2: calibrated roofline ------------------------------------------
// Measures HBM / smem / fp32 / fp16-tensor / dp4a ceilings on this device.
int RunRooflineProbe(const char* json_path);

// ---- P3: decode kernels -----------------------------------------------
// Compares every kernel variant against an fp64 reference implementation.
// Returns the number of failing variants (0 = all agree).
int RunCheck();

// Times every variant at realistic decode shapes and writes a CSV.
int RunSweep(const char* csv_path);

// ---- P4: picker --------------------------------------------------------
// Chooses the fastest measured variant per (op, shape) and writes a profile.
int RunPick(const char* csv_path, const char* out_path);

// ---- P5: end-to-end decode ---------------------------------------------
// Loads a GGUF, runs a batch-1 token loop, and reports tok/s against the
// measured bandwidth ceiling plus where the bytes went.
int RunDecode(const char* model_path, int ctx, int steps, int warmup, int prefill);

}  // namespace kp
