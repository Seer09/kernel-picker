#pragma once

#include <cstddef>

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
int RunHarnessBench(const char* csv_path);

// ---- P2: calibrated roofline ------------------------------------------
// Measures HBM / smem / fp32 / fp16-tensor / dp4a ceilings on this device.
int RunRooflineProbe(const char* json_path);

}  // namespace kp
