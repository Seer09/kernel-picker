#include "kp/api.cuh"
#include "kp/common.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void Usage() {
  std::printf(
      "kernel-picker: bandwidth-first decode kernels\n\n"
      "usage: kp <command> [options]\n\n"
      "  props                 device attributes and analytic ceilings\n"
      "  smoke [--mib N]       streaming copy sanity check\n"
      "  probe [--json PATH]   measure the real ceilings     (default data/roofline.json)\n"
      "  bench [--csv PATH]    validate the harness         (default data/harness.csv)\n"
      "  check                 every kernel variant vs an fp64 reference\n"
      "  sweep [--csv PATH]    time every variant           (default data/sweep.csv)\n"
      "  pick [--csv PATH] [--json PATH]\n"
      "                        choose a variant per op   (default data/profiles/sm_75.json)\n");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    Usage();
    return 2;
  }
  const char* cmd = argv[1];
  if (std::strcmp(cmd, "--help") == 0 || std::strcmp(cmd, "-h") == 0) {
    Usage();
    return 0;
  }

  const char* csv = nullptr;
  const char* json = nullptr;
  int mib = 256;
  for (int i = 2; i < argc; ++i) {
    if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc) {
      csv = argv[++i];
    } else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) {
      json = argv[++i];
    } else if (std::strcmp(argv[i], "--mib") == 0 && i + 1 < argc) {
      mib = std::atoi(argv[++i]);
    } else {
      std::printf("unexpected argument: %s\n", argv[i]);
      return 2;
    }
  }

  if (std::strcmp(cmd, "props") == 0) {
    kp::PrintDeviceProps();
    return 0;
  }
  if (std::strcmp(cmd, "smoke") == 0) {
    const std::size_t bytes = static_cast<std::size_t>(mib) * 1024u * 1024u;
    const double gbs = kp::SmokeCopyBench(bytes);
    std::printf("copy %d MiB: %.1f GB/s = %.1f%% of analytic %.1f GB/s\n", mib, gbs,
                100.0 * gbs / kp::EstimatedPeakBwGBs(), kp::EstimatedPeakBwGBs());
    return 0;
  }
  if (std::strcmp(cmd, "probe") == 0) {
    return kp::RunRooflineProbe(json != nullptr ? json : "data/roofline.json");
  }
  if (std::strcmp(cmd, "bench") == 0) {
    return kp::RunHarnessBench(csv != nullptr ? csv : "data/harness.csv");
  }
  if (std::strcmp(cmd, "check") == 0) {
    return kp::RunCheck();
  }
  if (std::strcmp(cmd, "sweep") == 0) {
    return kp::RunSweep(csv != nullptr ? csv : "data/sweep.csv");
  }
  if (std::strcmp(cmd, "pick") == 0) {
    return kp::RunPick(csv != nullptr ? csv : "data/sweep.csv",
                       json != nullptr ? json : "data/profiles/sm_75.json");
  }
  std::printf("unknown command: %s\n", cmd);
  Usage();
  return 2;
}
