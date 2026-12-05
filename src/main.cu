#include "kp/api.cuh"
#include "kp/common.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

void Usage() {
  std::printf("kp - kernel-picker\n\n");
  std::printf("usage:\n");
  std::printf("  kp props                device props + analytic ceilings   (P0)\n");
  std::printf("  kp smoke [--mib N]      streaming-copy sanity check       (P0)\n");
  std::printf("  kp probe [--json PATH]  measure the real ceilings         (P2)\n");
  std::printf("  kp bench [--csv PATH]   validate the harness              (P1)\n");
}

const char* ArgValue(int argc, char** argv, const char* flag, const char* dflt) {
  for (int i = 2; i + 1 < argc; ++i) {
    if (!std::strcmp(argv[i], flag)) return argv[i + 1];
  }
  return dflt;
}

}  // namespace

int main(int argc, char** argv) {
  const char* cmd = (argc > 1) ? argv[1] : "--help";

  if (!std::strcmp(cmd, "--help") || !std::strcmp(cmd, "-h") ||
      !std::strcmp(cmd, "help")) {
    Usage();
    return 0;
  }

  if (!std::strcmp(cmd, "props")) {
    kp::PrintDeviceProps();
    return 0;
  }

  if (!std::strcmp(cmd, "smoke")) {
    const char* mibArg = ArgValue(argc, argv, "--mib", nullptr);
    const std::size_t mib =
        (mibArg != nullptr) ? static_cast<std::size_t>(std::atoll(mibArg)) : 256;
    kp::SmokeCopyBench(mib << 20);
    return 0;
  }

  if (!std::strcmp(cmd, "probe")) {
    const char* path = ArgValue(argc, argv, "--json", "data/roofline.json");
    return kp::RunRooflineProbe(path);
  }

  if (!std::strcmp(cmd, "bench")) {
    const char* path = ArgValue(argc, argv, "--csv", "data/harness.csv");
    return kp::RunHarnessBench(path);
  }

  std::printf("kp: unknown command '%s'\n\n", cmd);
  Usage();
  return 2;
}
