// Used by `make cpu_only` on machines without CUDA: the program still runs
// the CPU baseline, which is handy for testing the game logic anywhere.

#include <cstdio>
#include <cstdlib>

#include "tournament.h"

namespace ttt {

bool GpuAvailable() { return false; }

std::string DescribeGpu() { return "none (CPU-only build)"; }

void RunGpuMatchup(const MatchupSpec&, uint32_t, int, int, int,
                   std::vector<int8_t>*, std::vector<int8_t>*, double*,
                   double*) {
  std::fprintf(stderr, "RunGpuMatchup called in a CPU-only build\n");
  std::exit(EXIT_FAILURE);
}

}  // namespace ttt
