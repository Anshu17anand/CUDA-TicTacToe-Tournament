// CUDA implementation of the tournament: one thread plays one whole game.

#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#include "tournament.h"

#define TTT_CUDA_CHECK(call) ::ttt::CheckCuda((call), #call, __FILE__, __LINE__)

namespace ttt {
namespace {

void CheckCuda(cudaError_t status, const char* call, const char* file,
               int line) {
  if (status == cudaSuccess) return;
  std::fprintf(stderr, "CUDA error %s at %s:%d in %s\n",
               cudaGetErrorString(status), file, line, call);
  std::exit(EXIT_FAILURE);
}

// Thread i plays game i. Threads in a warp may take different paths (random
// moves, pruning cut-offs), so divergence is the main performance limit.
__global__ void PlayGamesKernel(int type_x, int type_o, uint32_t seed,
                                int64_t num_games, int epsilon_permille,
                                int sample_games, int8_t* results,
                                int8_t* history) {
  const int64_t game = static_cast<int64_t>(blockIdx.x) * blockDim.x +
                       threadIdx.x;
  if (game >= num_games) return;

  int8_t* moves = nullptr;
  if (game < sample_games) moves = history + game * kNumCells;
  results[game] = static_cast<int8_t>(
      PlayGame(type_x, type_o, seed, static_cast<uint32_t>(game),
               epsilon_permille, moves));
}

}  // namespace

bool GpuAvailable() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

std::string DescribeGpu() {
  cudaDeviceProp prop;
  TTT_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  char buffer[768];  // prop.name alone can be 256 bytes.
  std::snprintf(buffer, sizeof(buffer),
                "%s (compute capability %d.%d, %d SMs, %.1f GiB)", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) /
                    (1024.0 * 1024.0 * 1024.0));
  return buffer;
}

void RunGpuMatchup(const MatchupSpec& spec, uint32_t seed,
                   int epsilon_permille, int block_size, int sample_games,
                   std::vector<int8_t>* results, std::vector<int8_t>* history,
                   double* kernel_ms, double* total_ms) {
  // Negamax recurses up to nine plies deep on the device, so give each
  // thread a stack comfortably larger than the 1 KiB default.
  TTT_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, 4096));

  const size_t num_games = static_cast<size_t>(spec.games);
  const size_t history_size = static_cast<size_t>(sample_games) * kNumCells;
  results->assign(num_games, 0);
  history->assign(history_size, -1);

  const auto wall_start = std::chrono::steady_clock::now();

  int8_t* d_results = nullptr;
  int8_t* d_history = nullptr;
  // Keep a valid history pointer even when no games are recorded.
  const size_t history_alloc = history_size > 0 ? history_size : 1;
  TTT_CUDA_CHECK(cudaMalloc(&d_results, num_games));
  TTT_CUDA_CHECK(cudaMalloc(&d_history, history_alloc));
  TTT_CUDA_CHECK(cudaMemset(d_history, 0xFF, history_alloc));

  cudaEvent_t start, stop;
  TTT_CUDA_CHECK(cudaEventCreate(&start));
  TTT_CUDA_CHECK(cudaEventCreate(&stop));

  const int64_t blocks64 = (spec.games + block_size - 1) / block_size;
  TTT_CUDA_CHECK(cudaEventRecord(start));
  PlayGamesKernel<<<static_cast<unsigned int>(blocks64), block_size>>>(
      spec.type_x, spec.type_o, seed, spec.games, epsilon_permille,
      sample_games, d_results, d_history);
  TTT_CUDA_CHECK(cudaGetLastError());
  TTT_CUDA_CHECK(cudaEventRecord(stop));
  TTT_CUDA_CHECK(cudaEventSynchronize(stop));

  float elapsed = 0.0f;
  TTT_CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));
  *kernel_ms = elapsed;

  TTT_CUDA_CHECK(cudaMemcpy(results->data(), d_results, num_games,
                            cudaMemcpyDeviceToHost));
  if (history_size > 0) {
    TTT_CUDA_CHECK(cudaMemcpy(history->data(), d_history, history_size,
                              cudaMemcpyDeviceToHost));
  }

  TTT_CUDA_CHECK(cudaEventDestroy(start));
  TTT_CUDA_CHECK(cudaEventDestroy(stop));
  TTT_CUDA_CHECK(cudaFree(d_results));
  TTT_CUDA_CHECK(cudaFree(d_history));

  const auto wall_stop = std::chrono::steady_clock::now();
  *total_ms =
      std::chrono::duration<double, std::milli>(wall_stop - wall_start)
          .count();
}

}  // namespace ttt
