// Types and entry points shared by the CPU runner, GPU runner and main().

#ifndef TTT_SRC_TOURNAMENT_H_
#define TTT_SRC_TOURNAMENT_H_

#include <cstdint>
#include <string>
#include <vector>

#include "game.h"

namespace ttt {

// Command-line options.
struct Options {
  int64_t games = 100000;      // Games per matchup on the GPU.
  int64_t cpu_games = 2000;    // Games per matchup in the CPU baseline.
  uint32_t seed = 12345;       // Base RNG seed.
  double epsilon = 0.05;       // Probability of a random "blunder" move.
  int block_size = 256;        // CUDA threads per block.
  int sample_games = 20;       // Games per matchup whose moves are recorded.
  std::string matchups_file;   // Optional CSV: x_player,o_player,games.
  std::string output_dir = "results";
  bool demo = false;           // Play and print a single game.
  std::string demo_x = "heuristic_a";
  std::string demo_o = "heuristic_b";
  bool help = false;
};

// One X-vs-O pairing and how many games to play.
struct MatchupSpec {
  int type_x = kRandom;
  int type_o = kRandom;
  int64_t games = 0;
};

// Outcome of one matchup.
struct MatchupResult {
  MatchupSpec spec;
  int64_t x_wins = 0;
  int64_t o_wins = 0;
  int64_t draws = 0;
  double gpu_kernel_ms = 0.0;  // Kernel execution only.
  double gpu_total_ms = 0.0;   // Alloc + kernel + copy back.
  int64_t cpu_games = 0;
  double cpu_ms = 0.0;
  bool verified = false;       // GPU matched CPU on the shared games.
  int64_t mismatches = 0;
  std::vector<int8_t> sample_history;  // sample_games * kNumCells moves.
  std::vector<int8_t> sample_results;  // One result per sample game.
};

// ---- options.cc ----
const char* PlayerName(int type);
bool ParsePlayer(const std::string& name, int* type);
bool ParseOptions(int argc, char** argv, Options* options, std::string* error);
void PrintUsage(const char* program);
// Builds the matchup list from --matchups_file, or all 4x4 pairs otherwise.
bool BuildMatchups(const Options& options, std::vector<MatchupSpec>* matchups,
                   std::string* error);

// ---- cpu_tournament.cc ----
// Plays `num_games` games on one CPU thread. `results` receives one outcome
// per game; `history` (if non-null) receives moves for the first
// `sample_games` games.
void RunCpuMatchup(const MatchupSpec& spec, int64_t num_games, uint32_t seed,
                   int epsilon_permille, int sample_games,
                   std::vector<int8_t>* results, std::vector<int8_t>* history,
                   double* elapsed_ms);

// ---- gpu_tournament.cu (or gpu_stub.cc for CPU-only builds) ----
bool GpuAvailable();
// Prints name / compute capability / SM count of the active device.
std::string DescribeGpu();
// Plays spec.games games, one per thread. Exits the process on CUDA errors.
void RunGpuMatchup(const MatchupSpec& spec, uint32_t seed,
                   int epsilon_permille, int block_size, int sample_games,
                   std::vector<int8_t>* results, std::vector<int8_t>* history,
                   double* kernel_ms, double* total_ms);

// ---- report.cc ----
void PrintSummaryTable(const std::vector<MatchupResult>& results,
                       bool have_gpu);
bool WriteSummaryCsv(const std::string& path,
                     const std::vector<MatchupResult>& results, bool have_gpu);
bool WriteSampleGamesCsv(const std::string& path,
                         const std::vector<MatchupResult>& results);
void PrintGame(const std::vector<int8_t>& history, int result);

}  // namespace ttt

#endif  // TTT_SRC_TOURNAMENT_H_
