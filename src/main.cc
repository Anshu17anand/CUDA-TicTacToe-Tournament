// GPU tic-tac-toe tournament: entry point.
//
// For every matchup the GPU plays `--games` games (one per thread). A CPU
// baseline plays the first `--cpu_games` of the same games with identical
// seeds; the program checks that the outcomes agree and reports speed-ups.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "tournament.h"

#ifdef _WIN32
#include <direct.h>
#define TTT_MKDIR(path) _mkdir(path)
#else
#define TTT_MKDIR(path) mkdir(path, 0755)
#endif

namespace {

using ttt::MatchupResult;
using ttt::MatchupSpec;
using ttt::Options;

// Creates `path` and any missing parent directories (like `mkdir -p`).
bool MakeDirectories(const std::string& path) {
  std::string partial;
  for (size_t i = 0; i <= path.size(); ++i) {
    const bool at_separator =
        i == path.size() || path[i] == '/' || path[i] == '\\';
    if (at_separator && !partial.empty()) TTT_MKDIR(partial.c_str());
    if (i < path.size()) partial += path[i];
  }
  struct stat info;
  return stat(path.c_str(), &info) == 0;
}

int RunDemo(const Options& options, bool have_gpu) {
  MatchupSpec spec;
  if (!ttt::ParsePlayer(options.demo_x, &spec.type_x) ||
      !ttt::ParsePlayer(options.demo_o, &spec.type_o)) {
    std::fprintf(stderr, "Unknown player for --x/--o (see --help)\n");
    return EXIT_FAILURE;
  }
  spec.games = 1;
  const int epsilon_permille = static_cast<int>(
      std::lround(options.epsilon * 1000.0));

  std::vector<int8_t> results;
  std::vector<int8_t> history;
  if (have_gpu) {
    double kernel_ms = 0.0, total_ms = 0.0;
    ttt::RunGpuMatchup(spec, options.seed, epsilon_permille,
                       options.block_size, 1, &results, &history, &kernel_ms,
                       &total_ms);
  } else {
    double cpu_ms = 0.0;
    ttt::RunCpuMatchup(spec, 1, options.seed, epsilon_permille, 1, &results,
                       &history, &cpu_ms);
  }
  std::printf("%s (X) vs %s (O), played on the %s\n",
              ttt::PlayerName(spec.type_x), ttt::PlayerName(spec.type_o),
              have_gpu ? "GPU" : "CPU");
  ttt::PrintGame(history, results[0]);
  return EXIT_SUCCESS;
}

// Counts outcomes of a finished run.
void Tally(const std::vector<int8_t>& results, MatchupResult* r) {
  for (size_t i = 0; i < results.size(); ++i) {
    if (results[i] == ttt::kPlayerX) ++r->x_wins;
    else if (results[i] == ttt::kPlayerO) ++r->o_wins;
    else ++r->draws;
  }
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  std::string error;
  if (!ttt::ParseOptions(argc, argv, &options, &error)) {
    std::fprintf(stderr, "Error: %s\n\n", error.c_str());
    ttt::PrintUsage(argv[0]);
    return EXIT_FAILURE;
  }
  if (options.help) {
    ttt::PrintUsage(argv[0]);
    return EXIT_SUCCESS;
  }

  const bool have_gpu = ttt::GpuAvailable();
  std::printf("GPU: %s\n", ttt::DescribeGpu().c_str());
  if (!have_gpu) {
    std::printf("No CUDA device: running the CPU baseline only.\n");
  }
  if (options.demo) return RunDemo(options, have_gpu);

  std::vector<MatchupSpec> matchups;
  if (!ttt::BuildMatchups(options, &matchups, &error)) {
    std::fprintf(stderr, "Error: %s\n", error.c_str());
    return EXIT_FAILURE;
  }

  const int epsilon_permille =
      static_cast<int>(std::lround(options.epsilon * 1000.0));
  std::printf("Matchups: %zu, epsilon: %.3f, seed: %u, block size: %d\n",
              matchups.size(), options.epsilon, options.seed,
              options.block_size);

  std::vector<MatchupResult> results;
  bool all_verified = true;
  for (size_t m = 0; m < matchups.size(); ++m) {
    MatchupResult r;
    r.spec = matchups[m];
    // Each matchup gets its own seed so pairings are statistically independent.
    const uint32_t seed = options.seed + static_cast<uint32_t>(m) * 7919u;
    const int sample_games = static_cast<int>(
        std::min<int64_t>(options.sample_games, r.spec.games));

    std::vector<int8_t> cpu_results, cpu_history;
    const int64_t cpu_games = std::min(options.cpu_games, r.spec.games);
    if (!have_gpu) r.spec.games = cpu_games;  // Nothing else to report on.

    if (have_gpu) {
      std::vector<int8_t> gpu_results, gpu_history;
      ttt::RunGpuMatchup(r.spec, seed, epsilon_permille, options.block_size,
                         sample_games, &gpu_results, &gpu_history,
                         &r.gpu_kernel_ms, &r.gpu_total_ms);
      Tally(gpu_results, &r);
      r.sample_history = gpu_history;
      r.sample_results.assign(gpu_results.begin(),
                              gpu_results.begin() + sample_games);

      ttt::RunCpuMatchup(r.spec, cpu_games, seed, epsilon_permille,
                         sample_games, &cpu_results, &cpu_history, &r.cpu_ms);
      r.cpu_games = cpu_games;
      for (int64_t g = 0; g < cpu_games; ++g) {
        if (cpu_results[g] != gpu_results[g]) ++r.mismatches;
      }
      for (size_t i = 0; i < gpu_history.size() && i < cpu_history.size();
           ++i) {
        if (i / ttt::kNumCells < static_cast<size_t>(cpu_games) &&
            cpu_history[i] != gpu_history[i]) {
          ++r.mismatches;
        }
      }
      r.verified = (r.mismatches == 0);
    } else {
      ttt::RunCpuMatchup(r.spec, cpu_games, seed, epsilon_permille,
                         sample_games, &cpu_results, &cpu_history, &r.cpu_ms);
      r.cpu_games = cpu_games;
      Tally(cpu_results, &r);
      r.sample_history = cpu_history;
      r.sample_results.assign(cpu_results.begin(),
                              cpu_results.begin() + sample_games);
      r.verified = true;
    }
    all_verified = all_verified && r.verified;
    std::printf("[%2zu/%zu] %-12s vs %-12s done\n", m + 1, matchups.size(),
                ttt::PlayerName(r.spec.type_x),
                ttt::PlayerName(r.spec.type_o));
    results.push_back(r);
  }

  ttt::PrintSummaryTable(results, have_gpu);

  if (!MakeDirectories(options.output_dir)) {
    std::fprintf(stderr, "Error: cannot create output directory %s\n",
                 options.output_dir.c_str());
    return EXIT_FAILURE;
  }
  const std::string summary_path = options.output_dir + "/matchup_summary.csv";
  const std::string samples_path = options.output_dir + "/sample_games.csv";
  if (!ttt::WriteSummaryCsv(summary_path, results, have_gpu) ||
      !ttt::WriteSampleGamesCsv(samples_path, results)) {
    std::fprintf(stderr, "Error: could not write CSV files to %s\n",
                 options.output_dir.c_str());
    return EXIT_FAILURE;
  }
  int64_t total_games = 0;
  for (size_t m = 0; m < results.size(); ++m) {
    total_games += results[m].spec.games;
  }
  std::printf("\nTotal games played: %lld\n",
              static_cast<long long>(total_games));
  std::printf("Wrote %s and %s\n", summary_path.c_str(), samples_path.c_str());
  if (have_gpu) {
    std::printf("GPU vs CPU verification: %s\n",
                all_verified ? "ALL MATCHES OK" : "MISMATCH FOUND");
  }
  return all_verified ? EXIT_SUCCESS : EXIT_FAILURE;
}
