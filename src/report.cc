// Console tables and CSV output.

#include <cstdio>
#include <fstream>

#include "tournament.h"

namespace ttt {
namespace {

double Percent(int64_t part, int64_t whole) {
  return whole > 0 ? 100.0 * static_cast<double>(part) /
                         static_cast<double>(whole)
                   : 0.0;
}

double GamesPerSecond(int64_t games, double ms) {
  return ms > 0.0 ? static_cast<double>(games) / (ms / 1000.0) : 0.0;
}

// Speed-up of the GPU over the single-threaded CPU, measured in games/second
// so the two sides may play different numbers of games.
double Speedup(const MatchupResult& r, double gpu_ms) {
  const double cpu_rate = GamesPerSecond(r.cpu_games, r.cpu_ms);
  const double gpu_rate = GamesPerSecond(r.spec.games, gpu_ms);
  return cpu_rate > 0.0 ? gpu_rate / cpu_rate : 0.0;
}

}  // namespace

void PrintSummaryTable(const std::vector<MatchupResult>& results,
                       bool have_gpu) {
  std::printf("\n%-12s %-12s %10s %7s %7s %7s", "X player", "O player",
              "games", "X win%", "O win%", "draw%");
  if (have_gpu) std::printf(" %10s %12s %9s %6s", "GPU ms", "GPU games/s",
                            "speedup", "check");
  std::printf(" %10s\n", "CPU games/s");

  for (const MatchupResult& r : results) {
    std::printf("%-12s %-12s %10lld %7.2f %7.2f %7.2f",
                PlayerName(r.spec.type_x), PlayerName(r.spec.type_o),
                static_cast<long long>(r.spec.games),
                Percent(r.x_wins, r.spec.games),
                Percent(r.o_wins, r.spec.games),
                Percent(r.draws, r.spec.games));
    if (have_gpu) {
      std::printf(" %10.2f %12.0f %8.1fx %6s", r.gpu_kernel_ms,
                  GamesPerSecond(r.spec.games, r.gpu_kernel_ms),
                  Speedup(r, r.gpu_kernel_ms), r.verified ? "OK" : "FAIL");
    }
    std::printf(" %10.0f\n", GamesPerSecond(r.cpu_games, r.cpu_ms));
  }
}

bool WriteSummaryCsv(const std::string& path,
                     const std::vector<MatchupResult>& results,
                     bool have_gpu) {
  std::ofstream out(path.c_str());
  if (!out) return false;
  out << "x_player,o_player,games,x_wins,o_wins,draws,x_win_pct,o_win_pct,"
         "draw_pct,gpu_kernel_ms,gpu_total_ms,gpu_games_per_sec,cpu_games,"
         "cpu_ms,cpu_games_per_sec,speedup_kernel,speedup_total,"
         "gpu_matches_cpu,mismatches\n";
  char line[512];
  for (const MatchupResult& r : results) {
    const double gpu_ms = have_gpu ? r.gpu_kernel_ms : 0.0;
    const double gpu_total = have_gpu ? r.gpu_total_ms : 0.0;
    std::snprintf(
        line, sizeof(line),
        "%s,%s,%lld,%lld,%lld,%lld,%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%lld,%.3f,"
        "%.0f,%.2f,%.2f,%d,%lld\n",
        PlayerName(r.spec.type_x), PlayerName(r.spec.type_o),
        static_cast<long long>(r.spec.games),
        static_cast<long long>(r.x_wins), static_cast<long long>(r.o_wins),
        static_cast<long long>(r.draws), Percent(r.x_wins, r.spec.games),
        Percent(r.o_wins, r.spec.games), Percent(r.draws, r.spec.games),
        gpu_ms, gpu_total, GamesPerSecond(r.spec.games, gpu_ms),
        static_cast<long long>(r.cpu_games), r.cpu_ms,
        GamesPerSecond(r.cpu_games, r.cpu_ms), Speedup(r, gpu_ms),
        Speedup(r, gpu_total), r.verified ? 1 : 0,
        static_cast<long long>(r.mismatches));
    out << line;
  }
  return static_cast<bool>(out);
}

bool WriteSampleGamesCsv(const std::string& path,
                         const std::vector<MatchupResult>& results) {
  std::ofstream out(path.c_str());
  if (!out) return false;
  out << "x_player,o_player,game_id,result,moves\n";
  for (const MatchupResult& r : results) {
    for (size_t g = 0; g < r.sample_results.size(); ++g) {
      const int result = r.sample_results[g];
      out << PlayerName(r.spec.type_x) << ',' << PlayerName(r.spec.type_o)
          << ',' << g << ','
          << (result == kPlayerX ? "X_wins"
                                 : (result == kPlayerO ? "O_wins" : "draw"))
          << ',';
      for (int ply = 0; ply < kNumCells; ++ply) {
        const int move = r.sample_history[g * kNumCells + ply];
        if (move < 0) break;
        if (ply > 0) out << ' ';
        out << move;
      }
      out << '\n';
    }
  }
  return static_cast<bool>(out);
}

void PrintGame(const std::vector<int8_t>& history, int result) {
  int8_t board[kNumCells] = {0};
  std::printf("Empty board:\n");
  for (int ply = 0; ply < kNumCells && history[ply] >= 0; ++ply) {
    const int8_t player = (ply % 2 == 0) ? kPlayerX : kPlayerO;
    board[history[ply]] = player;
    std::printf("\nMove %d: %c plays square %d\n", ply + 1,
                player == kPlayerX ? 'X' : 'O', history[ply]);
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        const int8_t cell = board[3 * row + col];
        std::printf("%c ", cell == kPlayerX ? 'X' : (cell == kPlayerO ? 'O'
                                                                      : '.'));
      }
      std::printf("\n");
    }
  }
  std::printf("\nResult: %s\n", result == kPlayerX
                                    ? "X wins"
                                    : (result == kPlayerO ? "O wins" : "draw"));
}

}  // namespace ttt
