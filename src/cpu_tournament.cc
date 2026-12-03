// Single-threaded CPU baseline. It calls the very same PlayGame() code that
// the CUDA kernel runs, so results can be compared game by game.

#include <chrono>

#include "tournament.h"

namespace ttt {

void RunCpuMatchup(const MatchupSpec& spec, int64_t num_games, uint32_t seed,
                   int epsilon_permille, int sample_games,
                   std::vector<int8_t>* results, std::vector<int8_t>* history,
                   double* elapsed_ms) {
  results->assign(static_cast<size_t>(num_games), 0);
  if (history != nullptr) {
    history->assign(static_cast<size_t>(sample_games) * kNumCells, -1);
  }

  const auto start = std::chrono::steady_clock::now();
  for (int64_t game = 0; game < num_games; ++game) {
    int8_t* moves = nullptr;
    if (history != nullptr && game < sample_games) {
      moves = &(*history)[static_cast<size_t>(game) * kNumCells];
    }
    (*results)[static_cast<size_t>(game)] = static_cast<int8_t>(
        PlayGame(spec.type_x, spec.type_o, seed,
                 static_cast<uint32_t>(game), epsilon_permille, moves));
  }
  const auto stop = std::chrono::steady_clock::now();
  *elapsed_ms =
      std::chrono::duration<double, std::milli>(stop - start).count();
}

}  // namespace ttt
