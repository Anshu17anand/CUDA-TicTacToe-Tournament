// Shared host/device game logic for the GPU tic-tac-toe tournament.
//
// Everything in this header is compiled for both the CPU and the GPU
// (TTT_HD expands to __host__ __device__ under nvcc), so the CPU baseline and
// the CUDA kernels execute exactly the same code. That is what lets the
// program verify GPU results against the CPU bit-for-bit.

#ifndef TTT_SRC_GAME_H_
#define TTT_SRC_GAME_H_

#include <cstdint>

#ifdef __CUDACC__
#define TTT_HD __host__ __device__
#else
#define TTT_HD
#endif

namespace ttt {

constexpr int kNumCells = 9;
constexpr int8_t kPlayerX = 1;
constexpr int8_t kPlayerO = -1;
constexpr int8_t kEmpty = 0;

// Kinds of players that can be matched against each other.
enum PlayerType : int {
  kRandom = 0,      // Uniformly random legal move.
  kHeuristicA = 1,  // Win > block > center > corners > edges.
  kHeuristicB = 2,  // Like A, but prefers edges and dislikes corners.
  kMinimax = 3,     // Perfect play (negamax with alpha-beta pruning).
  kNumPlayerTypes = 4
};

// Small deterministic PCG-style generator. Integer-only, so the CPU and the
// GPU produce identical streams for the same (seed, game_id).
class Rng {
 public:
  TTT_HD Rng(uint32_t seed, uint32_t stream) : state_(0) {
    state_ = Mix(seed) ^ Mix(stream + 0x9e3779b9u);
    Next();
  }

  TTT_HD uint32_t Next() {
    state_ = state_ * 747796405u + 2891336453u;
    uint32_t word = ((state_ >> ((state_ >> 28) + 4)) ^ state_) * 277803737u;
    return (word >> 22) ^ word;
  }

  // Returns a value in [0, bound). The tiny modulo bias is irrelevant here.
  TTT_HD uint32_t Below(uint32_t bound) { return Next() % bound; }

 private:
  TTT_HD static uint32_t Mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  uint32_t state_;
};

// Returns kPlayerX or kPlayerO if that player has three in a row, else 0.
TTT_HD inline int Winner(const int8_t* board) {
  const int sums[8] = {
      board[0] + board[1] + board[2], board[3] + board[4] + board[5],
      board[6] + board[7] + board[8], board[0] + board[3] + board[6],
      board[1] + board[4] + board[7], board[2] + board[5] + board[8],
      board[0] + board[4] + board[8], board[2] + board[4] + board[6]};
  for (int i = 0; i < 8; ++i) {
    if (sums[i] == 3) return kPlayerX;
    if (sums[i] == -3) return kPlayerO;
  }
  return 0;
}

TTT_HD inline bool IsFull(const int8_t* board) {
  for (int i = 0; i < kNumCells; ++i) {
    if (board[i] == kEmpty) return false;
  }
  return true;
}

// Heuristic score of playing `move` as `player`. Style B only changes the
// positional preference, never the win/block priorities.
TTT_HD inline int HeuristicScore(const int8_t* board, int move, int player,
                                 bool style_b) {
  if (board[move] != kEmpty) return -1000;

  int8_t scratch[kNumCells];
  for (int i = 0; i < kNumCells; ++i) scratch[i] = board[i];

  scratch[move] = static_cast<int8_t>(player);
  if (Winner(scratch) == player) return 100;  // Immediate win.

  scratch[move] = static_cast<int8_t>(-player);
  if (Winner(scratch) == -player) return 80;  // Blocks an opponent win.

  const bool is_center = (move == 4);
  const bool is_corner = (move == 0 || move == 2 || move == 6 || move == 8);
  int score = is_center ? 10 : (is_corner ? 5 : 3);
  if (style_b && is_corner) score -= 2;
  if (style_b && !is_center && !is_corner) score += 4;
  return score;
}

// Negamax with alpha-beta pruning. Returns the game value from the point of
// view of `player` (who is to move): +1 win, 0 draw, -1 loss.
TTT_HD inline int Negamax(int8_t* board, int player, int alpha, int beta) {
  const int winner = Winner(board);
  if (winner != 0) return (winner == player) ? 1 : -1;
  if (IsFull(board)) return 0;

  const int order[kNumCells] = {4, 0, 2, 6, 8, 1, 3, 5, 7};
  int best = -2;
  for (int i = 0; i < kNumCells; ++i) {
    const int move = order[i];
    if (board[move] != kEmpty) continue;
    board[move] = static_cast<int8_t>(player);
    const int value = -Negamax(board, -player, -beta, -alpha);
    board[move] = kEmpty;
    if (value > best) best = value;
    if (best > alpha) alpha = best;
    if (alpha >= beta) break;
  }
  return best;
}

// Chooses a move for `type`. With probability epsilon_permille / 1000 the
// move is replaced by a random legal move (this keeps games varied and makes
// even the perfect player beatable). Ties are broken randomly.
TTT_HD inline int ChooseMove(int type, const int8_t* board, int player,
                             int epsilon_permille, Rng* rng) {
  int legal[kNumCells];
  int num_legal = 0;
  for (int i = 0; i < kNumCells; ++i) {
    if (board[i] == kEmpty) legal[num_legal++] = i;
  }
  if (num_legal == 0) return -1;

  const bool explore =
      epsilon_permille > 0 &&
      rng->Below(1000) < static_cast<uint32_t>(epsilon_permille);
  if (type == kRandom || explore) return legal[rng->Below(num_legal)];

  int8_t scratch[kNumCells];
  int ties[kNumCells];
  int num_ties = 0;
  int best_score = -100000;
  for (int i = 0; i < num_legal; ++i) {
    const int move = legal[i];
    int score;
    if (type == kMinimax) {
      for (int c = 0; c < kNumCells; ++c) scratch[c] = board[c];
      scratch[move] = static_cast<int8_t>(player);
      score = -Negamax(scratch, -player, -1, 1);
    } else {
      score = HeuristicScore(board, move, player, type == kHeuristicB);
    }
    if (score > best_score) {
      best_score = score;
      num_ties = 0;
    }
    if (score == best_score) ties[num_ties++] = move;
  }
  return ties[rng->Below(num_ties)];
}

// Plays one complete game; X moves first. Returns kPlayerX, kPlayerO or 0
// (draw). If `history` is non-null it receives the sequence of moves, padded
// with -1 (it must hold kNumCells entries).
TTT_HD inline int PlayGame(int type_x, int type_o, uint32_t seed,
                           uint32_t game_id, int epsilon_permille,
                           int8_t* history) {
  Rng rng(seed, game_id);
  int8_t board[kNumCells];
  for (int i = 0; i < kNumCells; ++i) {
    board[i] = kEmpty;
    if (history != nullptr) history[i] = -1;
  }

  int player = kPlayerX;
  for (int ply = 0; ply < kNumCells; ++ply) {
    const int type = (player == kPlayerX) ? type_x : type_o;
    const int move = ChooseMove(type, board, player, epsilon_permille, &rng);
    board[move] = static_cast<int8_t>(player);
    if (history != nullptr) history[ply] = static_cast<int8_t>(move);
    const int winner = Winner(board);
    if (winner != 0) return winner;
    player = -player;
  }
  return 0;
}

}  // namespace ttt

#endif  // TTT_SRC_GAME_H_
