# GPU Tic-Tac-Toe Tournament (CUDA)

A CUDA program in which **every GPU thread plays one complete game of
tic-tac-toe**. A single kernel launch plays hundreds of thousands to millions
of games between four kinds of players, and the results are compared with a
single-threaded CPU baseline that runs the *same* game code.

Built as the capstone project for the *GPU Specialization*
(CUDA at Scale for the Enterprise).

## Why this project

Tic-tac-toe is tiny, but a *tournament* of it is a good GPU workload:

* Millions of **independent** games - an embarrassingly parallel problem.
* Each game is a **small, branchy, integer-only** computation, which makes it a
  good test of how well a GPU copes with warp divergence.
* The perfect player (minimax) does real work per move (a recursive
  alpha-beta search), so the kernel is compute-bound rather than just a
  memory-copy benchmark.
* Because the game is solved, the results can be **checked for correctness**:
  perfect play must never lose, and the CPU and GPU must agree exactly.

## Players

| Name          | Strategy |
|---------------|----------|
| `random`      | Uniformly random legal move. |
| `heuristic_a` | Win now (100) > block the opponent's win (80) > center (10) > corner (5) > edge (3). |
| `heuristic_b` | Same priorities, but prefers edges (+4) and dislikes corners (-2). |
| `minimax`     | Perfect play: negamax with alpha-beta pruning over the whole game tree. |

Every player can also "blunder" with probability `--epsilon` (default 5%): the
chosen move is replaced by a random legal move. Without this, deterministic
players would replay the same game millions of times. Ties between equally
good moves are always broken randomly.

## How the GPU is used

```
__global__ PlayGamesKernel(...)       // 1 thread = 1 game, no grid-stride loop
    game = blockIdx.x * blockDim.x + threadIdx.x
    results[game] = PlayGame(type_x, type_o, seed, game, epsilon, moves)
```

* **One thread = one game.** Threads share nothing, so there is no
  synchronisation and no atomics. Each thread keeps its board, move list and
  RNG state in registers / local memory.
* **Deterministic per-game RNG.** Each game seeds a small integer PCG-style
  generator from `(seed, game_id)`. Being integer-only, the stream is
  bit-identical on CPU and GPU.
* **Recursion on the device.** `minimax` uses a recursive negamax with
  alpha-beta pruning (depth <= 9); the kernel raises the per-thread stack limit
  to 4 KiB for this.
* **Shared code, two targets.** All game logic lives in
  [`src/game.h`](src/game.h) as `__host__ __device__` functions, so the CPU
  baseline and the GPU execute the same source.
* **Verification.** After each matchup the first `--cpu_games` games are
  replayed on the CPU and compared game-by-game (outcome *and* every move of
  the recorded sample games) with the GPU results. Any difference is reported
  and the program exits non-zero.
* **Timing.** Kernel time is measured with CUDA events; "total" time also
  includes `cudaMalloc` and the copy back. The speed-up is the ratio of
  games/second, so the CPU baseline can play fewer games.

Hardware-relevant observations (to be confirmed with your own run, see
*Results*): the random and heuristic players have nearly uniform work per
thread, while minimax threads differ a lot (pruning depends on the position),
so warps containing minimax games spend time waiting on their slowest lane.
`scripts/run.sh` includes a block-size sweep to look at this.

## Repository layout

```
src/game.h             shared host/device game logic (players, negamax, RNG)
src/gpu_tournament.cu  CUDA kernel + host launch code
src/cpu_tournament.cc  single-threaded CPU baseline
src/options.cc         CLI parsing, matchup file parsing
src/report.cc          tables, CSV writers, board printing
src/main.cc            orchestration and verification
src/gpu_stub.cc        replaces the .cu file in CPU-only builds
configs/*.csv          input matchup lists
scripts/run.sh         build + run everything, saves artifacts to results/
python/plot_results.py charts from the CSV files
notebooks/run_on_colab.ipynb   one-click run on a free Colab GPU
Makefile
```

## Requirements

* NVIDIA GPU + CUDA Toolkit 11.6+ (`nvcc`), GNU make, a C++14 compiler.
* Optional: Python 3 with `matplotlib` for the charts.
* No GPU? Use the Colab notebook (T4 GPU runtime), or
  `make cpu_only` to build and test the CPU baseline anywhere.

## Build

```bash
make                       # -> bin/ttt_tournament   (GPU_ARCH=native)
make GPU_ARCH=sm_75        # explicit architecture, e.g. Colab T4
make cpu_only              # -> bin/ttt_cpu_only     (no CUDA needed)
```

## Run

```bash
make run                   # all 16 pairings, 1,000,000 games each
make demo                  # one game printed move by move
bash scripts/run.sh        # full artifact run (log, CSVs, plots) -> results/
```

### Command-line options

| Option | Default | Meaning |
|--------|---------|---------|
| `--games N` | 100000 | Games per matchup on the GPU. |
| `--cpu_games N` | 2000 | Games per matchup in the CPU baseline / verification. |
| `--seed S` | 12345 | Base RNG seed. |
| `--epsilon P` | 0.05 | Probability (0..1) of a random move. |
| `--block_size B` | 256 | CUDA threads per block (32..1024). |
| `--sample_games K` | 20 | Games per matchup whose moves are written to CSV. |
| `--matchups_file F` | all 16 | CSV `x_player,o_player,games`. |
| `--output_dir D` | `results` | Where CSV files go. |
| `--demo` | off | Play one game and print every board. |
| `--x NAME --o NAME` | `heuristic_a` / `heuristic_b` | Players for `--demo`. |

Example:

```bash
./bin/ttt_tournament --matchups_file configs/matchups.csv --epsilon 0 \
    --block_size 128 --output_dir results/perfect_play
```

## Output files

| File | Content |
|------|---------|
| `results/matchup_summary.csv` | Per pairing: wins/draws, GPU and CPU timing, speed-up, `gpu_matches_cpu`. |
| `results/sample_games.csv` | Move sequences of the first K games of each pairing. |
| `results/perfect_play/` | Same files for the epsilon = 0 run on `configs/matchups.csv`. |
| `results/block_sweep/bs*/` | Minimax-vs-minimax at block sizes 32...1024. |
| `results/run_log.txt` | Full console log incl. `nvidia-smi` and `nvcc --version`. |
| `results/*.png` | Outcome heatmaps, speed-up chart, block-size chart. |

## Correctness checks already performed

Run on the CPU build (`make cpu_only`) with all 16 pairings, 4,000 games each
(64,000 games) and `--epsilon 0`, using the same `game.h` code that the
kernel runs:

* `minimax` never lost a game, as X or as O, against any player including
  itself (minimax vs minimax: 100% draws).
* Random vs random gives X ~59% / O ~29% / draws ~13%, matching the known
  first-player advantage.

## Results

> Fill in after running on a GPU (`scripts/run.sh`):
> GPU model, total games played, GPU vs CPU speed-up per pairing, whether
> `GPU vs CPU verification: ALL MATCHES OK` was printed, and the best block
> size from the sweep. The log and charts are in `results/`.

## Lessons learned

* Making CPU and GPU results *bit-identical* needs an integer-only RNG and
  shared source code; floating-point or library RNGs differ between targets.
* Deterministic strategies need injected randomness (epsilon, random
  tie-breaking), otherwise millions of games collapse into a few distinct ones.
* Recursive device functions work, but the per-thread stack limit has to be
  raised and recursion depth bounded.
* Divergence between lanes, not arithmetic, is the main cost of the minimax
  workload.

## Possible next steps

* Reorganise work so a warp handles games of similar cost (sort by player
  type or board state) to reduce divergence.
* Cache solved positions in `__constant__`/shared memory (there are only 5,478
  reachable positions) and turn minimax into a table lookup.
* Replace the CPU baseline with an OpenMP version for a fairer comparison.
* Extend to larger games (Connect Four) with Monte-Carlo tree search.
