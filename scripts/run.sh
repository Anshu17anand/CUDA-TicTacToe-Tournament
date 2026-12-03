#!/usr/bin/env bash
# Builds the project, runs the full tournament and a config-driven run, and
# stores every artifact (logs, CSVs, plots) under results/.
#
# Usage: scripts/run.sh [GAMES_PER_MATCHUP]   (default 1000000)
set -euo pipefail

cd "$(dirname "$0")/.."
GAMES="${1:-1000000}"
OUT="results"
mkdir -p "${OUT}"

STATUS=0
{
  echo "=== Environment ==="
  date -u +"%Y-%m-%dT%H:%M:%SZ"
  nvidia-smi || echo "nvidia-smi not available"
  nvcc --version || echo "nvcc not available"

  echo
  echo "=== Build ==="
  make clean
  make all

  echo
  echo "=== Run 1: all 16 pairings, ${GAMES} games each ==="
  ./bin/ttt_tournament --games "${GAMES}" --cpu_games 2000 --epsilon 0.05 \
    --output_dir "${OUT}"

  echo
  echo "=== Run 2: perfect play (epsilon = 0), matchups from config file ==="
  ./bin/ttt_tournament --matchups_file configs/matchups.csv --cpu_games 2000 \
    --epsilon 0 --output_dir "${OUT}/perfect_play"

  echo
  echo "=== Run 3: block size sweep (minimax vs minimax) ==="
  for BS in 32 64 128 256 512 1024; do
    echo "--- block size ${BS} ---"
    ./bin/ttt_tournament --matchups_file configs/minimax_only.csv \
      --cpu_games 200 --block_size "${BS}" \
      --output_dir "${OUT}/block_sweep/bs${BS}" | grep -E "minimax +minimax"
  done

  echo
  echo "=== Demo game ==="
  ./bin/ttt_tournament --demo --x minimax --o heuristic_b
} 2>&1 | tee "${OUT}/run_log.txt" || STATUS=$?

# Plot whatever was produced, even if a step above failed.
if command -v python3 >/dev/null 2>&1; then
  python3 python/plot_results.py "${OUT}" || echo "plotting skipped"
fi
exit "${STATUS}"
