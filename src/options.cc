// Command-line parsing and matchup construction.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "tournament.h"

namespace ttt {
namespace {

const char* const kPlayerNames[kNumPlayerTypes] = {"random", "heuristic_a",
                                                   "heuristic_b", "minimax"};

bool ParseInt64(const char* text, int64_t* value) {
  char* end = nullptr;
  const long long parsed = std::strtoll(text, &end, 10);
  if (end == text || *end != '\0' || parsed < 0) return false;
  *value = parsed;
  return true;
}

std::string Trim(const std::string& text) {
  const size_t first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return "";
  const size_t last = text.find_last_not_of(" \t\r\n");
  return text.substr(first, last - first + 1);
}

}  // namespace

const char* PlayerName(int type) {
  if (type < 0 || type >= kNumPlayerTypes) return "unknown";
  return kPlayerNames[type];
}

bool ParsePlayer(const std::string& name, int* type) {
  for (int i = 0; i < kNumPlayerTypes; ++i) {
    if (name == kPlayerNames[i]) {
      *type = i;
      return true;
    }
  }
  return false;
}

void PrintUsage(const char* program) {
  std::printf(
      "GPU tic-tac-toe tournament: every CUDA thread plays one full game.\n\n"
      "Usage: %s [options]\n\n"
      "  --games N           games per matchup on the GPU (default 100000)\n"
      "  --cpu_games N       games per matchup for the CPU baseline and the\n"
      "                      GPU-vs-CPU check (default 2000)\n"
      "  --seed S            base RNG seed (default 12345)\n"
      "  --epsilon P         probability of a random move, 0..1 (default 0.05)\n"
      "  --block_size B      CUDA threads per block (default 256)\n"
      "  --sample_games K    record the moves of K games per matchup "
      "(default 20)\n"
      "  --matchups_file F   CSV with header x_player,o_player,games\n"
      "                      (default: all 16 pairings of the 4 players)\n"
      "  --output_dir D      where CSV files are written (default results)\n"
      "  --demo              play one game and print every board\n"
      "  --x NAME --o NAME   players for --demo (default heuristic_a vs "
      "heuristic_b)\n"
      "  --help              show this text\n\n"
      "Players: random, heuristic_a, heuristic_b, minimax\n",
      program);
}

bool ParseOptions(int argc, char** argv, Options* options,
                  std::string* error) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      options->help = true;
      return true;
    }
    if (arg == "--demo") {
      options->demo = true;
      continue;
    }
    // Every remaining option takes a value.
    if (i + 1 >= argc) {
      *error = "missing value for " + arg;
      return false;
    }
    const char* value = argv[++i];
    int64_t number = 0;
    if (arg == "--games" || arg == "--cpu_games" || arg == "--seed" ||
        arg == "--block_size" || arg == "--sample_games") {
      if (!ParseInt64(value, &number)) {
        *error = "invalid number for " + arg + ": " + value;
        return false;
      }
      if (arg == "--games") options->games = number;
      if (arg == "--cpu_games") options->cpu_games = number;
      if (arg == "--seed") options->seed = static_cast<uint32_t>(number);
      if (arg == "--block_size") {
        options->block_size = static_cast<int>(number);
      }
      if (arg == "--sample_games") {
        options->sample_games = static_cast<int>(number);
      }
    } else if (arg == "--epsilon") {
      char* end = nullptr;
      options->epsilon = std::strtod(value, &end);
      if (end == value || *end != '\0' || options->epsilon < 0.0 ||
          options->epsilon > 1.0) {
        *error = std::string("--epsilon must be in [0, 1], got ") + value;
        return false;
      }
    } else if (arg == "--matchups_file") {
      options->matchups_file = value;
    } else if (arg == "--output_dir") {
      options->output_dir = value;
    } else if (arg == "--x") {
      options->demo_x = value;
    } else if (arg == "--o") {
      options->demo_o = value;
    } else {
      *error = "unknown option: " + arg;
      return false;
    }
  }

  if (options->block_size < 32 || options->block_size > 1024) {
    *error = "--block_size must be between 32 and 1024";
    return false;
  }
  if (options->games < 1) {
    *error = "--games must be at least 1";
    return false;
  }
  return true;
}

bool BuildMatchups(const Options& options, std::vector<MatchupSpec>* matchups,
                   std::string* error) {
  matchups->clear();
  if (options.matchups_file.empty()) {
    for (int x = 0; x < kNumPlayerTypes; ++x) {
      for (int o = 0; o < kNumPlayerTypes; ++o) {
        MatchupSpec spec;
        spec.type_x = x;
        spec.type_o = o;
        spec.games = options.games;
        matchups->push_back(spec);
      }
    }
    return true;
  }

  std::ifstream file(options.matchups_file.c_str());
  if (!file) {
    *error = "cannot open matchups file: " + options.matchups_file;
    return false;
  }
  std::string line;
  int line_number = 0;
  while (std::getline(file, line)) {
    ++line_number;
    line = Trim(line);
    if (line.empty() || line[0] == '#') continue;
    std::stringstream fields(line);
    std::string x_name, o_name, games_text;
    std::getline(fields, x_name, ',');
    std::getline(fields, o_name, ',');
    std::getline(fields, games_text, ',');
    x_name = Trim(x_name);
    o_name = Trim(o_name);
    games_text = Trim(games_text);
    if (line_number == 1 && x_name == "x_player") continue;  // Header row.

    MatchupSpec spec;
    if (!ParsePlayer(x_name, &spec.type_x) ||
        !ParsePlayer(o_name, &spec.type_o) ||
        !ParseInt64(games_text.c_str(), &spec.games) || spec.games < 1) {
      char buffer[64];
      std::snprintf(buffer, sizeof(buffer), "bad matchup on line %d: ",
                    line_number);
      *error = std::string(buffer) + line;
      return false;
    }
    matchups->push_back(spec);
  }
  if (matchups->empty()) {
    *error = "no matchups found in " + options.matchups_file;
    return false;
  }
  return true;
}

}  // namespace ttt
