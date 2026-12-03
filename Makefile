# GPU tic-tac-toe tournament.
#
#   make              build the CUDA version  -> bin/ttt_tournament
#   make run          build and run a default tournament
#   make demo         build and play one printed game
#   make cpu_only     build without CUDA (CPU baseline only, uses g++)
#   make lint         run cpplint (Google C++ Style Guide) if installed
#   make clean
#
# GPU_ARCH defaults to "native" (CUDA 11.6+). For older toolkits pass the
# compute capability explicitly, e.g. `make GPU_ARCH=sm_75` for a Tesla T4.

NVCC     ?= nvcc
CXX      ?= g++
GPU_ARCH ?= native
GAMES    ?= 1000000

NVCCFLAGS := -std=c++14 -O3 -arch=$(GPU_ARCH) -Isrc -lineinfo
CXXFLAGS  := -std=c++14 -O2 -Wall -Wextra -Isrc

SRC_COMMON := src/main.cc src/options.cc src/cpu_tournament.cc src/report.cc
SRC_GPU    := src/gpu_tournament.cu
HEADERS    := src/game.h src/tournament.h

TARGET     := bin/ttt_tournament
TARGET_CPU := bin/ttt_cpu_only

.PHONY: all run demo cpu_only lint clean

all: $(TARGET)

$(TARGET): $(SRC_COMMON) $(SRC_GPU) $(HEADERS)
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $(SRC_COMMON) $(SRC_GPU) -o $@

cpu_only: $(TARGET_CPU)

$(TARGET_CPU): $(SRC_COMMON) src/gpu_stub.cc $(HEADERS)
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(SRC_COMMON) src/gpu_stub.cc -o $@

run: $(TARGET)
	./$(TARGET) --games $(GAMES) --output_dir results

demo: $(TARGET)
	./$(TARGET) --demo --x minimax --o heuristic_b

lint:
	cpplint --filter=-legal/copyright,-build/include_subdir,-readability/casting \
	  --linelength=80 src/*.cc src/*.cu src/*.h

clean:
	rm -rf bin
