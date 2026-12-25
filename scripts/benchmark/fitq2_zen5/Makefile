# QUANT-FITQ2-ZEN5-DECODE-BENCH-1 build. Pin every invocation, e.g.
#   HIP_VISIBLE_DEVICES=-1 nice -n 19 taskset -c 28-37 make -j8
GGML_ROOT ?= /mnt/raid0/llm/tmp/wt-s2-v14-unified-cert
GGML_BIN  ?= $(GGML_ROOT)/build-cpu-llg/bin
CC  ?= gcc
CXX ?= g++
ARCH    := -O3 -march=znver5 -ffp-contract=off
WARN    := -Wall -Wextra -Wpedantic -Wshadow
CFLAGS  := -std=c99 $(ARCH) $(WARN) -fPIC
CXXFLAGS:= -std=c++17 $(ARCH) $(WARN) -fopenmp -I. -isystem $(GGML_ROOT)/ggml/include \
           -DFITQ2_BUILD_FLAGS='"-O3 -march=znver5 -ffp-contract=off -fopenmp"'
LDFLAGS := -L$(GGML_BIN) -Wl,-rpath,$(GGML_BIN) -lggml-cpu -lggml-base -lm -fopenmp

all: libfitq2_zen5.so fitq2_zen5_bench

fitq2_zen5.o: fitq2_zen5.c fitq2_zen5.h
	$(CC) $(CFLAGS) -c $< -o $@

libfitq2_zen5.so: fitq2_zen5.o
	$(CC) -shared $< -lm -o $@

fitq2_zen5_bench: fitq2_zen5_bench.cpp fitq2_zen5.o fitq2_zen5.h
	$(CXX) $(CXXFLAGS) $< fitq2_zen5.o $(LDFLAGS) -o $@

clean:
	rm -f fitq2_zen5.o libfitq2_zen5.so fitq2_zen5_bench

.PHONY: all clean
