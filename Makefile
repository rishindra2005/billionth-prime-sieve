CXX      ?= g++
ARCH     ?= -march=native
CXXFLAGS ?= -O3 -funroll-loops
CXXFLAGS += $(ARCH) -fopenmp -Wall -Wextra

prime: prime.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

test: prime
	./test.sh

bench: prime
	./bench.sh

clean:
	rm -f prime

.PHONY: test bench clean
