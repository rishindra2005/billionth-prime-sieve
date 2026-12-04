#!/bin/bash
# Median of 5 runs at n=1e9 (override: N=... RUNS=...)
N=${N:-1e9}; RUNS=${RUNS:-5}
for i in $(seq "$RUNS"); do ./prime "$N" "$@" | awk '/^time/ {print $3}'; done | sort -n |
  awk '{a[NR]=$1} END {printf "median of %d runs: %.3f s (min %.3f, max %.3f)\n", NR, a[int((NR+1)/2)], a[1], a[NR]}'
