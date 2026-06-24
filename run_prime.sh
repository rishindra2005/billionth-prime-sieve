#!/bin/bash
set -e
set -o pipefail

TARGET_C="prime.c"
OUTPUT_EXE="prime_executable"

echo "⚙️  Compiling $TARGET_C..."
g++ -O3 -march=native -fopenmp \
    -mavx512f -mavx512cd -mavx512vpopcntdq \
    -funroll-loops -ffast-math \
    "$TARGET_C" -o "$OUTPUT_EXE" -lm
echo "✅ Compilation successful!"
echo "---------------------------------------------------"
echo "🚀 Running: 1,000,000,000th prime"
echo "---------------------------------------------------"
START=$(date +%s%N)
./"$OUTPUT_EXE"
END=$(date +%s%N)
ELAPSED_MS=$(( (END - START) / 1000000 ))
ELAPSED_S=$(awk "BEGIN {printf \"%.3f\", $ELAPSED_MS / 1000}")
echo "---------------------------------------------------"
echo "⏱️  Runtime: ${ELAPSED_S}s  (${ELAPSED_MS}ms)"
echo "✅ Execution complete."