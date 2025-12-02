#!/usr/bin/env bash

# Build script for conv1d_tiny.c only
# This script builds the minimal 1D convolution baremetal test for Gemmini

set -e  # Exit on error

# Determine paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GEMMINI_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BENCH_COMMON="$GEMMINI_ROOT/riscv-tests/benchmarks/common"

# Compiler and flags
CC_BAREMETAL="riscv64-unknown-elf-gcc"

CFLAGS=(
    -DPREALLOCATE=1
    -DMULTITHREAD=1
    -mcmodel=medany
    -std=gnu99
    -O2
    -ffast-math
    -fno-common
    -fno-builtin-printf
    -fno-tree-loop-distribute-patterns
    -march=rv64gc
    -Wa,-march=rv64gc
    -lm
    -lgcc
    -I"$GEMMINI_ROOT/riscv-tests"
    -I"$GEMMINI_ROOT/riscv-tests/env"
    -I"$GEMMINI_ROOT"
    -I"$BENCH_COMMON"
    -DID_STRING=0
    -DPRINT_TILE=0
    -nostdlib
    -nostartfiles
    -static
    -T"$BENCH_COMMON/test.ld"
    -DBAREMETAL=1
)

# Source files
SRC="$SCRIPT_DIR/conv1d_tiny.c"
OUTPUT="$SCRIPT_DIR/conv1d_tiny-baremetal"

echo "Building conv1d_tiny-baremetal..."
echo "Source: $SRC"
echo "Output: $OUTPUT"
echo ""

# Build command
$CC_BAREMETAL "${CFLAGS[@]}" \
    "$SRC" \
    "$BENCH_COMMON"/*.c \
    "$BENCH_COMMON"/*.S \
    -o "$OUTPUT"

if [ $? -eq 0 ]; then
    echo ""
    echo "Build successful: $OUTPUT"
else
    echo ""
    echo "Build failed!"
    exit 1
fi
