#!/usr/bin/env bash
# Configure the native ggml engine with the SYCL backend for Intel Xe2 (Battlemage, e.g. Arc Pro B60).
# Usage: configure_xe2.sh <build-dir> <executorch-checkout> [extra cmake args]
# Needs: oneAPI (icx/icpx, setvars.sh), oneMKL devel (headers + cmake config), static libzip,
#        a Python with CPU torch (ExecuTorch looks up its headers).
set -euo pipefail
BUILD=$1; ET=$2; shift 2
: "${LIBZIP_DIR:?set LIBZIP_DIR to <prefix>/lib/cmake/libzip of a static libzip}"
: "${MKL_CMAKE_DIR:?set MKL_CMAKE_DIR to <mkl>/lib/cmake/mkl (oneMKL devel)}"
PY=${PYTHON:-python3}
# Apply the Xe2 patches to ggml (idempotent): see patches/README
GGML=$ET/backends/native/third-party/llama.cpp
for patch in "$(cd "$(dirname "$0")" && pwd)"/patches/*.patch; do
  if git -C "$GGML" apply --check "$patch" 2>/dev/null; then git -C "$GGML" apply "$patch";
  elif git -C "$GGML" apply --check -R "$patch" 2>/dev/null; then echo "already applied: $(basename "$patch")";
  else echo "cannot apply $patch" >&2; exit 1; fi
done
HERE=$(cd "$(dirname "$0")/.." && pwd)
cmake -G Ninja -S "$HERE/native" -B "$BUILD" \
  -DPython_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" \
  -Dlibzip_DIR="$LIBZIP_DIR" -DMKL_DIR="$MKL_CMAKE_DIR" \
  -DEXECUTORCH_SOURCE_DIR="$ET" \
  -DEXECUTORCH_BUILD_PRESET_FILE="$ET/tools/cmake/preset/linux.cmake" \
  -DEXECUTORCH_BUILD_CUDA=OFF -DEXECUTORCH_BUILD_MLX=OFF -DEXECUTORCH_BUILD_XNNPACK=OFF \
  -DEXECUTORCH_BUILD_NATIVE=ON -DEXECUTORCH_BUILD_NATIVE_GGML=ON \
  -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_F16=ON -DGGML_SYCL_DNN=OFF \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release \
  -DMUSE_GLIMMER_BUILD_BATCHING=ON "$@"
