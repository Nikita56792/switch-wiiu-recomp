#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
NX_MAIN="${NX_MAIN:-${ROOT_DIR}/../nx-main}"
OUT_DIR="${ROOT_DIR}/build/shaders"
OUT_BIN="${OUT_DIR}/maxwell_cli"

mkdir -p "${OUT_DIR}"

clang -O2 -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare \
  -I"${NX_MAIN}/runtime/nvn/maxwell" \
  -I"${NX_MAIN}/runtime/nvn" \
  "${SCRIPT_DIR}/maxwell_cli.c" \
  "${NX_MAIN}/runtime/nvn/maxwell/translate.c" \
  -lm \
  -o "${OUT_BIN}"

echo "Built ${OUT_BIN} ($(file -b "${OUT_BIN}"))"
