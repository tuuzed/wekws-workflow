#!/usr/bin/env bash
set -euo pipefail

LINUX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ROOT="$(cd "$LINUX_ROOT/.." && pwd)"
WORKSPACE_ROOT="$(cd "$DEPLOY_ROOT/.." && pwd)"
source "$WORKSPACE_ROOT/scripts/common/env.sh"

BUILD="$LINUX_ROOT/build"
ASSETS="$DEPLOY_ROOT/android/app/src/main/assets"
CHECKPOINT="${CHECKPOINT:-$DEPLOY_CHECKPOINT}"

WAV=""
ONNX_ONLY=()

usage() {
    cat <<EOF
Usage: $0 [--onnx-only] [wav]

  --onnx-only  Skip train CMVN and PyTorch checkpoint comparison. This is the
               default verification path when work/data/.../global_cmvn is absent.
  wav          Input WAV (default: $LINUX_ROOT/tests/data/ch0.wav)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --onnx-only) ONNX_ONLY+=("--onnx_only"); shift ;;
        -h|--help) usage; exit 0 ;;
        *) WAV="$1"; shift ;;
    esac
done
WAV="${WAV:-$LINUX_ROOT/tests/data/ch0.wav}"

NAME="$(basename "$WAV" .wav)"
OUT="$LINUX_ROOT/tests/out/$NAME"

"$PYTHON_BIN" "$LINUX_ROOT/tools/onnx_reference.py" \
    --wav "$WAV" \
    --onnx "$ASSETS/kws.onnx" \
    --config_json "$ASSETS/config.json" \
    --checkpoint "$CHECKPOINT" \
    --out_dir "$OUT" \
    "${ONNX_ONLY[@]}"

T="$("$PYTHON_BIN" - <<PY
import numpy as np
print(np.load("$OUT/probs.npy").shape[0])
PY
)"

echo "Native posterior decoder on ONNX posteriors:"
"$BUILD/ctc-decoder-cli" \
    --config "$ASSETS/config.json" \
    --probs "$OUT/probs.bin" \
    --frames "$T"

echo "Native streaming engine (fbank -> ONNX -> CTC):"
LD_LIBRARY_PATH="$BUILD" "$BUILD/kws-detect-cli" \
    --model "$ASSETS/kws.onnx" \
    --config "$ASSETS/config.json" \
    --wav "$WAV"
