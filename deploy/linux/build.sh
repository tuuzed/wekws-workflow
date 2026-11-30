#!/usr/bin/env bash
set -euo pipefail

LINUX_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPLOY_ROOT="$(cd "$LINUX_ROOT/.." && pwd)"
WORKSPACE_ROOT="$(cd "$DEPLOY_ROOT/.." && pwd)"
source "$WORKSPACE_ROOT/scripts/common/env.sh"

SHARED_ROOT="$DEPLOY_ROOT/shared"
SRC="$LINUX_ROOT/src"
BUILD="$LINUX_ROOT/build"
mkdir -p "$BUILD"

# Remove legacy underscore-named binaries so only the current CLI names remain.
rm -f "$BUILD/kws_detect_cli" "$BUILD/ctc_decoder_cli" "$BUILD/fbank_dump_cli"

if [[ -z "${ORT_INC:-}" ]]; then
    ORT_INC="$DEPLOY_ROOT/android/third_party/onnxruntime/include"
fi
if [[ ! -f "$ORT_INC/onnxruntime_cxx_api.h" ]]; then
    echo "ORT headers not found in $ORT_INC; run: bash deploy/android/export/download_ort_mobile.sh (or set ORT_INC)" >&2
    exit 1
fi

ORT_LIB_DIR="$("$PYTHON_BIN" - <<'PY'
import pathlib
import onnxruntime
print(pathlib.Path(onnxruntime.__file__).parent / "capi")
PY
)"
ORT_LIB="$(find "$ORT_LIB_DIR" -maxdepth 1 -name 'libonnxruntime.so*' -type f | head -1)"
if [[ -z "$ORT_LIB" ]]; then
    echo "libonnxruntime.so not found in $ORT_LIB_DIR" >&2
    exit 1
fi
ORT_LIB_NAME="$(basename "$ORT_LIB")"
ln -sf "$ORT_LIB" "$BUILD/libonnxruntime.so.1"

KWS_SHARED_SOURCES=(
    "$SHARED_ROOT/src/kws/util/json.cc"
    "$SHARED_ROOT/src/kws/runtime/runtime_config.cc"
    "$SHARED_ROOT/src/kws/decoder/ctc_beam_search.cc"
    "$SHARED_ROOT/src/kws/frontend/fft.cc"
    "$SHARED_ROOT/src/kws/frontend/fbank.cc"
    "$SHARED_ROOT/src/kws/frontend/feature_pipeline.cc"
    "$SHARED_ROOT/src/kws/engine/kws_engine.cc"
)

echo "Building kws-detect-cli"
g++ -std=c++14 -O2 -pthread \
    -I"$SHARED_ROOT/include" -I"$SRC" -I"$ORT_INC" \
    "${KWS_SHARED_SOURCES[@]}" \
    "$SRC/io/wav_reader.cc" \
    "$SRC/cli/kws_detect_cli.cc" \
    -L"$ORT_LIB_DIR" -l:"$ORT_LIB_NAME" \
    -Wl,-rpath,"$ORT_LIB_DIR" \
    -o "$BUILD/kws-detect-cli"

echo "Building ctc-decoder-cli"
g++ -std=c++14 -O2 -pthread \
    -I"$SHARED_ROOT/include" \
    "$SHARED_ROOT/src/kws/util/json.cc" \
    "$SHARED_ROOT/src/kws/runtime/runtime_config.cc" \
    "$SHARED_ROOT/src/kws/decoder/ctc_beam_search.cc" \
    "$SRC/cli/ctc_decoder_cli.cc" \
    -o "$BUILD/ctc-decoder-cli"

echo "Building fbank-dump-cli"
g++ -std=c++14 -O2 -pthread \
    -I"$SHARED_ROOT/include" -I"$SRC" \
    "$SHARED_ROOT/src/kws/util/json.cc" \
    "$SHARED_ROOT/src/kws/runtime/runtime_config.cc" \
    "$SHARED_ROOT/src/kws/frontend/fft.cc" \
    "$SHARED_ROOT/src/kws/frontend/fbank.cc" \
    "$SHARED_ROOT/src/kws/frontend/feature_pipeline.cc" \
    "$SRC/io/wav_reader.cc" \
    "$SRC/cli/fbank_dump_cli.cc" \
    -o "$BUILD/fbank-dump-cli"

echo "Host binaries are in $BUILD"
echo "Run with: LD_LIBRARY_PATH=$BUILD $BUILD/kws-detect-cli --model $DEPLOY_ROOT/android/app/src/main/assets/kws.onnx --config $DEPLOY_ROOT/android/app/src/main/assets/config.json --wav $LINUX_ROOT/tests/data/ch0.wav"
