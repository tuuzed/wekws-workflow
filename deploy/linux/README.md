# Linux host 对齐工程

目录：`/workspace/wekws-workflow/deploy/linux`。这里只放 Linux host CLI、WAV IO、对齐脚本与测试样本；Android 工程在 `../android/`，共享 C/C++ 引擎在 `../shared/`。

所有命令从仓库根目录 `/workspace/wekws-workflow` 执行：

```bash
source scripts/common/env.sh
bash scripts/05_deploy/build_linux_cli.sh
bash scripts/05_deploy/compare_scores.sh --onnx-only deploy/linux/tests/data/ch0.wav
bash scripts/05_deploy/compare_scores.sh --onnx-only deploy/linux/tests/data/ch_nihao.wav
```

## 目录说明

```text
build.sh                    host CLI 构建实体（scripts/05_deploy/build_linux_cli.sh 转发）
compare_scores.sh           score 对齐实体（scripts/05_deploy/compare_scores.sh 转发）
src/cli/                    三个 CLI main：kws/ctc_decoder/fbank_dump
src/io/wav_reader.{h,cc}    仅 host 使用的 WAV 读取
tools/onnx_reference.py     Python/ORT posterior 与参考 score
tests/data/                 ch0/ch1/ch_nihao/stereo WAV
tests/out/                  对齐中间输出（本地产物，不入库）
build/                      host 二进制（本地产物，不入库）
../android/app/src/main/assets/ 对齐使用的唯一部署资产路径
```

## 构建产物与依赖

`build.sh` 生成：

```text
deploy/linux/build/kws-detect-cli      fbank -> ONNX -> CTC 的流式引擎
deploy/linux/build/ctc-decoder-cli   直接在 ONNX posterior 上跑 Native decoder
deploy/linux/build/fbank-dump-cli    fbank 调试导出
```

ORT headers 默认来自 `deploy/android/third_party/onnxruntime/include`（缺失时先跑 `bash deploy/android/export/download_ort_mobile.sh`）；也可用 `ORT_INC=/path/to/headers` 显式覆盖。ORT 运行库取自当前 Python 环境的 `onnxruntime` 包。CLI 与 WAV IO 源码不进入 Android `libkws.so`。

## 标准 CLI 用法

三个 CLI 都支持 `-h` / `--help`、长选项和短选项；用法错误退出码为 1，运行时错误为 2，成功为 0。旧的位置参数形式仍然兼容，但内部脚本统一使用命名选项。

```bash
LD_LIBRARY_PATH=deploy/linux/build deploy/linux/build/kws-detect-cli --help
LD_LIBRARY_PATH=deploy/linux/build deploy/linux/build/ctc-decoder-cli --help
LD_LIBRARY_PATH=deploy/linux/build deploy/linux/build/fbank-dump-cli --help

LD_LIBRARY_PATH=deploy/linux/build deploy/linux/build/kws-detect-cli \
  --model deploy/android/app/src/main/assets/kws.onnx \
  --config deploy/android/app/src/main/assets/config.json \
  --wav deploy/linux/tests/data/ch0.wav
```

| CLI | 命名选项 | 兼容位置参数 |
|---|---|---|
| `kws-detect-cli` | `--model/-m`、`--config/-c`、`--wav/-w`、`--channels/-n`、`--debug-json/-d` | `MODEL CONFIG WAV [CHANNELS]` |
| `ctc-decoder-cli` | `--config/-c`、`--probs/-p`、`--frames/-n` | `CONFIG PROBS_BIN FRAMES` |
| `fbank-dump-cli` | `--wav/-w`、`--out/-o` | `WAV OUT_BIN` |

选项解析实现是 `src/cli/cli_options.h`，无第三方依赖。`--debug_json` 作为 `--debug-json` 的别名保留。源码文件名沿用 C++ 习惯的下划线（如 `src/cli/kws_detect_cli.cc`），只有可执行文件名使用连字符。

## 对齐契约

部署资产固定为 `deploy/android/app/src/main/assets/` 下的 `kws.onnx`、`config.json`、`keywords.txt` 与 `id_to_token.json`。默认 checkpoint 为 `$DEPLOY_CHECKPOINT`（`work/exp/hi_xiaowen/ds_tcn_ctc/avg_30.pt`），可用 `CHECKPOINT` 覆盖。当前 `work/data` 缺 `global_cmvn` 时优先使用 `--onnx-only`。

score 锚点：`ch0.wav` 为 `嗨小问 0.783478`，`ch_nihao.wav` 为 `你好问问 0.224239`。阈值按关键词独立读取 `keywords[].trigger_threshold`，不使用全局 `ctc.trigger_threshold`。
