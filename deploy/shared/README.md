# 共享 C/C++ 引擎

目录：`/workspace/wekws-workflow/deploy/shared`。这里只放 `deploy/android` 与 `deploy/linux` 共用的 C/C++ 源码；平台适配代码分别位于 `deploy/android/app/src/main/cpp/jni/` 与 `deploy/linux/src/{cli,io}/`。

共享头文件统一使用 `kws/` include 前缀，用于和只读上游 `wekws/` 区分：

```text
include/kws/util/json.h                  轻量 JSON 解析
include/kws/runtime/runtime_config.h     config.json 解析
include/kws/decoder/ctc_beam_search.h    CTC prefix beam search
include/kws/frontend/{fft,fbank,feature_pipeline}.h  Kaldi 风格 fbank
include/kws/engine/kws_engine.h          多路引擎、batch ORT Run
src/kws/{util,runtime,decoder,frontend,engine}/      对应实现
```

Android CMake 通过 `SHARED_ROOT` 引用 `../shared`，显式列出共享源码和 `jni/jni_bridge.cc`，不编译 `wav_reader` 或任何 `*_cli.cc`。Linux `build.sh` 使用同一组共享源码，再链接 `src/io/` 与 `src/cli/`。

构建命令从仓库根目录执行：

```bash
source scripts/common/env.sh
bash scripts/05_deploy/build_linux_cli.sh
```

共享代码不得修改 score 公式 `sqrt(∏ token_prob)`、beam 3 / path 20 / `prob>0.05` / `abs_tol=1e-6`、每关键词阈值、cooldown/reset 或 ONNX posterior 契约；变更必须先在 `deploy/linux` 完成三方 score 对齐。
