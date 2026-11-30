# Tasks

## 1. 目录迁移与忽略规则

- [x] 1.1 用 `git mv` 将根级 `android/` 迁为 `deploy/android/`，并创建 `deploy/linux/`、`deploy/shared/` 骨架；验证 `deploy/android/app/src/main/assets/` 存在且根级 `android/` 不存在
- [x] 1.2 将共享 C/C++ 源码按职责迁入 `deploy/shared/include/kws/{util,runtime,decoder,frontend,engine}/` 与 `deploy/shared/src/kws/{util,runtime,decoder,frontend,engine}/`；验证四类以上类别目录齐全且 `deploy/shared` 下无旧 `engine/` 平铺目录
- [x] 1.3 将 Linux CLI 与 WAV IO 源码迁入 `deploy/linux/src/cli/`、`deploy/linux/src/io/`，测试 WAV 迁入 `deploy/linux/tests/data/`；验证三个 `*_cli.cc`、`wav_reader.{h,cc}` 与四个 WAV 都在新路径
- [x] 1.4 更新根 `.gitignore` 与嵌套 `.gitignore`，把 ONNX 例外改为 `!deploy/android/app/src/main/assets/kws.onnx` 并忽略 `deploy/linux/build/`、`deploy/linux/tests/out/`、`deploy/android/third_party/onnxruntime/`；验证 `git ls-files '*.onnx'` 只含新 assets 路径且 `git check-ignore -v deploy/android/app/src/main/assets/kws.onnx` 不判定为忽略

## 2. C/C++ include 与构建清单

- [x] 2.1 将共享及平台 C/C++ 的 include 从 `engine/...` 改为 `kws/...`，Linux WAV 引用改为 `io/wav_reader.h`；验证 `grep -R '"engine/' deploy --include='*.h' --include='*.cc' --include='*.cpp'` 为空且 `grep -R '#include "kws/' deploy` 命中
- [x] 2.2 更新 `deploy/android/app/src/main/cpp/CMakeLists.txt`，增加 `SHARED_ROOT`、shared include path 与分类后的共享源码清单，JNI 源码改为 `jni/jni_bridge.cc`；验证 CMake 源码清单包含 `src/kws/engine/kws_engine.cc` 且不包含 `wav_reader` 或 `*_cli`
- [x] 2.3 更新 `deploy/linux/build.sh`，使用分类后的共享源码、`src/cli/` 与 `src/io/` 源码，并增加 `deploy/shared/include` 与 `deploy/linux/src` include path；验证 `bash deploy/linux/build.sh` 成功且 `deploy/linux/build/{kws-detect-cli,ctc-decoder-cli,fbank-dump-cli}` 三个二进制存在
- [x] 2.4 将 ORT Mobile 下载脚本迁到 `deploy/android/export/download_ort_mobile.sh`，并核对 Gradle `jniLibs.srcDirs` 指向 `deploy/android/third_party/onnxruntime/lib`；验证脚本目标目录与 `app/build.gradle` 中的 jniLibs 路径一致且 `bash -n` 通过

## 3. 脚本入口与资产消费者

- [x] 3.1 将 APK 构建实现迁到 `deploy/android/build_apk.sh`，`scripts/05_deploy/build_apk.sh` 改为 source `scripts/common/env.sh` 后转发；验证 wrapper 调用新路径、参数透传且 `bash -n` 通过
- [x] 3.2 将 Linux CLI 构建实现迁到 `deploy/linux/build.sh`，`scripts/05_deploy/build_linux_cli.sh` 改为转发入口且不保留旧 `build_android_host.sh`；验证 `bash scripts/05_deploy/build_linux_cli.sh` 生成的二进制位于 `deploy/linux/build/`
- [x] 3.3 将对齐实现迁到 `deploy/linux/compare_scores.sh`，`scripts/05_deploy/compare_scores.sh` 改为转发入口，默认 WAV 为 `deploy/linux/tests/data/ch0.wav`，资产指向 `deploy/android/app/src/main/assets/`；验证 `--onnx-only` 调用输出包含 Python、Native decoder 与 Native streaming engine 三段
- [x] 3.4 更新 `scripts/03_export/export_android_onnx.py`、`scripts/04_eval/onnx_kws_core.py`、`deploy/linux/tools/onnx_reference.py` 的部署资产路径常量；验证三者都解析到 `deploy/android/app/src/main/assets/` 且无根级 `android/app/src/main/assets/` 有效引用
- [x] 3.5 更新 `scripts/05_deploy/generate_alignment_report.py` 默认样本为 `deploy/linux/tests/data/ch0.wav` 与 `deploy/linux/tests/data/ch_nihao.wav`；验证生成后的 `docs/evaluation/streaming_alignment_report.md` 不再引用旧 WAV 路径

## 4. 文档与工程说明同步

- [x] 4.1 更新 `AGENTS.md`、`README.md`、`docs/README.md` 与当前 `docs/` 手册/架构/评测文档中的部署路径和命令；验证排除 `openspec/changes/archive/` 后无 `android/tests`、`android/build_host`、`android/app`、`android/export`、`android/third_party` 有效引用
- [x] 4.2 将 `android/README.md` 迁为 `deploy/android/README.md`，并新增 `deploy/linux/README.md` 与 `deploy/shared/README.md` 说明各自职责、构建命令与产物路径；验证三个 README 均存在且命令可直接从仓库根目录执行
- [x] 4.3 保持 `openspec/changes/archive/` 不变，并确认 delta specs 仍与实施结果一致；验证 `git status --short` 中归档目录无改动

## 5. 集成验收

- [x] 5.1 运行 `bash scripts/05_deploy/compare_scores.sh --onnx-only deploy/linux/tests/data/ch0.wav` 与 `ch_nihao.wav`；验证 score 锚点 `0.783478`、`0.224239` 在既有容差内且关键词判定不变
- [x] 5.2 运行旧路径与平台边界检查：`grep -R '"engine/' deploy`、`grep -R wav_reader deploy/android`、排除 archive 的旧 `android/` 路径 grep；验证三项均无有效命中
- [x] 5.3 运行 `openspec validate --all --strict`；验证严格校验通过且 active change 所需 artifacts 完整
- [x] 5.4 在无 Android SDK 环境下运行 `bash scripts/05_deploy/build_apk.sh`；验证脚本明确报 SDK 缺失并失败，不声称 APK 已构建或安装验证
- [x] 5.5 为三个 Linux host CLI 增加标准 CLI 解析：本地 header-only 选项解析器、`-h/--help`、命名选项、退出码 0/1/2，并保留位置参数兼容；验证三个 `--help` 正常、未知选项退出 1、命名选项与位置参数得到相同 score，且 `compare_scores.sh` 使用命名选项
- [x] 5.6 将 Linux host 可执行文件名改为连字符风格 `kws-detect-cli`、`ctc-decoder-cli`、`fbank-dump-cli`，源码文件名保留下划线；验证 `deploy/linux/build/` 只含新名称二进制、`compare_scores.sh` 和文档同步，且 score 锚点不变
