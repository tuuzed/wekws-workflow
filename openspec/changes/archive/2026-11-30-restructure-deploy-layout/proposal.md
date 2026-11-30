# Proposal

## Why

端侧部署代码目前把 Android 工程、Linux host CLI、共享 C/C++ 引擎以及构建/对齐脚本混在根级 `android/` 与 `scripts/05_deploy/` 中，导致平台边界不清、Native 源码按来源堆放而不是按职责分类，且部署资产路径在多个脚本和文档中重复出现。现在需要在不改变识别语义和部署工作点的前提下，收敛端侧部署目录事实来源并让 C/C++ 代码按类别可维护。

## What Changes

- **BREAKING** 根级 `android/` 工程目录迁移为 `deploy/android/`，Android 工程、assets、Gradle/CMake、JNI、ORT Mobile 下载与 APK 构建脚本统一位于该目录。
- **BREAKING** Android 部署资产唯一路径改为 `deploy/android/app/src/main/assets/`；导出脚本、WebUI ONNX 后端、对齐脚本与文档全部使用该路径。
- **BREAKING** Linux host CLI 工程代码与构建脚本迁到 `deploy/linux/`；host 二进制输出改为 `deploy/linux/build/`，测试 WAV 改为 `deploy/linux/tests/data/`。
- 新增 `deploy/shared/`，只放 Android/Linux 共用的 C/C++ 引擎代码；共享头文件使用 `kws/` 前缀，并按 `util`、`runtime`、`decoder`、`frontend`、`engine` 分类。
- C/C++ 平台适配代码按职责分离：Android 侧 `jni/`，Linux 侧 `cli/` 与 `io/`；Linux CLI 与 WAV 读取源码不再进入 Android `libkws.so`。
- `scripts/05_deploy/` 保留稳定工作流入口，但实现迁到 `deploy/android/` 与 `deploy/linux/`，目录内只保留 wrapper 和报告生成器；Linux CLI 构建入口改名为 `build_linux_cli.sh`，不保留旧 `build_android_host.sh` 兼容转发。
- Linux host CLI 增加标准选项解析：`-h/--help`、命名选项与统一退出码，内部调用改用命名选项，位置参数形式继续兼容；可执行文件名改为连字符风格 `kws-detect-cli`、`ctc-decoder-cli`、`fbank-dump-cli`，源码文件名仍用下划线。
- `.gitignore`、README、架构/评测/手册文档同步到新路径；`openspec/changes/archive/` 保持历史记录不修改。
- 不修改 `kws.onnx`、`config.json`、阈值、score 公式、CTC 参数或 cooldown/reset 语义；本次只调整目录、构建与引用路径。

## Capabilities

### New Capabilities

- 无新增 capability。

### Modified Capabilities

- `deployment-asset-export`: Android 部署导出资产的落点从 `android/app/src/main/assets/` 改为 `deploy/android/app/src/main/assets/`，并保持成组导出与 score 对齐契约。
- `workspace-artifact-layout`: 增加端侧部署代码与生成物的归属边界，定义 `deploy/android`、`deploy/linux`、`deploy/shared` 及按职责分类的 C/C++ 源码布局。
- `kws-workflow-scripts`: 部署验证入口继续由 `scripts/05_deploy/` 提供，但实体实现迁移到 `deploy/android/` 与 `deploy/linux/`，并保持现有命令可用。

## Impact

- 受影响代码：`android/` 全目录、`scripts/05_deploy/`、`scripts/03_export/export_android_onnx.py`、`scripts/04_eval/onnx_kws_core.py`、根 `.gitignore`。
- 受影响构建：Gradle/CMake 的共享源码路径与 include path、Linux host g++ 构建脚本、ORT Mobile 下载路径。
- 受影响命令：`build_apk.sh`、`build_linux_cli.sh`、`compare_scores.sh`、`generate_alignment_report.py` 的默认 WAV 与资产路径。
- 受影响文档：`README.md`、`AGENTS.md`、`docs/` 下的架构、手册与评测文档，以及当前 OpenSpec specs；归档 change 不改。
- 不受影响：模型 checkpoint `avg_30.pt`、阈值 `0.303 / 0.039`、ONNX 输入输出形状、posterior 语义、CTC beam/path/阈值过滤、Android 包名 `com.haibingtech.kws`。
