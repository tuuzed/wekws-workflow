# Design

## Context

端侧部署当前以根级 `android/` 和 `scripts/05_deploy/` 两个目录承载三类不同职责：Android 工程与 assets、Linux host CLI 与对齐工具、共享 C/C++ 引擎。共享源码目前以 `engine/` 单一目录堆放，Linux CLI 与 WAV IO 源码也混在 Android 工程的 cpp 目录下。Android 部署资产路径在导出脚本、WebUI 后端、对齐脚本和文档中重复硬编码。

约束：部署工作点固定为 `avg_30.pt` 与 `嗨小问=0.303`、`你好问问=0.039`；ONNX 直接输出 posterior；score 口径为 `sqrt(∏ token_prob)`；`wekws/` 是只读 submodule；当前环境无 Android SDK，无法真机编译 APK。

## Goals / Non-Goals

**Goals:**

- 让 `deploy/android`、`deploy/linux`、`deploy/shared` 成为端侧部署代码的唯一事实来源。
- 让共享 C/C++ 代码按职责分类，并让平台适配代码只出现在对应平台工程。
- 保持 `scripts/05_deploy/` 工作流入口可用，同时把实现下沉到平台工程。
- 保持模型资产、阈值、score、事件语义和 ONNX 契约字节级或行为级不变。
- 让构建产物、测试样本与生成物落在各自工程目录，便于忽略与清理。

**Non-Goals:**

- 不修改模型结构、checkpoint、导出参数、阈值、CTC beam/path 或 cooldown/reset 行为。
- 不迁移或改写 `openspec/changes/archive/` 中的历史记录。
- 不引入新的第三方依赖，不把 ORT Mobile 换成 `.ort` 或其他推理后端。
- 不在本变更中解决 Android 同播同收采集失真问题。
- 不保留根级 `android/` 兼容目录或符号链接。

## Decisions

### 1. 目录按“平台工程 + 共享库”拆分，而不是按文件类型拆分

根级 `android/` 迁移为 `deploy/android/`，host 对齐工程迁到 `deploy/linux/`，共用 C++ 引擎迁到 `deploy/shared/`。`scripts/05_deploy/` 只保留 wrapper 和报告生成器。

理由：平台工程拥有各自的构建系统、依赖和产物；共享库只拥有可复用源码。若继续保留根级 `android/`，会形成两个事实来源。备选方案是保留 `android/` 作为转发层，但这会增加路径维护成本并被否定。

### 2. 共享 C/C++ 按职责分类，并统一使用 `kws/` include 前缀

共享头文件与源文件分别位于：

```text
deploy/shared/include/kws/{util,runtime,decoder,frontend,engine}/
deploy/shared/src/kws/{util,runtime,decoder,frontend,engine}/
```

对应职责：

- `util/`：`json`
- `runtime/`：`runtime_config`
- `decoder/`：`ctc_beam_search`
- `frontend/`：`fft`、`fbank`、`feature_pipeline`
- `engine/`：`kws_engine`

所有内部 include 从 `engine/...` 改为 `kws/...`。`kws/` 前缀用于和只读上游 `wekws/` 区分。备选方案是保留 `engine/` 前缀以减少 diff，但这样无法表达职责分类，被否定。

### 3. 平台适配源码不进入共享库

Android 侧只保留 `deploy/android/app/src/main/cpp/jni/jni_bridge.cc`。Linux 侧把三个 CLI main 放在 `deploy/linux/src/cli/`，WAV 读取放在 `deploy/linux/src/io/`。Android CMake 显式列出共享源码与 JNI 源码，绝不编译 `wav_reader` 或 `*_cli.cc`。

理由：显式源码清单可以避免平台依赖 leaking，也便于静态检查。

### 4. 构建入口采用“稳定 wrapper + 平台实现”

`scripts/05_deploy/` 继续作为稳定入口层：`build_apk.sh` 与 `compare_scores.sh` 保留原名，Linux CLI 构建入口改名为 `build_linux_cli.sh`，均转发到平台实现；`deploy/android/build_apk.sh` 与 `deploy/linux/build.sh`、`deploy/linux/compare_scores.sh` 是实体。所有入口从 `scripts/common/env.sh` 获取路径、Python 和默认 checkpoint。旧 `build_android_host.sh` 不再保留兼容转发。

理由：既有文档和命令大多从 `scripts/05_deploy/` 出发，保留入口层可把破坏性限制在路径层面；但 host 工具已经归到 `deploy/linux/`，旧名 `build_android_host.sh` 会误导调用方，因此直接改名，不保留 alias。备选方案是全面改成 `deploy/**` 新命令，但会造成不必要的外部脚本破坏。

### 5. 部署资产唯一落点为 `deploy/android/app/src/main/assets/`

导出脚本、WebUI ONNX 后端、对齐脚本和文档都读取该路径。根 `.gitignore` 的 ONNX 例外改为 `!deploy/android/app/src/main/assets/kws.onnx`，原例外删除。迁移使用 `git mv`，不重新生成或替换模型文件。

理由：Android assets 是部署资产的实际交付位置；WebUI 和 host 对齐复用同一份资产可避免 posterior 分歧。

### 6. 测试样本归 Linux 工程

`ch0.wav`、`ch1.wav`、`ch_nihao.wav`、`stereo.wav` 迁到 `deploy/linux/tests/data/`，对齐中间输出迁到 `deploy/linux/tests/out/`。这些是 host 对齐 fixture，不属于 Android APK 资产。

### 7. 兼容性与历史记录处理

本次是路径级 breaking change：删除根级 `android/` 有效路径，但保留 `scripts/05_deploy/` 入口。所有当前 specs、README、AGENTS 和 docs 更新到新路径；`openspec/changes/archive/` 保持原样，残留旧路径检查允许 archive 命中。

### 8. Linux host CLI 采用标准选项解析

三个 host CLI 通过本地 header-only 解析器 `deploy/linux/src/cli/cli_options.h` 提供 `-h/--help`、长选项、短选项、统一用法错误码（1）和运行时错误码（2）；不引入第三方依赖。内部调用方（`compare_scores.sh`、`build.sh`、文档）改用命名选项，旧位置参数形式继续兼容，`--debug_json` 保留为 `--debug-json` 别名。构建产物采用更通用的连字符命令名 `kws-detect-cli`、`ctc-decoder-cli`、`fbank-dump-cli`；源码文件名仍沿用 C++ 下划线风格。

理由：这些 CLI 是部署对齐工具，标准帮助与命名选项能降低误用成本；连字符可执行文件名贴近常见 CLI 工具习惯，保留位置参数兼容可避免外部命令和归档记录被破坏。

## Risks / Trade-offs

- **旧路径命令失效** → 保留 `scripts/05_deploy/` wrapper，并在 README、AGENTS 和手册中给出新路径；proposal 中显式标记 **BREAKING**。
- **CMake/构建脚本遗漏共享源码** → 使用显式源码清单；Android 与 Linux 构建后都运行 host score 对齐，score 锚点不变。
- **include 前缀改错导致编译失败** → 统一替换为 `kws/...`，并增加 `grep '"engine/' deploy` 空结果检查。
- **Linux CLI 源码混入 Android** → Android 源码清单只包含 JNI 与 shared；增加 `grep wav_reader deploy/android` 空结果检查。
- **ONNX 被 gitignore 或模型被重导出** → 迁移前更新 `.gitignore` 例外并用 `git mv`；迁移后校验 `kws.onnx` sha256 与 `git check-ignore` 结果。
- **无 Android SDK 无法真机验证** → `build_apk.sh` 继续明确失败；只做 CMake 路径静态检查与 Linux host 验证，不声称 APK 已构建。
- **归档文档旧路径残留** → 限制检查范围，允许 `openspec/changes/archive/` 作为历史来源保留。

## Migration Plan

1. 创建本 OpenSpec change 并完成 proposal、delta specs、design、tasks。
2. 用 `git mv` 迁移目录，保持文件历史；同步根 `.gitignore` 与嵌套 `.gitignore`。
3. 重写 C/C++ include 路径与平台源码清单：shared 使用 `kws/` 前缀，Android 增加 shared include/source，Linux 增加 shared + `src` include/source。
4. 迁移并改写构建与对齐脚本：Android APK 构建、ORT Mobile 下载、Linux host 构建、score 对齐、报告生成。
5. 更新所有消费者的资产路径：导出脚本、WebUI ONNX 后端、对齐参考脚本、文档与 AGENTS。
6. 验收：host CLI 构建、两个 WAV 的三方 score 对齐、旧 include/旧路径检查、ONNX 入库状态检查、`openspec validate --all --strict`。
7. 回滚：本变更以文件移动和路径改写为主，可按提交整体 revert；部署资产通过 sha256 确认未被改写。

## Open Questions

无。关于是否保留根级 `android/` 兼容层，本设计已决定不保留；关于 include 前缀，已决定统一改为 `kws/...`。
