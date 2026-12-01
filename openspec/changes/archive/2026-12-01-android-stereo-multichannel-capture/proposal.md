# Proposal

## Why

Android demo 的界面标注为 `MULTI-CHANNEL`，Native/JNI 也支持多路独立 frontend/cache/decoder/offset，但 `MainActivity` 只创建一个单声道 `AudioRecord`，并把同一路音频喂给 spinner 选中的单个 engine channel。另一路始终没有音频，Native `DecodeOnce()` 的 batch 实际为 `N=1`，demo 无法验证真正的双路同时检测。

## What Changes

- `MainActivity` 改为创建一个 16 kHz、16-bit 立体声 `AudioRecord`，每个约 100 ms 的读取块把 L 馈入 engine CH0、R 馈入 CH1，两路同时 `feed`。
- 立体声不可用（`getMinBufferSize` 失败、`AudioRecord` 初始化/启动失败、engine 少于 2 路，或调试强制）时明确提示并回退到单声道 CH0，不冒充双路。
- 保存 WAV 的声道数与实际采集模式一致：立体声为 2 声道交错 WAV，单声道回退为 1 声道。
- 原 `channelSpinner` 改为 Debug 通道选择器，只决定 `Debug` 按钮读取哪一路 `frameDebug`，不再决定采集目标。
- 不修改 Native/JNI、`kws.onnx`、`config.json`、关键词阈值、score 公式或事件语义。

## Capabilities

### New Capabilities

- 无。

### Modified Capabilities

- `streaming-kws-runtime`：新增 Android demo 使用单个立体声 `AudioRecord` 同时采集并检测 CH0/CH1 的要求，并规定明确的单声道回退行为。

## Impact

- 代码：`deploy/android/app/src/main/java/com/haibingtech/kws/MainActivity.java`，新增 `PcmUtils.java` 与对应单元测试，`app/build.gradle` 增加测试依赖。
- 文档：更新 `docs/architecture/android_deployment_architecture.md` 与 `deploy/android/README.md` 中关于 Android 采集、线程模型和 Debug 按钮的说明。
- 配置：继续使用现有 `assets/kws.onnx` 与 `config.json`（`runtime.default_channels=2`），不修改阈值或部署资产。
- 验证：JUnit 覆盖解复用与 WAV header；`assembleDebug` 构建 APK；真机验证双路事件、WAV 声道数与 `force_mono` 回退。
