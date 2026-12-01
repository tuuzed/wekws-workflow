# Tasks

## 1. 采集与音频工具

- [x] 1.1 新增 `PcmUtils` 的单元测试，覆盖立体声解复用、奇数长度截断、单/双声道 WAV header 字段与 dataSize。
- [x] 1.2 实现 `PcmUtils.deinterleaveStereo()` 与 `PcmUtils.pcm16WavHeader()`，使 1.1 测试通过。
- [x] 1.3 `MainActivity` 改为一个立体声 `AudioRecord`，每块同时 `feed(0, L)` / `feed(1, R)`；验证：状态栏显示 stereo，日志出现 L/R 两路电平。

## 2. 回退与录音文件

- [x] 2.1 实现 stereo 不可用时的 mono CH0 回退（最小缓冲、初始化/启动失败、engine 通道不足、`force_mono`），状态与日志明确提示。
- [x] 2.2 WAV 保存改为立体声 2 声道交错、回退 1 声道，帧数按每声道计数；验证：拉取 WAV 后 `nchannels` 与模式一致。
- [x] 2.3 spinner 改为 Debug 通道选择器，`Debug` 按钮读取选中 channel；验证：录音中切换 spinner 不影响双路 feed。

## 3. 文档与契约

- [x] 3.1 更新 `docs/architecture/android_deployment_architecture.md` 与 `deploy/android/README.md` 的采集/线程模型/Debug 说明。
- [x] 3.2 OpenSpec delta spec 描述立体声双路同时检测与回退场景；`openspec validate --all --strict` 通过。

## 4. 验证

- [x] 4.1 `./gradlew :app:testDebugUnitTest` 全部通过。
- [x] 4.2 `bash scripts/05_deploy/build_apk.sh` 构建成功。
- [x] 4.3 真机验证：双路事件可同时出现，`force_mono` 回退只产生 CH0 事件，保存的 WAV 声道数正确。
- [x] 4.4 `git diff --stat` 确认未修改 `deploy/shared/`、JNI、assets、阈值或 checkpoint。
