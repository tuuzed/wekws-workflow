# Design

## Decision

**1. 使用一个立体声 `AudioRecord`，而不是多个 `AudioRecord`**

一个 16 kHz/16-bit `CHANNEL_IN_STEREO` 流给出严格同采样时钟的 L/R 交错 PCM，解码边界清晰，也不需要处理多个录音器之间的启动顺序、时钟漂移和并发采集限制。代价是两路来自同一麦克风阵列；设备把单麦复制到双声道时，App 无法据此伪造独立声源，只能通过 L/R 电平日志和文档说明暴露。

**2. L -> CH0，R -> CH1，解复用放在 Java 采集层**

Native/JNI 的 `feed(channel, monoPcm, ...)` 已经是稳定的多路接口，不需要改共享 C++。Java 侧每个读取块把交错 PCM 拆成两个 `short[]`，同一块内连续调用 `feed(0, left)` 与 `feed(1, right)`，保持两路帧数和时间对齐。Native 每路仍使用独立的 `FeaturePipeline`、`cache`、`CtcBeamSearch` 和 `frame_offset`，由现有 `DecodeOnce()` 组成 `[N,T,40]` batch。

**3. 立体声不可用时明确回退 mono CH0**

回退条件包括 stereo `getMinBufferSize <= 0`、`AudioRecord` state/启动失败、engine 通道数小于 2，以及调试 intent extra `force_mono`。回退时释放失败的 recorder，创建单声道 recorder，只 feed CH0，并在状态栏与日志中写明原因。这样设备不支持双路时仍可使用 demo，但用户不会误以为 CH1 有音频。

**4. WAV 与实际采集模式一致**

立体声模式保存 2 声道交错 WAV（`L,R,L,R...`），单声道回退保存 1 声道 WAV。统一以“每声道帧数”记账：`dataSize = frames * channels * 2`。2 声道 WAV 可直接交给现有 host CLI 以 `--channels 2` 回放，复用 `deploy/linux/tests/data/stereo.wav` 的多路验证路径。

**5. spinner 只用于 Debug 通道**

采集目标固定为 CH0/CH1 两路，spinner 不再影响录音。把它重命名为 `debugChannelSpinner`，标签显示 `Debug CH 0/1`，`Debug` 按钮仍读取选中 channel 的 `frameDebug`。这消除了原来“运行中切换 spinner 但采集目标不跟随”的不一致。

## Non-Goals

- 不实现多个独立 `AudioRecord` 或不同 `AudioSource` 的并发采集。
- 不实现外部 USB/多通道声卡的 N 通道输入。
- 不修改 Native 线程模型、ORT Session 数量、batch 策略或事件/阈值语义。
- 不修改 `kws.onnx`、`config.json`、关键词阈值或 checkpoint。
