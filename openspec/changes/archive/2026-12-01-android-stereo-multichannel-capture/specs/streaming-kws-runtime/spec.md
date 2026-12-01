# Spec Delta

## ADDED Requirements

### Requirement: Android demo 立体声双路同时采集与检测

Android demo SHALL 使用一个 16 kHz、16-bit 立体声 `AudioRecord` 同时采集内置麦克风左右声道，并在每个音频块内把 L 馈入 engine CH0、R 馈入 engine CH1；两路 MUST 各自使用 Native 已有的独立 frontend/cache/decoder/frame offset 同时检测。立体声采集不可用时，demo MUST 明确提示并回退到 mono CH0，MUST NOT 声称双路同时检测。

#### Scenario: 立体声双路同时喂入

- **WHEN** 设备支持立体声采集且用户开始录音
- **THEN** demo 每个读取块产生相同帧数的 L/R 数据，并同时调用 `feed(0, L)` 与 `feed(1, R)`，Native batch 可同时包含两个 channel

#### Scenario: 两路独立产生事件

- **WHEN** CH0 与 CH1 在同一时间段各自达到关键词阈值
- **THEN** 事件面板按各自的 `channel`、`keyword`、`score`、`start_ms`、`end_ms` 同时显示两条事件，不做跨通道仲裁

#### Scenario: 立体声不可用回退

- **WHEN** 立体声最小缓冲不可用、`AudioRecord` 初始化/启动失败，或 engine 少于 2 路
- **THEN** demo 明确显示 mono CH0 回退状态，只向 CH0 喂入音频，不产生 CH1 事件

#### Scenario: WAV 声道数与采集模式一致

- **WHEN** 用户在立体声模式或单声道回退模式下保存录音
- **THEN** WAV header 分别是 2 声道或 1 声道，帧数与实际采集帧数一致
