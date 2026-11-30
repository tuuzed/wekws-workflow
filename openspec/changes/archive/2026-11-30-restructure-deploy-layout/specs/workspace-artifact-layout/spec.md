# Spec Delta

## ADDED Requirements

### Requirement: 端侧部署代码按平台与共享职责分层

端侧部署源码 SHALL 位于 `deploy/` 下的 `android`、`linux`、`shared` 三个目录；共享 C/C++ 代码 MUST 按职责分类，并以 `kws/` 作为头文件 include 前缀。

#### Scenario: 平台工程边界清晰

- **WHEN** 检查端侧部署源码目录
- **THEN** `deploy/android/` 只包含 Android 工程与 JNI，`deploy/linux/` 只包含 host CLI 与 IO，`deploy/shared/` 只包含共享引擎，且根级 `android/` 不存在

#### Scenario: 共享 C/C++ 按类别组织

- **WHEN** 定位共享 C/C++ 头文件或源文件
- **THEN** 它们分别位于 `deploy/shared/include/kws/` 与 `deploy/shared/src/kws/` 下的 `util/`、`runtime/`、`decoder/`、`frontend/`、`engine/` 类别目录，并使用 `kws/...` include 路径

### Requirement: 端侧构建生成物归属各自工程

端侧构建与对齐生成物 SHALL 写入对应的 `deploy/` 工程目录，MUST NOT 写回根级 `android/` 或只读上游 `wekws/`。

#### Scenario: Android 构建产物落点

- **WHEN** 下载 ORT Mobile 并构建 APK
- **THEN** headers 与 libs 位于 `deploy/android/third_party/onnxruntime/`，Gradle 输出位于 `deploy/android/app/build/`

#### Scenario: Linux 构建与对齐产物落点

- **WHEN** 构建 host CLI 并执行对齐
- **THEN** 二进制位于 `deploy/linux/build/`，Python/ONNX 中间输出位于 `deploy/linux/tests/out/`，测试 WAV 位于 `deploy/linux/tests/data/`

#### Scenario: 部署模型唯一入库路径

- **WHEN** 检查版本库中的部署 ONNX 模型
- **THEN** 只有 `deploy/android/app/src/main/assets/kws.onnx` 被显式跟踪，根级 `android/app/src/main/assets/kws.onnx` 不再作为入库路径
