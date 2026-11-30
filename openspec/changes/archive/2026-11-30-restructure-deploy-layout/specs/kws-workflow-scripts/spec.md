# Spec Delta

## ADDED Requirements

### Requirement: 部署验证入口保持 wrapper 并转发到平台工程

`scripts/05_deploy/` SHALL 继续提供稳定部署入口；实体实现 MUST 位于 `deploy/android/` 与 `deploy/linux/`，入口 MUST 从 `scripts/common/env.sh` 获取路径、Python 与默认 checkpoint。

#### Scenario: APK 构建入口转发

- **WHEN** 调用 `scripts/05_deploy/build_apk.sh`
- **THEN** 入口加载统一环境、检查 Android SDK，并调用 `deploy/android/build_apk.sh`，参数原样透传

#### Scenario: Linux CLI 构建入口转发

- **WHEN** 调用 `scripts/05_deploy/build_linux_cli.sh`
- **THEN** 入口加载统一环境并调用 `deploy/linux/build.sh`，生成的 host 二进制位于 `deploy/linux/build/`，且旧 `build_android_host.sh` 不再提供兼容转发

#### Scenario: score 对齐入口转发

- **WHEN** 调用 `scripts/05_deploy/compare_scores.sh`
- **THEN** 入口加载统一环境并调用 `deploy/linux/compare_scores.sh`，默认 checkpoint 为 `$DEPLOY_CHECKPOINT`，默认 WAV 为 `deploy/linux/tests/data/ch0.wav`

#### Scenario: 对齐报告使用新测试样本路径

- **WHEN** 调用 `scripts/05_deploy/generate_alignment_report.py`
- **THEN** 报告生成器读取 `deploy/linux/tests/data/ch0.wav` 与 `deploy/linux/tests/data/ch_nihao.wav`
