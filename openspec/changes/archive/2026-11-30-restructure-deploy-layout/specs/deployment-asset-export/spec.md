# Spec Delta

## MODIFIED Requirements

### Requirement: 部署导出固定使用 avg_30.pt

Android 部署资产 SHALL 默认由 `work/exp/hi_xiaowen/ds_tcn_ctc/avg_30.pt` 导出，并允许通过 `--checkpoint` 显式覆盖；后续新 checkpoint MUST 不自动替换部署资产。

#### Scenario: 默认导出部署资产

- **WHEN** 未指定 checkpoint 时执行 Android 导出
- **THEN** 导出使用 `avg_30.pt`，并写入 `deploy/android/app/src/main/assets/` 中的全部部署资产

#### Scenario: 显式覆盖 checkpoint

- **WHEN** 导出时传入 `--checkpoint`
- **THEN** 显式路径覆盖默认部署 checkpoint，且默认资产不会被隐式改写

#### Scenario: 新 checkpoint 不自动替换部署资产

- **WHEN** 训练产出比 `avg_30.pt` 更新的 checkpoint
- **THEN** Android 部署资产仍由 `avg_30.pt` 导出，除非显式指定新 checkpoint 并重新执行完整导出与对齐流程

## ADDED Requirements

### Requirement: 部署资产引用使用唯一路径

Android 导出、WebUI ONNX 后端和部署对齐入口 SHALL 使用 `deploy/android/app/src/main/assets/` 作为唯一部署资产路径，根级 `android/app/src/main/assets/` MUST 不再作为事实来源。

#### Scenario: 导出与消费同一组资产

- **WHEN** 执行 Android 导出后启动 WebUI 或部署对齐
- **THEN** 三者读写同一路径下的 `kws.onnx`、`config.json`、`keywords.txt` 与 `id_to_token.json`

#### Scenario: 旧路径不再被引用

- **WHEN** 检查当前脚本、文档与运行时配置中的部署资产路径
- **THEN** 除归档 change 外不存在指向根级 `android/app/src/main/assets/` 的有效引用
