# 当前脚本工作流指导手册

> 适用范围：外层仓库 `/workspace/wekws-workflow` 的当前 `scripts/` 工作流。
> 上游 `wekws/` 是 pin 在固定 commit 的只读 submodule；所有推荐命令都从仓库根目录执行，且不修改上游 recipe。
> 关联专题：[完整训练手册（Conda 环境）](<wekws + MobvoiHotwords 完整训练手册（Conda 环境）.md>)、[FRR/FAR 评测操作手册](../evaluation/avg30_frr_far_evaluation.md)、[FRR/FAR 评测结果](../evaluation/avg30_frr_far_report.md)。

## 0. 事实优先级与固定约束

本手册按以下优先级取事实：

1. **`scripts/` 源码与 `scripts/common/env.sh`**：命令、参数、默认值和路径的最终依据。
2. **部署资产与评测报告**：`deploy/android/app/src/main/assets/`、`work/eval/avg_30_pt/` 和 `docs/evaluation/avg30_frr_far_report.md`。
3. **历史手册与上游 stage**：仅作追溯；上游 `run_ctc.sh` stage、`15.pt` 联调资产、历史阈值 `0.297 / 0.000`、历史 FAR/FRR `0.175212 / 3.31%` 都不是当前推荐配置。

固定工作点：

| 项目 | 当前值 |
| :--- | :--- |
| 部署 checkpoint | `work/exp/hi_xiaowen/ds_tcn_ctc/avg_30.pt`（`$DEPLOY_CHECKPOINT`） |
| 初始微调 base checkpoint | `work/downloads/mobvoi_kws_transcription/23.pt`（`$BASE_CHECKPOINT`） |
| 部署阈值 | `嗨小问=0.303`、`你好问问=0.039` |
| 阈值归属 | 每个关键词独立写入 `keywords[].trigger_threshold`；runtime config 不含全局 `ctc.trigger_threshold` |
| Android 模型 | `deploy/android/app/src/main/assets/kws.onnx`，直接加载，不转 `.ort`（历史 ORT Mobile 方案已废弃） |
| 输出语义 | posterior，Native 侧不再做第二次 softmax |
| score | `ctc_prefix_beam_search` 的 `sqrt(∏ token_prob)` |
| 调试字段 | `token_probs` / `frame_topk` 仅用于调试，不改变 score、阈值、检测结果或 score 文件格式 |

命令以当前脚本实际参数为准；旧式输出目录参数、旧 recipe 相对路径和上游 stage 编号都不作为推荐命令。

---

## 1. 当前工作流总览

| 阶段 | 外层入口 | 主要产物 |
| :--- | :--- | :--- |
| 环境 | `scripts/common/env.sh`、`scripts/common/check_deps.sh` | 统一路径、Python、pycache、版本检查 |
| 下载 | `scripts/01_data/download_mobvoi.sh`、`download_mobvoi_transcription.sh`、`download_pretrained.sh` | `work/downloads/` |
| 数据 | `scripts/01_data/prepare_dict.sh`、`prepare_mobvoi.sh`、`regenerate_data_lists.sh` | `work/dict/hi_xiaowen/`、`work/data/hi_xiaowen/` |
| 训练 | `scripts/02_train/train_ctc.sh` | `work/exp/hi_xiaowen/ds_tcn_ctc/` |
| 续训 | `scripts/02_train/resume_ctc.sh --checkpoint <file>` | `work/exp/hi_xiaowen/ds_tcn_ctc_resume/` |
| 评估 | `scripts/04_eval/eval_ctc.sh` | `work/eval/avg_30_pt/`、`docs/evaluation/avg30_frr_far_report.md` |
| 通用导出 | `scripts/03_export/export_onnx.sh`、`export_jit.sh` | `work/exports/hi_xiaowen/` |
| Android 导出 | `scripts/03_export/export_android_onnx.py` | `deploy/android/app/src/main/assets/` |
| 推理 | `scripts/04_eval/infer_cli.py`、`infer_webui.py` | score/detail 输出、WebUI 调试 |
| 部署验证 | `scripts/05_deploy/build_linux_cli.sh`、`compare_scores.sh`、`build_apk.sh` | Linux CLI 构建、三方 score 对齐、APK |

`scripts/common/env.sh` 关键变量：

| 变量 | 含义 / 默认值 |
| :--- | :--- |
| `WORKSPACE_ROOT` | `/workspace/wekws-workflow` |
| `WEKWS_ROOT` | `$WORKSPACE_ROOT/wekws` |
| `WORK` | `$WORKSPACE_ROOT/work` |
| `CONFIG_DIR` | `$WORKSPACE_ROOT/config/hi_xiaowen` |
| `MOBVOI_DIR` | `$WORK/downloads/mobvoi` |
| `MOBVOI_TRANSCRIPTION_DIR` | `$WORK/downloads/mobvoi_kws_transcription` |
| `PRETRAINED_DIR` | `$WORK/downloads/pretrained` |
| `EXAMPLE_DATA` | `$WORK/data/hi_xiaowen` |
| `EXAMPLE_DICT` | `$WORK/dict/hi_xiaowen` |
| `EXAMPLE_EXP` | `$WORK/exp/hi_xiaowen/ds_tcn_ctc` |
| `EXAMPLE_TB` | `$WORK/tensorboard/hi_xiaowen/ds_tcn_ctc` |
| `EXPORT_DIR` | `$WORK/exports/hi_xiaowen` |
| `RESULT_DIR` | `$WORK/eval/avg_30_pt` |
| `BASE_CHECKPOINT` | `$MOBVOI_TRANSCRIPTION_DIR/23.pt` |
| `DEPLOY_CHECKPOINT` | `$EXAMPLE_EXP/avg_30.pt` |
| `KEYWORD_THRESHOLDS` | `嗨小问=0.303,你好问问=0.039` |
| `PYTHON_BIN` | `/root/miniconda/envs/wekws/bin/python` |
| `TORCHRUN_BIN` | `/root/miniconda/envs/wekws/bin/torchrun` |
| `SCORE_BATCH_SIZE` | `32` |

---

## 2. 环境与数据

### 2.1 环境检查

```bash
cd /workspace/wekws-workflow
source scripts/common/env.sh
bash scripts/common/check_deps.sh
```

`check_deps.sh` 检查 `torch` / `torchaudio` 为 2.5.1、`torchaudio.info` 可用，并要求 `sox` 来自 conda-forge。`env.sh` 同时设置 `PYTHONPATH`、`PYTHONIOENCODING=UTF-8`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，并把 bytecode 缓存指向 `work/pycache`，避免在只读上游目录生成缓存。

详细 Conda/显存/负样本背景见[完整训练手册](<wekws + MobvoiHotwords 完整训练手册（Conda 环境）.md>)。

### 2.2 下载

```bash
source scripts/common/env.sh
bash scripts/01_data/download_mobvoi.sh
bash scripts/01_data/download_mobvoi_transcription.sh
```

- `download_mobvoi.sh` 下载并解压 MobvoiHotwords 到 `$MOBVOI_DIR`。
- `download_mobvoi_transcription.sh` 克隆完整 `mobvoi_kws_transcription` 到 `$MOBVOI_TRANSCRIPTION_DIR`，保留其 `.git`，并校验 `23.pt` / `tokens.txt`。
- 两个脚本都是幂等的：目标存在时跳过，不把下载物放回 `wekws/examples/hi_xiaowen/s0/`。

预置的完整训练产物归档通过单独脚本获取（归档不进 Git，规避平台的 100MB LFS 单文件限制）：

默认地址写在 `config/pretrained/ds_tcn_ctc.env`，指向 ModelScope 的 `ds_tcn_ctc.tar.gz`；需要换源时用 `--url` 覆盖：

```bash
source scripts/common/env.sh
bash scripts/01_data/download_pretrained.sh
bash scripts/01_data/download_pretrained.sh --download-only   # 只下载校验，不解包
```

- 归档落在 `$PRETRAINED_DIR`（`work/downloads/pretrained/`），下载前后校验 sha256；校验值和默认 URL 都在 `config/pretrained/ds_tcn_ctc.env`。
- 校验通过后解包到暂存目录，再核对 epoch 链 `0..79` 与 `avg_30.pt` 哈希，最后以**不覆盖**方式落入 `work/exp/hi_xiaowen/ds_tcn_ctc/` 和 `work/eval/avg_30_pt/`；已有同名文件不同时会报错并提示用 `--force`，不会静默改写部署 checkpoint。
- 脚本只写 `work/`，不写只读的 `wekws/`；重复执行是安全的。

### 2.3 数据准备

推荐顺序是先生成字典，再准备数据，最后重写数据清单：

```bash
source scripts/common/env.sh
bash scripts/01_data/prepare_dict.sh
bash scripts/01_data/prepare_mobvoi.sh
bash scripts/01_data/regenerate_data_lists.sh
```

- `prepare_dict.sh` 从 `tokens.txt` 生成 `work/dict/hi_xiaowen/dict.txt` 与 `words.txt`，并校验关键字 token id。
- `prepare_mobvoi.sh` 生成 train/dev/test 的 `wav.scp`、`text`、`wav.dur`、`data.list` 和 `train/global_cmvn`；输入/输出均为绝对路径，产物在 `work/`。
- `regenerate_data_lists.sh` 强制把 wav 路径重写到 `$EXAMPLE_DATA`，逐条检查文件存在，并拒绝残留旧上游路径。

---

## 3. 训练与续训

### 3.1 初始训练

```bash
cd /workspace/wekws-workflow
source scripts/common/env.sh
bash scripts/02_train/train_ctc.sh --gpus 0
```

默认行为：

- config：`config/hi_xiaowen/ds_tcn_ctc.yaml`，外层副本包含 `batch_size: 64` 和 `num_keywords: 2599`。
- checkpoint：`$BASE_CHECKPOINT`，即 `work/downloads/mobvoi_kws_transcription/23.pt`。
- dict：`$EXAMPLE_DICT`，显式传入，不依赖 cwd。
- 数据：`$EXAMPLE_DATA/train/data.list`、`$EXAMPLE_DATA/dev/data.list`。
- 产物：`model_dir=$EXAMPLE_EXP`、`tensorboard_dir=$EXAMPLE_TB`。
- worker 数默认 8；可选 `--num_workers`。

显式覆盖 base checkpoint：

```bash
bash scripts/02_train/train_ctc.sh --gpus 0 --checkpoint "$BASE_CHECKPOINT"
```

不要把 `init.pt` 用于正常微调或续训：它是 `train.py:215-217` 在 `start_epoch==0` 时保存的训练前初始化权重，不是训练产物；同名 `init.yaml` 为空会让 epoch 从 0 重新计数，续训入口也会直接拒绝它。

### 3.2 续训

```bash
source scripts/common/env.sh
bash scripts/02_train/resume_ctc.sh \
  --checkpoint "$EXAMPLE_EXP/avg_30.pt" \
  --gpus 0
```

- `--checkpoint` 必填，且拒绝 `init.pt`。
- 使用 `config/hi_xiaowen/ds_tcn_ctc_resume.yaml`（`lr: 0.0005`），不修改基础配置。
- 默认写入 `work/exp/hi_xiaowen/ds_tcn_ctc_resume/`，与原始训练目录分离。
- 上游 `train.py` 只加载 `state_dict`，不恢复优化器和调度器；`epoch` / `lr` / `cv_loss` 来自 checkpoint 的**同名 `.yaml`**。`avg_30.pt` 没有同名 yaml，因此从 `Epoch 0`、lr `0.0005` 开始，日志再次出现 `Epoch 0` 是正常行为；带同名 yaml 的 checkpoint 则不一定从 0 开始。
- 学习率只在 yaml 中，不通过不存在的训练参数传入；若 checkpoint 有同名 yaml，其 `lr` 会覆盖 resume config 的 `lr`（`train.py:181-182`）。

### 3.3 从预置归档 checkpoint 续训

`download_pretrained.sh` 取回的归档（见 §2.2）可以直接作为续训起点。推荐先用脚本恢复产物，再从 `$EXAMPLE_EXP` 取权重，避免把下载暂存目录当成长期来源：

```bash
source scripts/common/env.sh

# 先恢复预置产物；默认地址已写入 config/pretrained/ds_tcn_ctc.env
bash scripts/01_data/download_pretrained.sh

# 前置：数据准备和字典必须先就绪（见 §2.3）
bash scripts/01_data/download_mobvoi.sh
bash scripts/01_data/prepare_dict.sh
bash scripts/01_data/prepare_mobvoi.sh
bash scripts/01_data/regenerate_data_lists.sh

# 先预览命令，不启动训练
DRY_RUN=1 bash scripts/02_train/resume_ctc.sh \
  --checkpoint "$EXAMPLE_EXP/avg_30.pt" --gpus 0

# 实际执行
bash scripts/02_train/resume_ctc.sh \
  --checkpoint "$EXAMPLE_EXP/avg_30.pt" --gpus 0
```

归档内可选 checkpoint 的差别：

| 文件 | 同名 `.yaml` | 交给 `resume_ctc.sh` 的结果 |
| :--- | :--- | :--- |
| `avg_30.pt` | 无 | `start_epoch=0`、lr `0.0005`；推荐 |
| `final.pt` | 无（它是指向 `79.pt` 的软链接） | 同 `avg_30.pt`，但权重是最后一个 epoch |
| `79.pt` | `epoch: 79`、`lr: 1.0e-06` | `start_epoch=80`；现有 resume config 的 `max_epoch: 80` 会使训练循环不执行 |
| `init.pt` | `{}` | 脚本直接拒绝 |

若要从 `79.pt` 之后真正继续，不能直接用现有 resume config：需要用 `--config` 传一份把 `max_epoch` 提到大于 80 的新配置；同时同名 yaml 的 `lr: 1.0e-06` 会覆盖配置里的 lr，可行做法是把 `79.pt` 复制成新文件名并配套同名 yaml（例如 `epoch: 79`、`lr: 0.0005`），再用新文件作为 `--checkpoint`。优化器和调度器状态仍不会恢复。完整 N=3 操作见 §3.4。

不要把 `train_ctc.sh` 的 `--checkpoint` 指向这些归档：它默认写入 `$EXAMPLE_EXP` 并使用 lr `0.001` 的基础配置，会覆盖部署产物。

### 3.4 从 `79.pt` 续训 3 个 epoch 并重新取 avg 30

场景：在 `79.pt` 的基础上继续训练 3 个 epoch，再把旧 `0..79` 与新增 `80..82` 一起按 `cv_loss` 选 30 个 epoch 平均。沿用 `79.yaml` 的 `lr: 1.0e-06`，不修改归档元数据。

1. 复制 `config/hi_xiaowen/ds_tcn_ctc_resume.yaml` 为 `config/hi_xiaowen/ds_tcn_ctc_extend79.yaml`，只把 `training_config.max_epoch` 改为 `82`（79 + 3）。`optim_conf.lr` 无需调整：训练时 `79.yaml` 的 `lr` 会覆盖配置值。

2. 续训必须走 `resume_ctc.sh`，并写入独立目录：

```bash
source scripts/common/env.sh

# 先预览
DRY_RUN=1 bash scripts/02_train/resume_ctc.sh \
  --config config/hi_xiaowen/ds_tcn_ctc_extend79.yaml \
  --checkpoint "$EXAMPLE_EXP/79.pt" \
  --model_dir "$WORK/exp/hi_xiaowen/ds_tcn_ctc_extend79" \
  --tensorboard_dir "$WORK/tensorboard/hi_xiaowen/ds_tcn_ctc_extend79" \
  --gpus 0

# 实际执行
bash scripts/02_train/resume_ctc.sh \
  --config config/hi_xiaowen/ds_tcn_ctc_extend79.yaml \
  --checkpoint "$EXAMPLE_EXP/79.pt" \
  --model_dir "$WORK/exp/hi_xiaowen/ds_tcn_ctc_extend79" \
  --tensorboard_dir "$WORK/tensorboard/hi_xiaowen/ds_tcn_ctc_extend79" \
  --gpus 0
```

- 日志应从 `Epoch 80` 开始、`Epoch 82` 结束；新目录生成 `80.pt/80.yaml`、`81.pt/81.yaml`、`82.pt/82.yaml`，`final.pt -> 82.pt`。
- 不要用 `train_ctc.sh` 指向 `79.pt`：它默认写 `$EXAMPLE_EXP`，并使用 lr `0.001` 的基础配置。
- 若要把 lr 改成 `0.0005`，不要修改 `$EXAMPLE_EXP/79.yaml`：复制 `79.pt`/`79.yaml` 到独立目录，只改副本中的 `lr`，再用副本作为 `--checkpoint`。

3. 重新取 avg 30（旧 `0..79` + 新 `80..82` 一起参与；用符号链接 staging，不动原训练目录）：

```bash
source scripts/common/env.sh
NEW="$WORK/exp/hi_xiaowen/ds_tcn_ctc_extend79"
AVG_SRC="$WORK/exp/hi_xiaowen/avg_src_extend79"
mkdir -p "$AVG_SRC"

# 旧 0..79
ln -s "$EXAMPLE_EXP"/[0-9]*.pt  "$EXAMPLE_EXP"/[0-9]*.yaml  "$AVG_SRC"/

# 新增 80..82
ln -s "$NEW"/8[0-2].pt "$NEW"/8[0-2].yaml "$AVG_SRC"/

"$PYTHON_BIN" -m wekws.bin.average_model \
  --src_path "$AVG_SRC" \
  --num 30 \
  --val_best \
  --dst_model "$NEW/avg_30.pt"
```

- staging 中共 83 对 `.pt/.yaml`；`--val_best` 按 `cv_loss` 选最低 30 个。`init.yaml` 被 glob `[!config]*.yaml` 排除，不参与选择。
- 必须核对打印的 `selected epochs`；`80..82` 是否入选取决于它们的 `cv_loss`，不是必然。
- 旧 `$EXAMPLE_EXP/avg_30.pt` 与 `$DEPLOY_CHECKPOINT` 均不改变，部署不会自动切换到新模型；新文件在 `$NEW/avg_30.pt`。

4. 评估与上线前检查：

```bash
RESULT_DIR="$WORK/eval/avg_30_extend79" bash scripts/04_eval/eval_ctc.sh \
  --checkpoint "$WORK/exp/hi_xiaowen/ds_tcn_ctc_extend79/avg_30.pt" \
  --result_dir "$WORK/eval/avg_30_extend79"
```

- `eval_ctc.sh` 会固定重写 `docs/evaluation/avg30_frr_far_report.md`，且报告里的 `0.303 / 0.039` 是旧工作点硬编码；新 checkpoint 必须重新按 `FAR ≤ 0.2/h` 选阈值，不能直接沿用。
- 若要上线，导出 Android 时显式传 `--checkpoint "$NEW/avg_30.pt"` 和新阈值（导出脚本默认 checkpoint 固定为旧 `$DEPLOY_CHECKPOINT`）；先备份 `deploy/android/app/src/main/assets/`，再跑 ONNX/Native 对齐验证。

---

## 4. FRR/FAR 评估

完整参数和原理解释见[FRR/FAR 评测操作手册](../evaluation/avg30_frr_far_evaluation.md)；当前结果见[FRR/FAR 评测结果](../evaluation/avg30_frr_far_report.md)。

### 4.1 一键评估

```bash
cd /workspace/wekws-workflow
source scripts/common/env.sh
bash scripts/04_eval/eval_ctc.sh --checkpoint "$DEPLOY_CHECKPOINT" --result_dir "$RESULT_DIR"
```

脚本完成：

1. checkpoint 缺失时按可用 checkpoint/yaml 数生成 `avg_N.pt` 或回退 `final.pt`；不会静默切换到更新 epoch。
2. 派生 `$RESULT_DIR/config.yaml`，把 CMVN 写成 `work/data/hi_xiaowen/train/global_cmvn` 绝对路径。
3. 调用 `score_ctc.py` 生成 `$RESULT_DIR/score.txt`，关键词使用 ASCII escape：`\u55e8\u5c0f\u95ee,\u4f60\u597d\u95ee\u95ee`。
4. 调用 `compute_det_ctc.py`：阈值步长 `--step 0.001`、`--window_shift 50`，生成 stats 与 `det.png`。
5. 写出基础报告 `docs/evaluation/avg30_frr_far_report.md`；正式报告还应补齐 selected epochs、test wav 数、负样本总时长与 `det.png` 路径。

产物格式：

```text
$RESULT_DIR/score.txt
$RESULT_DIR/stats/stats.嗨_小_问.txt
$RESULT_DIR/stats/stats.你_好_问_问.txt
$RESULT_DIR/stats/det.png
```

`score.txt` 每行只保留 3 位小数：

```text
<key> detected <关键词> <score>
<key> rejected
```

stats 每行三列为 `threshold`、`false_alarm_per_hour`、`FRR`。因此阈值步长使用 `0.001`，更细没有意义。

### 4.2 逐关键词选点

```bash
source scripts/common/env.sh
awk '$2 <= 0.2 {print; exit}' "$RESULT_DIR/stats/stats.嗨_小_问.txt"
awk '$2 <= 0.2 {print; exit}' "$RESULT_DIR/stats/stats.你_好_问_问.txt"
```

三类阈值必须分清：

| 类型 | 嗨小问 | 你好问问 | 用途 |
| :--- | ---: | ---: | :--- |
| 当前复算理论最低点 | `0.293` | `0.038` | 当前 `score.txt` 按 `awk '$2 <= 0.2 {print; exit}'` 复算得到 |
| 历史理论点（仅追溯） | `0.297` | `0.000` | 早期评测记录，不作为当前选点依据 |
| 部署工作点 | `0.303` | `0.039` | 留 FAR 余量，Android runtime 实际使用 |

部署点当前 stats 对应值：

| 关键词 | 阈值 | FAR（次/小时） | FRR |
| :--- | ---: | ---: | ---: |
| 嗨小问 | `0.303` | `0.174880` | `4.0598%` |
| 你好问问 | `0.039` | `0.189813` | `3.2986%` |

报告模板：

| 模型 | 关键词 | FAR 目标（次/小时） | 阈值 | FRR |
| :--- | :--- | ---: | ---: | ---: |
| avg_30.pt | 嗨小问 | 0.2 | 0.303 | 4.0598% |
| avg_30.pt | 你好问问 | 0.2 | 0.039 | 3.2986% |

---

## 5. 模型导出

### 5.1 通用 ONNX / JIT

```bash
cd /workspace/wekws-workflow
source scripts/common/env.sh
bash scripts/03_export/export_onnx.sh
bash scripts/03_export/export_jit.sh
```

- ONNX 入口使用 `--onnx_model`，默认输出 `$EXPORT_DIR/avg_30.onnx`。
- JIT 入口使用 `--jit_model`，默认输出 `$EXPORT_DIR/avg_30.zip`。
- 两者都先派生带绝对 CMVN 路径的 `$EXPORT_DIR/config_abs_cmvn.yaml`。
- 默认 checkpoint 为 `$DEPLOY_CHECKPOINT`；更新 epoch 不会自动替换通用导出产物。

### 5.2 Android 部署资产

```bash
cd /workspace/wekws-workflow
source scripts/common/env.sh
$PYTHON_BIN scripts/03_export/export_android_onnx.py \
  --keyword_thresholds '嗨小问=0.303,你好问问=0.039'
```

固定输出：

```text
deploy/android/app/src/main/assets/kws.onnx
deploy/android/app/src/main/assets/config.json
deploy/android/app/src/main/assets/keywords.txt
deploy/android/app/src/main/assets/id_to_token.json
```

要求与校验：

- checkpoint 默认固定 `$DEPLOY_CHECKPOINT`，显式 `--checkpoint` 才会覆盖。
- `--keyword_thresholds` 必填；缺少任一关键词或传入未知关键词都会失败。
- 关键词 token 映射：`嗨小问` 为 `[1302,1462,2494]`，`你好问问` 为 `[1027,1401,2494,2494]`。
- 旧路径 `deploy/android/export/export_ctc_onnx.py` 仅保留兼容 wrapper，不作为推荐入口。

### 5.3 Android Runtime 契约

| 项目 | 契约 |
| :--- | :--- |
| 模型加载 | Native 直接加载 `kws.onnx`，不转 `.ort`，不做 ORT Mobile 格式转换 |
| 输入 | `[N,T,40]` 特征与 `[N,256,105]` cache，batch/帧数动态 |
| 输出 | posterior `[N,T,2599]` 与 cache `[N,256,105]` |
| 后处理 | posterior 直接参与 CTC prefix beam search，不再 softmax |
| 搜索参数 | beam 3 / path 20 / token `prob > 0.05` / `abs_tol=1e-6` |
| score | `sqrt(∏ token_prob)`，与 `score_ctc.py` 一致 |
| 阈值 | per-keyword `trigger_threshold`；同一 channel 可同时上报多个关键词，Engine 不仲裁 |
| 事件语义 | `currentEvents()` 保存当前 beam 中最近一次命中的事件，不是历史最高分 |
| Android Events 面板 | 展示 `currentEvents()` 完整字段：`channel`、`keyword`、`score`、`start_ms`、`end_ms`，并逐行列出 `token_probs` 的 `token`、`token_id`、`frame`、`prob`；不展示阈值或 cooldown 字段 |
| 调试字段 | `token_probs` / `frame_topk` 只用于观察概率与逐帧 top-k，不参与 score、阈值、检测结果或 `score_file` 格式 |

---

## 6. 推理

CLI 与 WebUI 都复用 `scripts/04_eval/infer_core.py` 中的 `KwsEngine`，根目录 `infer_cli.py` / `infer_webui.py` / `infer_core.py` 只是兼容 wrapper。

### 6.1 CLI

```bash
source scripts/common/env.sh
$PYTHON_BIN scripts/04_eval/infer_cli.py \
  --wav deploy/linux/tests/data/ch0.wav \
  --checkpoint "$DEPLOY_CHECKPOINT" \
  --detail_file work/eval/cli/ch0.detail.jsonl \
  --dump_frame_topk \
  --score_file work/eval/cli/score.txt
```

- 单文件用 `--wav`，批量用 `--data_list`，二者互斥且必选其一。
- `--checkpoint` 默认为 `auto`（最新 epoch）；部署验证必须显式传 `$DEPLOY_CHECKPOINT` 或 `avg_30.pt`。
- 正确参数是 `--detail_file`，不是 `--detail`。
- `--dump_frame_topk` 必须与 `--detail_file` 同时使用；token 概率和逐帧 top-k 只用于调试。
- `score_file` 沿用 `<key> detected <keyword> <score.3f>` / `<key> rejected` 格式。

批量示例：

```bash
$PYTHON_BIN scripts/04_eval/infer_cli.py \
  --data_list "$EXAMPLE_DATA/test/data.list" \
  --checkpoint "$DEPLOY_CHECKPOINT" \
  --score_file work/eval/cli/test.score.txt
```

### 6.2 WebUI

```bash
source scripts/common/env.sh
$PYTHON_BIN scripts/04_eval/infer_webui.py --checkpoint avg_30.pt --port 7860
```

浏览器访问 `http://127.0.0.1:7860`。也可用根目录兼容 wrapper：`$PYTHON_BIN infer_webui.py --checkpoint avg_30.pt --port 7860`。麦克风权限：浏览器首次使用麦克风会弹出授权提示，需允许；服务绑定 `127.0.0.1`，通过 `http://` 访问即可（非 HTTPS 域名下浏览器会禁用麦克风）。

页面顶部是全局「推理后端（全局）」选择器，下方按上下分区展示：

| 分区 | 输入 | 说明 |
|---|---|---|
| `上传检测` | 上传音频或点击麦克风录音 | 左侧上传/录音，录完点「开始检测」，右侧显示结果；运行日志在默认折叠的「运行日志」里。默认 ONNX 后端会隐藏 PyTorch 专用设置，切到 PyTorch 后展开「PyTorch 设置（关键词 / checkpoint / top-k）」 |
| `麦克风流式` | 麦克风（浏览器通常 48 kHz，自动转 16 kHz） | 仅 ONNX 后端显示，切到 PyTorch 后该分区会隐藏；录音中实时刷新 live 事件，停止后点「结束并生成 final」；流式日志默认折叠 |

WebUI 顶部后端选择器的两种后端：

| 后端 | 输入 | 说明 |
|---|---|---|
| `Android ONNX（部署口径，流式）`（默认） | 上传音频按 100 ms 分块跑流式；麦克风按块实时识别 | 直接加载 `assets/kws.onnx` + `assets/config.json`，阈值取每个关键词的 `trigger_threshold`；不使用 PyTorch checkpoint |
| `PyTorch（整段检测）` | 上传整段音频 | 原有 `KwsEngine.detect()` 路径，checkpoint 可选 `avg_30.pt`、命名或 epoch checkpoint，支持逐帧 top-k 调试 |

两种后端检测结果中的 token 概率同 CLI。`Android ONNX` 后端细节见 [ONNX 流式后端使用说明](onnx_streaming_backend.md)。

采样率与录音格式：浏览器麦克风通常按 48 kHz 回调并录成 webm/opus。WebUI 在输入边界按会话状态化重采样到模型要求的 16 kHz（流式）或在静态检测中按 100 ms 源采样率分块重采样，score 公式、阈值和事件签名逻辑不变；16 kHz 上传文件直接透传。PyTorch 后端遇到 webm 等无法被 `soundfile` 识别的录音时，会先转成临时 16 kHz WAV 再交给 `KwsEngine.detect()`。

麦克风流式分区：录音过程中周期性刷新 `live` 事件；停止录音后点击「结束并生成 final」冲刷尾部帧并把对应行标记为 `final`。同一 `channel/keyword/startMs/endMs` 只占一行，分数变化就刷新该行，不会逐帧刷屏。每个浏览器会话由 `gr.State` 持有独立 `StreamSession`，PCM 余量、cache、beam 与 cooldown 不跨会话共享；麦克风只使用一路（channel 0），不会创建多个 `AudioRecord` 音频流。

---

## 7. 部署验证

### 7.1 Native host 与三方对齐

```bash
cd /workspace/wekws-workflow
source scripts/common/env.sh
bash scripts/05_deploy/build_linux_cli.sh
bash scripts/05_deploy/compare_scores.sh deploy/linux/tests/data/ch0.wav
```

`compare_scores.sh` 默认 `CHECKPOINT=$DEPLOY_CHECKPOINT`，依次输出：

1. ONNX Runtime posterior 与 Python reference score；
2. PyTorch checkpoint 与 ONNX posterior 的最大差异；
3. `infer_core` 检测结果；
4. Native CTC decoder 在 ONNX posterior 上的 score；
5. Native streaming engine（fbank → ONNX → CTC）的结果。

当前对齐记录：

| 音频 | 关键词 | Native / ORT | infer_core | score_file（3 位） |
| :--- | :--- | ---: | ---: | ---: |
| `deploy/linux/tests/data/ch0.wav` | 嗨小问 | `0.783478` | `0.783476` | `0.783` |
| `deploy/linux/tests/data/ch_nihao.wav` | 你好问问 | `0.224239` | `0.224240` | `0.224` |

说明：

- 三方 score 在既定容差内一致；差异来自计算路径与显示精度，不改变事件判定。
- `token_probs` / `frame_topk` 只用于调试展示，不纳入对齐判定。
- 若需覆盖 checkpoint，可显式设置环境变量 `CHECKPOINT`，但部署验收默认必须使用 `$DEPLOY_CHECKPOINT`。

### 7.2 APK 构建

```bash
source scripts/common/env.sh
bash scripts/05_deploy/build_apk.sh
```

前置条件：设置 `ANDROID_HOME` 或 `ANDROID_SDK_ROOT`，且 `platforms/` 下存在 `android.jar`。本机当前没有 Android SDK，`build_apk.sh` 会明确失败；因此只完成 Native host 与三方 score 对齐，不声称 APK 已构建或安装验证。

---

## 8. 故障排查

| 现象 | 原因 | 处理 |
| :--- | :--- | :--- |
| `torchaudio` 版本不是 2.5.1，或缺少 `torchaudio.info` | 新版 torchaudio 移除 `torchaudio.info`，数据准备会崩 | 使用 conda 环境并锁定 `torch==2.5.1 torchaudio==2.5.1`；重跑 `check_deps.sh` |
| `sox not found` | sox 不在 pip requirements 中 | 用 `conda install conda-forge::sox -y` 安装 |
| `data.list` 仍指向 `wekws/examples/hi_xiaowen/s0/data/` | 旧清单被直接复用 | 重跑 `regenerate_data_lists.sh`，脚本会拒绝旧路径并检查文件存在 |
| 评测报 CMVN 文件找不到 | 训练 config 里的 CMVN 是相对路径 | 使用 `eval_ctc.sh` 派生的 `$RESULT_DIR/config.yaml`，不要直接拿训练产物 config |
| 关键词变成乱码 | 评测入口传了中文字面量 | 使用 `\u55e8\u5c0f\u95ee,\u4f60\u597d\u95ee\u95ee` |
| `average_model.py` 报 checkpoint/yaml 数量不足 | 可用 checkpoint 少于 30 | 使用实际 N 生成 `avg_N.pt`，或直接用 `final.pt`；不要用 DRY_RUN 伪装训练 |
| CUDA OOM | batch 过大或训练与评测共用 GPU | 只改外层 `config/hi_xiaowen/ds_tcn_ctc.yaml` 的 batch；等待训练结束或降低评估 batch |
| 续训日志从 `Epoch 0` 开始 | checkpoint 没有同名 yaml（如 `avg_30.pt`）；上游只读 `state_dict` 与同名 yaml 元数据，不恢复优化器 | 正常行为；使用独立 resume 模型和 tensorboard 目录。若传 `79.pt` 且同名 yaml 含 `epoch: 79`，则会从 `Epoch 80` 开始；见 §3.3 |
| `build_apk.sh` 报 SDK 未找到 | 本机未配置 Android SDK | 设置 `ANDROID_HOME` / `ANDROID_SDK_ROOT` 并提供 `android.jar`；否则只做 Native host 与 score 对齐 |
| CLI 报 `--dump_frame_topk requires --detail_file` | 打开逐帧调试却未指定 detail 文件 | 同时传入 `--detail_file`；该文件只用于调试 |

---

## 9. 推荐验收清单

1. `bash scripts/common/check_deps.sh` 通过。
2. `download_pretrained.sh` 校验归档与 `avg_30.pt` sha256、epoch 链 `0..79`，重复执行不覆盖已有产物（必要时才用 `--force`）。
3. 数据清单中所有 wav 都在 `work/` 下且文件存在。
4. 训练/续训产物与 tensorboard 日志位于 `work/`，`wekws/` 内无项目落地文件或本地修改。
5. `eval_ctc.sh` 生成 3 位小数 `score.txt`、`stats/*.txt`、`det.png`，并保留当前/历史/部署三类阈值语义。
6. Android 导出资产成组一致，per-keyword 阈值写入 `config.json`，无全局 `ctc.trigger_threshold`。
7. Native / ORT / infer_core 对齐数据符合上表，score 与事件语义未被调试字段改变。
8. 若无 Android SDK，APK 构建保持“未执行/环境缺失”状态，不以 Native host 成功替代 APK 验证。
