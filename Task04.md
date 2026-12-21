# Task 4｜Vision GRPO：让模型看图做几何题

2026-12-21 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

代码在 lab 仓库 `experiments/vision-grpo/`（本地保留，不入库）。训练与评测调用 PyTRIO 远端服务。

## 这次训练什么

把 Task 3 的纯文本 GRPO 推进到多模态：模型先看一张几何图，再读取题目和四个选项，同一道题并发生成一组回答，靠可验证的选项奖励完成在线更新。

数据是 GeoQA（中文几何问答），每条样本含几何图片、题目、四个候选项、正确选项标签：

| 原始 split | 数量 | 用途 |
| --- | ---: | --- |
| train | 3,503 | 全部用于训练 |
| test | 759 | 固定抽取 100 条用于评测（seed=42） |
| dev | 748 | 本次不使用 |

核心配置：

| 项目 | 配置 |
| --- | --- |
| Base 模型 | `Qwen/Qwen3.5-4B` |
| 训练方式 | LoRA，rank 32 |
| 优化方法 | group-relative advantage + `importance_sampling` |
| 正式训练 | 100 steps |
| 每 step 题目数 | 8 |
| 每题 rollout 数 | 8 |
| 最大生成长度 | 1,024 tokens |
| 学习率 | `4e-5` |
| 图文模板 | `enable_thinking=False` |

## 与纯文本 GRPO 差异最大点：图片怎么进训练

训练脚本先用模型自己的 chat template 格式化消息，消息里同时放文本与图片占位符：

```python
messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": format_question(subject, choices)},
            {"type": "image", "image": "geoqa"},
        ],
    }
]
```

渲染后的 prompt 沿 `<|image_pad|>` 拆成三个 chunk：`EncodedTextChunk + ImageChunk + EncodedTextChunk`。

GeoQA 图片送入服务前有两步处理：

1. RGBA 合成到白色背景转 RGB，避免透明区域变黑；
2. 用模型的 image processor 计算视觉 patch 数，写入 `ImageChunk.expected_tokens`。

采样完成后代码检查 `response.input_tokens == len(prompt)`——本地视觉 token 估计与远端不一致时立即报错，因为后面的 `target_tokens`、old logprobs、advantages 都依赖同一位置坐标系。

## 训练闭环

```text
GeoQA 图文题目
    ↓
当前 LoRA 权重生成 sampler
    ↓
同题并发采样 8 条 completion
    ↓
解析最后一个 \boxed{A-D}
    ↓
规则 reward：正确为 1，其余为 0
    ↓
组内计算 relative advantage
    ↓
构造多模态 Datum 并更新 LoRA
```

advantage 只在同题内部比较：`A_i = r_i - mean(r_1..r_G)`。一组全对或全错时所有 advantage 为 0，代码记为 degenerate group 并跳过该组。

prompt 区间（含图片）的 `target_tokens`、`logprobs`、`advantages` 都填 0 占位，策略梯度只作用于模型生成的 completion token。old logprobs 必须来自当前 step 采样时的 sampler，模型更新后重新计算的不能替代。

## 运行命令

数据集下载（lab 仓库根目录）：

```bash
uv run python experiments/vision-grpo/download-dataset.py
# 生成 datasets/train.parquet（3,503 条）与 datasets/test.parquet（固定 100 条）
```

1-step 小规模验证（检查图像、token 对齐、reward、异步 API）：

```bash
uv run python experiments/vision-grpo/train.py \
  --steps 1 \
  --batch-size 1 \
  --group-size 4 \
  --max-tokens 256 \
  --save-every 0 \
  --no-save-weights \
  --show-samples \
  --swanlab-mode disabled
```

单题 4 条回答可能全部同分，此时该组被跳过，日志 `train_datums` 为 0。

20-step 小规模训练：

```bash
uv run python experiments/vision-grpo/train.py \
  --steps 20 \
  --batch-size 8 \
  --group-size 8 \
  --max-tokens 1024 \
  --learning-rate 4e-5 \
  --save-every 10 \
  --swanlab-mode online
```

100-step 正式训练：

```bash
uv run python experiments/vision-grpo/train.py \
  --base-model Qwen/Qwen3.5-4B \
  --lora-rank 32 \
  --steps 100 \
  --batch-size 8 \
  --group-size 8 \
  --max-tokens 1024 \
  --temperature 1.0 \
  --top-p 1.0 \
  --learning-rate 4e-5 \
  --save-every 25 \
  --experiment-name vision-grpo-qwen35-4b-geoqa \
  --weights-name vision-grpo-qwen35-4b-geoqa \
  --swanlab-mode online
```

每 25 steps 保存两种权重：`sampler_weights`（推理评测用）与 `training_state`（恢复训练用）。

评测 Base 与 checkpoint：

```bash
uv run python experiments/vision-grpo/eval.py \
  --base-model Qwen/Qwen3.5-4B \
  --max-tokens 1024 \
  --limit 100 \
  --output experiments/vision-grpo/eval-results-base.json

uv run python experiments/vision-grpo/eval.py \
  --base-model Qwen/Qwen3.5-4B \
  --model-path 'trio://RUN_ID/sampler_weights/WEIGHTS_NAME' \
  --max-tokens 1024 \
  --limit 100 \
  --output experiments/vision-grpo/eval-results-step-100.json
```

## 训练时看哪些指标

| 指标 | 含义 |
| --- | --- |
| `reward` | 当前 batch 内每道题的平均规则奖励 |
| `format_rate` | 能解析出 `\boxed{A-D}` 的 completion 比例 |
| `degenerate_fraction` | 同题所有 reward 相同、没有相对信号的题目比例 |
| `train_datums` | 实际进入训练的 completion 数 |
| `rollout/completion_tokens_mean` | 当前 batch 的平均生成长度 |
| `trainer/*` | PyTRIO 服务端返回的训练指标 |

## 训练记录

PyTRIO 余额不足（`billing_insufficient_balance`），改用本地 RTX 5080 跑通最小训练验证。脚本在 lab 仓库 `experiments/local-vision-grpo/train.py`（本地保留，不入库），指标不依赖 SwanLab：每步写 JSONL + CSV，训练结束用 matplotlib 出图。

本地与远端版的差异：

| 环节 | 远端（vision-grpo） | 本地（local-vision-grpo） |
| --- | --- | --- |
| 采样 | `sampling_client.sample_async()` | `model.generate(num_return_sequences=group_size)` |
| 图文编码 | PyTRIO ImageChunk | transformers processor（`Qwen3VLProcessor`） |
| loss + 更新 | `forward_backward_async()` + `optim_step_async()` | 手写 loss + `backward()` + AdamW |
| 指标记录 | SwanLab | 自建 JSONL/CSV + matplotlib |
| 视觉塔 | 远端处理 | 本地冻结，只训语言塔 LoRA |

2-step 训练输出（`--batch-size 1 --group-size 4 --max-tokens 512`）：

```text
=== Step 1/2 ===
GeoQA id=7452 gold=D
  sample=0 predicted=None reward=0
  sample=1 predicted=None reward=0
  sample=2 predicted=None reward=0
  sample=3 predicted=None reward=0
  reward=0.000 | format=0.0% | degenerate=1/1 | datums=0 | loss=n/a | (28.7s)

=== Step 2/2 ===
GeoQA id=363 gold=C
  sample=2 predicted=C reward=1
  reward=0.250 | format=25.0% | degenerate=0/1 | datums=4 | loss=-1.0256 | (27.6s)

Saved LoRA weights to experiments/local-vision-grpo/lora-weights
Saved training curves to experiments/local-vision-grpo/run/training_curves.png
```

指标记录（`run/metrics.csv`）：

| Step | reward | format_rate | degenerate | datums | loss | train_tokens | 耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.000 | 0.0% | 1/1 | 0 | — | 0 | 28.7s |
| 2 | 0.250 | 25.0% | 0/1 | 4 | -1.026 | 2048 | 27.6s |

观察：

- Step 1 四条采样全部在 512 token 内没输出 `\boxed{}`（推理太长被截断），format=0%，整组退化跳过更新——和 Task 3 的 degenerate group 是同一机制。
- Step 2 有一条采样成功输出 `\boxed{C}` 且答对，reward=0.25，4 条样本进入训练，loss 正常反向。
- 2 步太短看不出能力提升，目的是验证本地多模态 GRPO 链路（采样→打分→组内比较→反向更新→保存权重→出图）完整跑通。
- 显存约 15GB，5080 16GB 刚好够；每步约 28s（含采样 + 前向反向）。

本地踩坑（远端版不会遇到）：

- **Qwen3.5 多模态前向要求 `attention_mask` 和 `mm_token_type_ids` 与拼接后 `input_ids` 等长**：prompt+completion 联合前向时要把这两个字段扩展到完整长度（completion 是文本 token，`mm_token_type_ids` 填 0），否则 `get_rope_index` 报 shape mismatch。
- **生成截断**：512 token 不够模型输出完整推理 + `\boxed{}`，format_rate 很低；远端版用 1024，本地 demo 为省时间用 512，代价是有效信号稀疏。
- **loss 对齐**：completion 区间的 logprob 必须来自 prompt+completion 联合前向的右移对齐位置（`logits[:, prompt_len-1 : prompt_len-1+n, :]`），不能把 completion 当独立序列前向——那样丢 prompt 的 KV 上下文，logprob 完全失真。

## 踩坑与边界

- `enable_thinking=False` 关闭 chat template 自带的 thinking 模式，prompt 仍要求简短推理。
- reward 只检查最终选项是否与 `label` 一致，不评价中间推理。
- 无法解析 boxed 选项的回答得 0 分，结果同时包含答题能力与格式遵循能力。
- 图片 `expected_tokens` 必须与远端视觉 token 计数一致，否则训练报错。
- 同组 reward 全相同时跳过更新（degenerate group）。
- `sample_async()` 一次 await 直接返回；`forward_backward_async()` / `optim_step_async()` 返回的 future 还要继续 await。
- 测试集是固定抽取的 100 条，不能当作完整 759 条 test 的 benchmark。