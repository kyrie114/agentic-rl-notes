# Task 3｜本地跑 GRPO
2026-12-18 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

代码在 [code/local-grpo/train.py](code/local-grpo/train.py)（本地保留，不入库）。

## GRPO 是什么

GRPO（Group Relative Policy Optimization）是 DeepSeekMath 提出的 RL 算法，核心是**用组内相对比较代替 value model**。

为什么要提出 GRPO？一句话：PPO 好用，但太重。PPO 是 actor-critic 方法，除了 policy model 还要训一个 value model 估计 baseline；对 LLM 来说 value model 往往也很大，显存和计算都上去了。而且数学题经常只有最后答案能打分，让 value model 给每个 token 都估准并不自然。

GRPO 的思路很直接：

1. 对同一个问题，采样一组回答；
2. 给每个回答打 reward；
3. 不再额外训练 value model，用这一组回答的平均 reward 当 baseline；
4. 比组内平均分高的回答 advantage 为正，低的为负；
5. 用这个 advantage 更新 policy。

相比 PPO 不用额外训 value model，显存和工程复杂度都低很多，这是它流行的原因。

## 本地怎么跑

PyTRIO 云端方案要注册账号、充值、等采样。本地 5080 方案把三件事搬到自己的显卡上：

| 环节 | PyTRIO 云端 | 本地 5080 |
| --- | --- | --- |
| 采样 | `sampling_client.sample()` | `model.generate(num_return_sequences=group_size)` |
| reward | 本地算 | 本地算（一样） |
| loss + 更新 | `forward_backward()` + `optim_step()` | 手写 loss + `backward()` + AdamW |

模型 Qwen3.5-4B（本地 8.8GB），LoRA rank 32（约 42M 可训练参数），bf16 加载约 10GB 显存，5080 16GB 够用。

## 环境踩坑

- **RTX 5080 必须装 cu130 版 torch**：Blackwell 新架构，cu121 版识别不了。`uv pip install torch --index-url https://download.pytorch.org/whl/cu130`
- **模型 8.8GB 下载慢**：用 `huggingface_hub.snapshot_download` 后台拉，下完确认 2 个 safetensors 分片齐全
- **transformers 5.x API 变了**：`torch_dtype` → `dtype`、`gradient_checkpointing_enable` → `activation_checkpointing_enable`，有弃用警告但不影响运行

## 训练踩坑：全退化 batch 导致 backward 报错

第一次跑 10 step，Step 1 就崩了：

```text
batch mean reward: 1.000 (16 completions)
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

原因：Step 1 的 16 组回答**全部答对**（reward 全 1）→ 组内平均也是 1 → 所有 advantage = 0 → 没有任何 token 参与 loss → loss 不连接计算图 → `backward()` 报错。

这就是 GRPO 的 degenerate group：整组 reward 全相同时没有相对训练信号。DAPO 论文的解法是 Dynamic Sampling（剔除无效组再补采）；我的 demo 简化成**全退化时跳过本步更新**：

```python
if metrics["train_tokens"] == 0:
    print("全退化 batch，跳过本步更新")
    continue
```

## 训练结果

10 step（batch-size 4、group-size 4、max-tokens 512、importance_sampling）：

![本地 GRPO 训练输出](images/local-grpo-training.png)

完整训练日志（终端原文）：

```text
本地 GRPO 训练 · Qwen3.5-4B · RTX 5080 · 10 steps

Trainable params: 42,467,328
Loaded 7473 GSM8K training examples

=== Step 1/10 ===
  batch mean reward: 1.000 (16 completions)
  全退化 batch（16 组全部无相对信号），跳过本步更新
=== Step 2/10 ===
  batch mean reward: 0.938 (16 completions)
  loss: -8.8029  train_tokens: 2048  clip_fraction: 0.000  degenerate: 12/16
=== Step 3/10 ===
  batch mean reward: 0.750 (16 completions)
  loss: -5.6040  train_tokens: 6144  clip_fraction: 0.000  degenerate: 4/16
=== Step 4/10 ===
  batch mean reward: 0.625 (16 completions)
  loss: 0.8635  train_tokens: 2048  clip_fraction: 0.000  degenerate: 12/16
=== Step 5/10 ===
  batch mean reward: 0.875 (16 completions)
  loss: -0.4899  train_tokens: 1272  clip_fraction: 0.000  degenerate: 12/16
=== Step 6/10 ===
  batch mean reward: 0.938 (16 completions)
  loss: -0.8803  train_tokens: 1112  clip_fraction: 0.000  degenerate: 12/16
=== Step 7/10 ===
  batch mean reward: 0.938 (16 completions)
  loss: 0.2821  train_tokens: 2048  clip_fraction: 0.000  degenerate: 12/16
=== Step 8/10 ===
  batch mean reward: 0.875 (16 completions)
  loss: 0.8415  train_tokens: 4096  clip_fraction: 0.000  degenerate: 8/16
=== Step 9/10 ===
  batch mean reward: 0.875 (16 completions)
  loss: 2.3723  train_tokens: 2048  clip_fraction: 0.000  degenerate: 12/16
=== Step 10/10 ===
  batch mean reward: 0.875 (16 completions)
  loss: 0.4171  train_tokens: 2048  clip_fraction: 0.000  degenerate: 12/16

Saved LoRA weights to experiments/local-grpo/lora-weights
```

| Step | 平均 reward | loss | 退化组 | 说明 |
| --- | --- | --- | --- | --- |
| 1 | 1.000 | — | 16/16 | 全对无信号，跳过 |
| 2 | 0.938 | -8.80 | 12/16 | 有效训练 |
| 3 | 0.750 | -5.60 | 4/16 | 信号最强 |
| 4 | 0.625 | 0.86 | 12/16 | |
| 5 | 0.875 | -0.49 | 12/16 | |
| 6 | 0.938 | -0.88 | 12/16 | |
| 7 | 0.938 | 0.28 | 12/16 | |
| 8 | 0.875 | 0.84 | 8/16 | |
| 9 | 0.875 | 2.37 | 12/16 | |
| 10 | 0.875 | 0.42 | 12/16 | |

观察：

- 10 步太短，reward 在 0.6~0.9 波动，看不出明显上升趋势，这是正常的（demo 规模）
- 退化组占 4~12/16：多数题模型已经能答对，有效信号集中在有难有易的题上
- loss 可正可负是正常的：importance_sampling 在最小化负目标，loss 为负反而说明在"最大化"正目标
- GPU 占用 97%、显存 15.9GB，5080 跑 4B 模型刚好够

## 运行命令

```bash
# 环境（一次）
uv venv --python 3.12 .venv-local
uv pip install --python .venv-local/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-local/bin/python transformers peft accelerate datasets

# 训练
.venv-local/bin/python code/local-grpo/train.py \
    --model-path models/Qwen3.5-4B \
    --steps 10 --batch-size 4 --group-size 4 --max-tokens 512 \
    --loss-fn importance_sampling
```

换 loss 只需改 `--loss-fn ppo` 或 `--loss-fn cispo`，其他参数不动，就能对比三种 loss 的行为差异。