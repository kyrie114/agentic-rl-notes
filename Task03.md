# Task 3｜本地跑 GRPO（RTX 5080，不用 PyTRIO 云端）

2026-12-18 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

## 为什么想本地跑

PyTRIO 云端按 token 计费，还会遇到余额不足、GSM8K 下载慢这些坑。手里有 RTX 5080 16GB，干脆把 GRPO 训练搬到本地，采样和训练都在自己显卡上跑，不花云端的钱，也不依赖网络。

## 实验环境

- GPU：NVIDIA RTX 5080 16GB（Blackwell 架构，capability 12.0，驱动 610.57.01，CUDA 13.0）
- Python 3.12（`.venv-local`，uv 管理）
- torch 2.14.1+cu130，transformers 5.27.1，peft 0.22.0，accelerate 1.16.0，datasets 5.2.0
- 模型：Qwen3.5-4B（本地路径 `models/Qwen3.5-4B`，约 8.8GB，2 个 safetensors 分片）

## 坑 1：RTX 5080 必须装 cu130 版 torch

5080 是 Blackwell 新架构，普通 cu121 版 torch 识别不了。装依赖时要指定 CUDA 13 源：

```bash
uv venv --python 3.12 .venv-local
uv pip install --python .venv-local/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-local/bin/python transformers peft accelerate datasets
```

验证 GPU 被识别：

```bash
.venv-local/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# 输出 True NVIDIA GeForce RTX 5080 即成功
```

## 坑 2：模型下载慢，用后台任务

Qwen3.5-4B 约 8.8GB，直接下会卡住终端。用 huggingface_hub 的 snapshot_download 后台拉：

```bash
.venv-local/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('Qwen/Qwen3.5-4B', local_dir='models/Qwen3.5-4B')
"
```

下载完确认分片齐全：`ls models/Qwen3.5-4B/*.safetensors` 应有 2 个文件。

## 坑 3：transformers 5.x 的 API 变了

新版 transformers 有几个弃用警告，不影响运行但要注意：

- `torch_dtype` 弃用，改用 `dtype`（我脚本里还写着 `torch_dtype`，能跑但会有警告）
- `gradient_checkpointing_enable` 弃用，改用 `activation_checkpointing_enable`
- `use_cache=True` 和 gradient checkpointing 冲突，会自动关掉（采样时本来也不需要 cache）

## 本地 GRPO 怎么写的

核心思路：把 PyTRIO 的云端采样和训练换成本地 `model.generate()` + 手写 loss。

```
采样：model.generate(num_return_sequences=group_size) 一次出 group_size 个回答
reward：解析最后一个 \boxed{}，和 GSM8K 标准答案比对，对 1 错 0
advantage：组内 reward 减组内平均（GRPO 的核心）
loss：importance_sampling / ppo / cispo 三选一
训练：LoRA rank 32，只训适配器，AdamW 更新
```

三种 loss 的本地实现（对应 Task02 那套公式）：

```python
# importance_sampling：ratio * advantage
ratio = torch.exp(target_lp - sampling_lp)
loss = -(ratio * adv).sum()

# ppo：clip ratio 防止一步冲太远
unclipped = ratio * adv
clipped = torch.clamp(ratio, 0.8, 1.2) * adv
loss = -torch.min(unclipped, clipped).sum()

# cispo：detach 后的 ratio 当固定权重，真正优化 target_logprob
clipped_ratio = torch.clamp(ratio, 0.0, 4.0)
loss = -(clipped_ratio.detach() * target_lp * adv).sum()
```

## 冒烟测试跑通了

```bash
.venv-local/bin/python experiments/local-grpo/train.py \
    --model-path models/Qwen3.5-4B \
    --steps 1 --batch-size 1 --group-size 2 --max-tokens 128 \
    --loss-fn importance_sampling
```

结果：

```text
Trainable params: 42,467,328        # LoRA rank 32 约 42M 可训练参数
Loaded 7473 GSM8K training examples
=== Step 1/1 ===
  batch mean reward: 0.500 (2 completions)   # 2 条回答 1 对 1 错
  loss: 0.2549  train_tokens: 256  clip_fraction: 0.000
Saved LoRA weights to experiments/local-grpo/lora-weights
```

全链路（采样 → reward → advantage → loss → 反传 → 保存 LoRA）在本地 5080 上跑通。

## 本地 vs 云端对比

| 维度 | PyTRIO 云端 | 本地 5080 |
| --- | --- | --- |
| 费用 | 按 token 计费 | 免费（电费忽略） |
| 速度 | 云端快，但受网络/余额影响 | 4B 模型采样偏慢，但不依赖网络 |
| 显存 | 无要求 | 4B bf16 LoRA 约 10GB，5080 够 |
| 适合 | 快速验证、大模型 | 离线学习、不想花钱、小模型 |

## 下一步

- 跑完整 10 step 看 reward 曲线
- 对比 importance_sampling / ppo / cispo 三种 loss 的收敛差异
- 试 4bit 量化加载，省显存跑更大模型