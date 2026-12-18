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

## 完整代码（experiments/local-grpo/train.py）

```python
"""本地 GRPO demo（RTX 5080，不依赖 PyTRIO 云端）。

用 transformers + peft 在本地跑 GRPO：
1. 从 GSM8K 取一批数学题；
2. 用当前 LoRA 权重采样 group_size 个回答；
3. 用 boxed answer reward 计算 group-relative advantage；
4. 用 importance_sampling / ppo / cispo 三种 loss 做一次优化。

与 experiments/grpo/01-demo-sync.py 的算法一致，只是把云端采样和训练换成本地。
"""

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

QUESTION_SUFFIX = " Provide a numerical answer without units, written inside \\boxed{}."
LOSS_FNS = ("importance_sampling", "ppo", "cispo")
FEWSHOT_PREFIX = [
    {"role": "user", "content": "How many r's are in strawberry?" + QUESTION_SUFFIX},
    {
        "role": "assistant",
        "content": (
            "<think>\n\n</think>\n\n"
            "Let's spell the word out and number all the letters: "
            "1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
            "We have r's at positions 3, 8, and 9. "
            "There are three r's. \\boxed{3}"
        ),
    },
]


@dataclass
class LocalGRPOConfig:
    model_path: str
    lora_rank: int
    steps: int
    batch_size: int
    group_size: int
    max_tokens: int
    temperature: float
    top_p: float
    seed: int
    learning_rate: float
    loss_fn: str
    cispo_clip_low: float
    cispo_clip_high: float
    device: str


def parse_args() -> LocalGRPOConfig:
    parser = argparse.ArgumentParser(description="本地 GRPO / GSM8K demo（RTX 5080）")
    parser.add_argument("--model-path", default="models/Qwen3.5-4B", help="本地模型路径")
    parser.add_argument("--lora-rank", type=int, default=32, help="LoRA rank")
    parser.add_argument("--steps", type=int, default=10, help="GRPO 优化步数")
    parser.add_argument("--batch-size", type=int, default=4, help="每个 step 的题目数")
    parser.add_argument("--group-size", type=int, default=4, help="每题采样数")
    parser.add_argument("--max-tokens", type=int, default=512, help="每次采样最多生成 token")
    parser.add_argument("--temperature", type=float, default=1.0, help="采样 temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="采样 top_p")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--learning-rate", type=float, default=4e-5, help="Adam learning rate")
    parser.add_argument("--loss-fn", choices=LOSS_FNS, default="importance_sampling", help="训练 loss")
    parser.add_argument("--cispo-clip-low", type=float, default=0.0, help="CISPO ratio 下界")
    parser.add_argument("--cispo-clip-high", type=float, default=4.0, help="CISPO ratio 上界")
    parser.add_argument("--device", default="cuda", help="cuda 或 cpu")
    args = parser.parse_args()

    if args.cispo_clip_low < 0:
        raise ValueError("--cispo-clip-low must >= 0")
    if args.cispo_clip_high <= 0:
        raise ValueError("--cispo-clip-high must > 0")
    if args.cispo_clip_low > args.cispo_clip_high:
        raise ValueError("--cispo-clip-low must <= --cispo-clip-high")

    return LocalGRPOConfig(
        model_path=args.model_path,
        lora_rank=args.lora_rank,
        steps=args.steps,
        batch_size=args.batch_size,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        learning_rate=args.learning_rate,
        loss_fn=args.loss_fn,
        cispo_clip_low=args.cispo_clip_low,
        cispo_clip_high=args.cispo_clip_high,
        device=args.device,
    )


def extract_boxed(text: str) -> str | None:
    """取最后一个 \\boxed{...} 作为模型最终答案。"""
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if not matches:
        return None
    return matches[-1].strip()


def normalize_answer(text: str) -> str:
    return text.replace(",", "").strip().rstrip(".")


def grade_answer(response: str, ground_truth: str) -> float:
    """boxed answer 与标准答案一致给 1，否则给 0。"""
    answer = extract_boxed(response)
    if answer is None:
        return 0.0
    return 1.0 if normalize_answer(answer) == normalize_answer(ground_truth) else 0.0


def extract_gsm8k_answer(answer_text: str) -> str:
    """GSM8K 的最终答案位于 `####` 后面。"""
    match = re.search(r"####\s*(.+)", answer_text)
    if match is None:
        raise ValueError(f"No GSM8K final answer found: {answer_text!r}")
    return normalize_answer(match.group(1))


def build_prompt(tokenizer, question: str) -> list[int]:
    """把 few-shot + 当前题目渲染成模型输入 tokens。"""
    messages = [
        *FEWSHOT_PREFIX,
        {"role": "user", "content": question + QUESTION_SUFFIX},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    if not prompt_tokens:
        raise ValueError("Prompt tokens are empty")
    return prompt_tokens


def load_gsm8k_train():
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    return dataset


def sample_group(model, tokenizer, prompt_tokens, ground_truth, config) -> list[dict]:
    """对一个 prompt 采样 group_size 个回答，返回 token/logprob/text/reward。"""
    prompt_tensor = torch.tensor([prompt_tokens], device=config.device)
    with torch.no_grad():
        output = model.generate(
            input_ids=prompt_tensor,
            max_new_tokens=config.max_tokens,
            num_return_sequences=config.group_size,
            do_sample=True,
            temperature=config.temperature,
            top_p=config.top_p,
            pad_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
    sequences = output.sequences
    scores = output.scores  # tuple of (batch*group, vocab) logits per step

    results = []
    prompt_len = len(prompt_tokens)
    for i in range(config.group_size):
        gen_ids = sequences[i].tolist()
        completion_ids = gen_ids[prompt_len:]
        text = tokenizer.decode(completion_ids, skip_special_tokens=True)

        # 计算 completion 每个 token 的 logprob（采样时的旧策略）
        logprobs = []
        for step_idx, token_id in enumerate(completion_ids):
            logits = scores[step_idx][i]
            logprob = torch.log_softmax(logits, dim=-1)[token_id].item()
            logprobs.append(logprob)

        reward = grade_answer(text, ground_truth)
        results.append({
            "tokens": completion_ids,
            "logprobs": logprobs,
            "text": text,
            "reward": reward,
        })

    # GRPO 组内相对优势：advantage = reward - 组内平均
    mean_reward = sum(r["reward"] for r in results) / len(results)
    for r in results:
        r["advantage"] = r["reward"] - mean_reward
    return results


def build_datum(prompt_tokens, sample, config):
    """把单条 completion 转成训练所需的对齐数组。"""
    if not sample["tokens"]:
        raise ValueError("Cannot train on an empty completion")

    observation_len = len(prompt_tokens) - 1
    input_tokens = prompt_tokens + sample["tokens"][:-1]
    target_tokens = [0] * observation_len + sample["tokens"]
    padded_logprobs = [0.0] * observation_len + sample["logprobs"]
    padded_advantages = [0.0] * observation_len + [sample["advantage"]] * len(sample["tokens"])

    if not (
        len(input_tokens) == len(target_tokens)
        == len(padded_logprobs) == len(padded_advantages)
    ):
        raise ValueError("GRPO datum fields must have the same token length")

    return {
        "input_ids": input_tokens,
        "target_tokens": target_tokens,
        "logprobs": padded_logprobs,
        "advantages": padded_advantages,
    }


def compute_loss(datums, model, tokenizer, config):
    """按 loss_fn 计算 GRPO loss（importance_sampling / ppo / cispo）。"""
    device = config.device
    # 用 0-d tensor 初始化，避免全退化 batch（advantage 全 0）时返回 float 导致 backward 报错
    total_loss = torch.zeros((), device=device)
    metrics = {"train_tokens": 0, "clip_fraction": 0.0, "degenerate": 0}

    for datum in datums:
        input_ids = torch.tensor([datum["input_ids"]], device=device)
        target_tokens = torch.tensor([datum["target_tokens"]], device=device)
        logprobs = torch.tensor([datum["logprobs"]], dtype=torch.float32, device=device)
        advantages = torch.tensor([datum["advantages"]], dtype=torch.float32, device=device)

        outputs = model(input_ids=input_ids)
        logits = outputs.logits  # (1, seq_len, vocab)

        # 自回归右移对齐：logits[:, t, :] 预测 target_tokens[:, t]
        log_probs_all = torch.log_softmax(logits, dim=-1)
        target_logprobs = log_probs_all.gather(2, target_tokens.unsqueeze(-1)).squeeze(-1)

        # 只训练 completion 区间（advantages 非 0 的位置）
        mask = advantages != 0.0
        target_lp = target_logprobs[mask]
        sampling_lp = logprobs[mask]
        adv = advantages[mask]

        if target_lp.numel() == 0:
            # 整组 reward 全相同（全对或全错）→ advantage 全 0，无相对信号，跳过该组
            metrics["degenerate"] += 1
            continue

        metrics["train_tokens"] += target_lp.numel()

        if config.loss_fn == "importance_sampling":
            ratio = torch.exp(target_lp - sampling_lp)
            loss = -(ratio * adv).sum()
        elif config.loss_fn == "ppo":
            ratio = torch.exp(target_lp - sampling_lp)
            unclipped = ratio * adv
            clipped = torch.clamp(ratio, 1 - 0.2, 1 + 0.2) * adv
            loss = -torch.min(unclipped, clipped).sum()
            metrics["clip_fraction"] += (ratio > 1.2).float().mean().item()
        elif config.loss_fn == "cispo":
            ratio = torch.exp(target_lp - sampling_lp)
            clipped_ratio = torch.clamp(ratio, config.cispo_clip_low, config.cispo_clip_high)
            # CISPO：detach 后的 ratio 当固定权重，真正优化 target_logprob
            loss = -(clipped_ratio.detach() * target_lp * adv).sum()
            metrics["clip_fraction"] += (ratio > config.cispo_clip_high).float().mean().item()
        else:
            raise ValueError(f"Unknown loss_fn: {config.loss_fn}")

        total_loss = total_loss + loss

    if metrics["train_tokens"] > 0:
        metrics["clip_fraction"] = metrics["clip_fraction"] / max(1, len(datums))
    return total_loss, metrics


def main(config: LocalGRPOConfig) -> None:
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    print(f"Loading model from {config.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        torch_dtype=torch.bfloat16,
        device_map=config.device,
    )
    model.gradient_checkpointing_enable()

    # LoRA：只训低秩适配器，不动 base model
    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_rank * 2,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.train()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable params: {trainable:,}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
    )

    print("Loading GSM8K dataset...")
    train_data = load_gsm8k_train()
    print(f"Loaded {len(train_data)} GSM8K training examples")

    for step in range(config.steps):
        print(f"\n=== Step {step + 1}/{config.steps} ===")
        start_idx = step * config.batch_size
        indices = [(start_idx + i) % len(train_data) for i in range(config.batch_size)]
        batch = train_data.select(indices)

        datums = []
        rewards_log = []
        for row in batch:
            question = row["question"]
            ground_truth = extract_gsm8k_answer(row["answer"])
            prompt_tokens = build_prompt(tokenizer, question)
            group = sample_group(model, tokenizer, prompt_tokens, ground_truth, config)
            for sample in group:
                datums.append(build_datum(prompt_tokens, sample, config))
                rewards_log.append(sample["reward"])

        mean_reward = sum(rewards_log) / len(rewards_log) if rewards_log else 0.0
        print(f"  batch mean reward: {mean_reward:.3f} ({len(datums)} completions)")

        optimizer.zero_grad()
        loss, metrics = compute_loss(datums, model, tokenizer, config)
        if metrics["train_tokens"] == 0:
            # 全退化 batch：所有组 advantage 全 0，loss 无梯度，跳过本步更新
            print(f"  全退化 batch（{len(datums)} 组全部无相对信号），跳过本步更新")
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 1.0
        )
        optimizer.step()

        print(f"  loss: {loss.item():.4f}  train_tokens: {metrics['train_tokens']}  "
              f"clip_fraction: {metrics['clip_fraction']:.3f}  "
              f"degenerate: {metrics['degenerate']}/{len(datums)}")

    # 保存 LoRA 权重
    out_dir = Path("experiments/local-grpo/lora-weights")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"\nSaved LoRA weights to {out_dir}")


if __name__ == "__main__":
    config = parse_args()
    main(config)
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

## 完整 10 step 训练跑通了

```bash
.venv-local/bin/python experiments/local-grpo/train.py \
    --model-path models/Qwen3.5-4B \
    --steps 10 --batch-size 4 --group-size 4 --max-tokens 512 \
    --loss-fn importance_sampling
```

结果：

```text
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

观察：
- Step 1 全退化（16 组全对，advantage 全 0）→ 跳过更新，符合 GRPO 的 degenerate group 逻辑。
- 后续 step reward 在 0.625~0.938 波动，degenerate 组占 4~12/16，说明多数题目模型已能答对，有效训练信号集中在"有难有易"的题上。
- loss 在负值和小正值间波动是正常的：importance_sampling 的 loss 本身可正可负（代码在最小化负目标）。

## 坑 4：全退化 batch 导致 backward 报错

第一次跑完整训练时，Step 1 全退化（16 组全对），`compute_loss` 里所有 datum 都被 `continue` 跳过，`total_loss` 保持初始值返回。

最初 `total_loss = 0.0`（float），`backward()` 直接报 `'float' object has no attribute 'backward'`。

改成 `total_loss = torch.zeros(())` 后又报 `element 0 of tensors does not require grad and does not have a grad_fn`——因为 `torch.zeros(())` 不连接计算图，没有梯度可反传。

**最终解决**：全退化 batch（`train_tokens == 0`）时跳过 `backward()` 和 `optimizer.step()`，直接 `continue` 到下一步：

```python
if metrics["train_tokens"] == 0:
    print(f"  全退化 batch（{len(datums)} 组全部无相对信号），跳过本步更新")
    continue
loss.backward()
```

这正是 DAPO 论文里 Dynamic Sampling 要解决的问题：全对/全错的 group 没有相对信号，严格做法是剔除后补采，直到 batch 填满。我的 demo 简化成"跳过该步"，代价是可能浪费一个 step。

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