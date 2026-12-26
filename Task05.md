# Task 5｜General OPD：训练实战与对比分析

2026-12-24 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

![OPD 训练闭环：学生采样同一条轨迹，老师打分后通过反向 KL 更新学生](images/opd-training-loop.png)

## OPD 是什么

On-policy Distillation（OPD，在线策略蒸馏）是知识蒸馏用在自回归生成模型上的一种做法。传统蒸馏让学生模型学习固定数据或老师预先生成的答案，但学生真正推理时会进入自己的生成分布，训练与推理之间因此容易出现偏移。

[GKD](https://arxiv.org/abs/2306.13649) 提出让学生在自己生成的序列上接受老师反馈；[MiniLLM](https://arxiv.org/abs/2306.08543) 系统研究了更适合生成式模型的 reverse KL。今天常说的 OPD 就是把这两个思想结合起来：**轨迹由当前学生生成，老师只负责评价这些轨迹，再用反向 KL 把学生拉向老师。**

一句话流程：**学生生成 → 老师打分 → 学生更新**，转圈。

## OPD 和 SFT / GRPO 的对比

OPD 不是让学生背老师提前写好的答案（SFT 的逻辑），是让学生先暴露自己当前最可能犯的错误，再让老师沿着这些错误实际出现的路径逐 token 纠正。

| 对比项 | 传统离线蒸馏 / SFT | On-policy Distillation |
| --- | --- | --- |
| 训练 completion 来自哪里 | 固定数据或 teacher 预生成 | 当前 student 实时采样 |
| teacher 做什么 | 生成目标答案或提供固定 soft target | 给 student 的实际轨迹计算 logprob |
| student 学到什么 | 数据分布中的 teacher 行为 | 自己当前会访问到的状态中的 teacher 偏好 |
| 主要优点 | 简单、稳定、可提前准备数据 | 缓解训练与推理的分布偏移 |
| 主要成本 | 需要准备蒸馏数据 | 每轮都需要 student 采样和 teacher 打分 |

和 GRPO 的对比：

```text
GRPO: advantage 来自同一组回答的相对 reward
OPD:  advantage 来自 Teacher 与 Student 的 token logprob 差
```

OPD 代码里也有 `group_size`，但只是让一个 prompt 产生更多 Student 轨迹，不会像 GRPO 一样在组内计算相对 reward，每条 completion 都独立接受 Teacher 的逐 token 监督。

> 关键前提：student 和 teacher 必须共享兼容的 tokenizer。OPD 训练信号是 token 级别的 logprob 差值，tokenizer 不兼容就无法比较相同 token ID 下的 logprob。

## 核心目标与公式

设 $x$ 是 prompt，$y$ 是 student 采样出的 completion，$\pi_\theta$ 是正在训练的 student，$\pi_T$ 是冻结的 teacher。OPD 的目标是最小化 student 到 teacher 的 reverse KL：

```math
D_{\mathrm{KL}}\left(\pi_\theta \parallel \pi_T\right)
= \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}
\left[\log \pi_\theta(y \mid x)-\log \pi_T(y \mid x)\right]
```

拆到 token 级，第 $t$ 个 token 的采样估计：

```math
r_t^{\mathrm{KL} = \log \pi_\theta(y_t \mid x,y_{\lt t}) - \log \pi_T(y_t \mid x,y_{\lt t})
```

转成 advantage（$\beta$ 即 `kl_penalty_coef`）：`A_t = -β · r_t^KL`，代码只有两行：

```python
reverse_kl = np.asarray(student_lps) - np.asarray(teacher_lps)
advantages = -args.kl_penalty_coef * reverse_kl
```

直觉：
- `student_logprob > teacher_logprob`：student 比 teacher 更偏爱这个 token → advantage 为负 → 压低概率
- `student_logprob < teacher_logprob`：teacher 更偏爱 → advantage 为正 → 提高概率
- 单个 token 的 `reverse_kl` 可以为负，只有对完整分布取期望后 KL 才保证非负；日志里负的 token 级均值不等于公式失效

## 实验配置

两个实现：

```text
01-demo-sync.py   同步版，适合阅读和理解完整数据流
02-demo-async.py  异步版，并发执行 batch 内的 student rollout 和 teacher 打分
```

| 项目 | 配置 |
| --- | --- |
| prompt 数据 | ModelScope [AI-ModelScope/DeepMath-103K](https://modelscope.cn/datasets/AI-ModelScope/DeepMath-103K)（prompt-only，只读 `question`，不用标准答案） |
| student | `Qwen/Qwen3.5-4B`，rank 32 LoRA |
| teacher | `Qwen/Qwen3.8-27B`，只算 logprob，不参与优化 |
| loss | PyTRIO `importance_sampling` |
| 训练服务 | PyTRIO 远程执行 forward / backward / optim_step / 采样 / 权重保存 |

DeepMath 是 **prompt-only 数据集**：代码只读 `question` 字段，不计算数学正确率，监督信号完全来自 teacher 对 student completion 的 token-level 偏好。

## 训练闭环 8 步（01-demo-sync.py）

```text
刷新当前 student sampler
        ↓
student 采样并保存 old logprobs
        ↓
teacher 对同一 completion 计算 logprobs
        ↓
计算 reverse KL advantage
        ↓
importance_sampling + optimizer step
```

### 第 1 步：准备 prompt 数据

ModelScope 下载 DeepMath parquet 分片，固定 seed 打乱截断。`build_prompt` 把题目渲染成 chat template 并要求答案放 `\boxed{}`。换任务通常只改数据读取和 `build_prompt`。

### 第 2 步：创建 student 和 teacher

```python
service_client = trio.ServiceClient()

training_client = service_client.create_lora_training_client(
    base_model=args.base_model, rank=args.lora_rank, seed=args.seed,
)
teacher_client = service_client.create_sampling_client(
    base_model=args.teacher_base_model or args.base_model,
    model_path=args.teacher_model_path,
)
```

- `training_client`：student 的可训练 LoRA，执行前向、反向、优化和权重保存
- `teacher_client`：始终冻结，只对指定 token 序列调用 `compute_logprobs`

### 第 3 步：从当前 student 导出 sampler

```python
if student_sampler is None or step % args.sampler_refresh_steps == 0:
    student_sampler = training_client.save_weights_and_get_sampling_client()
```

默认 `sampler_refresh_steps=1`，每次更新后刷新 sampler，最符合严格 on-policy。调大间隔可减少权重同步开销，但轨迹逐渐变成 stale policy 数据。

### 第 4 步：student 采样自己的轨迹

```python
result = student_sampler.sample(
    prompt=trio.ModelInput.from_ints(prompt_ids),
    num_samples=args.group_size,
    sampling_params=sampling_params,
    return_text=False,
).result()
```

每条 `sequence` 里最重要的是 `seq.tokens`（生成的 completion token）和 `seq.logprobs`（采样时 old student policy 的 logprob）。

### 第 5 步：teacher 给同一条轨迹打分（最关键）

teacher 不生成新答案，读取 student 已生成的 token：

```python
all_ids = prompt_ids + completion_ids
all_logprobs = teacher_client.compute_logprobs(
    trio.ModelInput.from_ints(all_ids)
).result()
teacher_lps = all_logprobs[len(prompt_ids):]
```

切片从 `len(prompt_ids)` 开始，只取 completion 区间。如果 teacher 自己重新生成一条 completion 再比较，token 和状态无法一一对齐，就不再是 OPD。

### 第 6 步：构造右移对齐的训练 Datum

自回归训练用当前位置预测下一个 token，输入和目标必须右移一位：

```python
prompt_loss_len = len(prompt_ids) - 1
input_ids = prompt_ids + completion_ids[:-1]
target_ids = [0] * prompt_loss_len + completion_ids
padded_logprobs = [0.0] * prompt_loss_len + student_lps
padded_advantages = [0.0] * prompt_loss_len + list(advantages)
```

prompt 区间全用 0 占位，保证四个序列长度一致：`len(model_input) = len(target_tokens) = len(logprobs) = len(advantages)`。真正产生训练信号的是 completion 区间。

### 第 7 步：更新 student

```python
fwd_bwd = training_client.forward_backward(datums, loss_fn="importance_sampling")
optim = training_client.optim_step(adam)
fwd_bwd_result = fwd_bwd.result()
optim.result()
```

`logprobs` 是 rollout 时的 old policy 概率；训练期间 student 参数已变化，`importance_sampling` 用 old 与当前 policy 的概率比修正更新。

### 第 8 步：记录指标并保存权重

```python
save_result = training_client.save_weights_for_sampler(args.save_weights_name).result()
```

返回的 `trio://` 路径可传给 sampling client 的 `model_path` 做推理或评测。

## 同步 vs 异步对比分析

算法完全相同，差别只在**并发利用率**：

| 维度 | 同步版 01-demo-sync.py | 异步版 02-demo-async.py |
| --- | --- | --- |
| student 采样 | 逐 prompt 串行 `sample()` | batch 内并发 `sample_async()`，`asyncio.gather` |
| teacher 打分 | 每条 completion 串行等结果 | 同一 prompt 下多条 completion 的 `compute_logprobs_async` 并发提交 |
| client 创建 | 同步 `create_*_client` | `await create_*_client_async` |
| 适合场景 | 阅读理解完整数据流、调试 | 提高远程采样和打分阶段吞吐 |

异步版关键代码：

```python
# batch 内每道题的 rollout 彼此独立，可以并发请求远端 sampler
rollout_tasks = [run_prompt_rollout(...) for prompt in batch_prompts]

# teacher 不是重新生成答案，而是并发给 student 已生成 token 打 logprob
teacher_tasks = [
    completion_teacher_logprobs_async(teacher_client, prompt_ids, seq.tokens)
    for seq in result.sequences
]
teacher_logprobs_list = await asyncio.gather(*teacher_tasks)
```

**结论**：异步版没有改变 OPD 算法，只是把"采样→打分"阶段的远程调用并发化，缩短整步 wall-clock。先用同步版确认数据流，再切异步版提效。

## 运行命令

```bash
uv sync
trio login

# smoke test（确认认证、模型和数据链路都正常）
uv run python experiments/general-opd/01-demo-sync.py \
  --steps 1 --batch-size 1 --group-size 1 \
  --max-tokens 128 --sample-size 20 --swanlab-mode disabled

# 正式训练（同步）
uv run python experiments/general-opd/01-demo-sync.py \
  --steps 10 --batch-size 4 --group-size 4 \
  --max-tokens 512 --sample-size 100 --swanlab-mode online

# 异步版（数据流确认无误后提效）
uv run python experiments/general-opd/02-demo-async.py \
  --steps 10 --batch-size 4 --group-size 4 \
  --max-tokens 512 --sample-size 100 --swanlab-mode online
```

第一次运行会把 DeepMath parquet 分片下载到 `datasets/DeepMath-103K/`。完整数据 10 个分片，`--num-shards` 控制下载和读取数量。

## 训练指标怎么看

| 指标 | 含义 |
| --- | --- |
| `data/datums` | 本 step 实际参与训练的 completion 数 |
| `data/completion_tokens_mean` | 每条 completion 的平均 token 数 |
| `data/completion_tokens_per_second` | 整步训练吞吐（含 sampler 刷新、采样、teacher logprob、forward/backward、optim），非纯生成速度 |
| `opd/reverse_kl_mean` | student 与 teacher 在采样 token 上的平均 logprob 差 |
| `opd/reverse_kl_std` | token 级 reverse KL 的离散程度 |
| `trainer/*` | PyTRIO 返回的 loss 等训练指标 |

不要只看一个 step 的 `reverse_kl_mean`，同时检查：
1. reverse KL 是否在多个 step 上整体趋稳；
2. completion 长度是否突然坍缩；
3. trainer loss 是否出现 NaN 或异常尖峰；
4. 训练前后的独立任务评测是否真的改善。

**KL 下降只说明 student 更接近 teacher，不自动等于任务正确率提高。**

## 改成自己的 OPD 任务

1. **替换数据集**：能返回 prompt 即可（数学题 `question`、代码 `problem`、对话 `messages`、Agent 轨迹）。多轮消息直接让 `build_prompt` 接收完整 `messages`。
2. **替换 teacher**：不必更大，但应在目标能力上优于 student（领域 SFT/RL 模型、专家 LoRA、更强 system prompt）。
3. **tokenizer 兼容**：student 构造 token ID 交给 teacher，两者必须共享兼容词表与特殊 token 约定。
4. **采样分布**：`temperature`/`top_p`/`top_k` 决定 student 访问哪些轨迹；过于保守多样性不足，过于随机方差和成本升高。
5. **KL 强度**：`kl_penalty_coef` 太小靠拢慢，太大单 token advantage 过强不稳定，先保持 `1.0`。

## 本地训练记录（RTX 5080）

PyTRIO 余额不足（`billing_insufficient_balance`），改用本地 RTX 5080 跑通 General OPD 最小训练。脚本在 lab 仓库 `experiments/local-opd/train.py`（本地保留，不入库），指标不依赖 SwanLab：每步写 CSV，训练结束保存 LoRA 权重。

本地与远端版的差异：

| 环节 | 远端（general-opd） | 本地（local-opd） |
| --- | --- | --- |
| 数据 | ModelScope DeepMath-103K（SDK） | ModelScope parquet URL 下载 + datasets 本地读取 |
| student 采样 | `sample_async()` 远端 | `model.generate()` 本地 |
| teacher | `Qwen/Qwen3.8-27B` 远端 `compute_logprobs_async` | 同一 base model 冻结（本地最小闭环），`forward` 算 logprob |
| loss + 更新 | `forward_backward_async()` + `optim_step_async()` | 手写 importance_sampling loss + `backward()` + AdamW |
| 指标记录 | SwanLab | 自建 `run/metrics.csv` |

2-step 训练输出（`--steps 2 --batch-size 1 --group-size 2 --max-tokens 128 --sample-size 8`）：

```text
Loaded 8 DeepMath prompts

=== Step 1/2 ===
  datums 2 | completion mean 128.0 | reverse_kl 24.3336 | loss 6234.9141 | tokens/s 7.9 | (32.3s)

=== Step 2/2 ===
  datums 2 | completion mean 128.0 | reverse_kl 21.6845 | loss 5524.1841 | tokens/s 4.6 | (55.9s)

Saved LoRA weights to experiments/local-opd/lora-weights
Saved metrics to experiments/local-opd/run/metrics.csv
```

![本地 General OPD 训练曲线（RTX 5080）](images/local-opd-training.png)

指标记录（`run/metrics.csv`）：

| Step | datums | completion mean | reverse_kl_mean | reverse_kl_std | loss | train_tokens | 耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2 | 128.0 | 24.334 | 5.030 | 6234.91 | 256 | 32.3s |
| 2 | 2 | 128.0 | 21.684 | 5.051 | 5524.18 | 256 | 55.9s |

观察：

- reverse_kl 从 24.33 降到 21.68，loss 从 6234.91 降到 5524.18，说明 student 在向 teacher 分布靠拢，OPD 链路（采样→teacher 打分→reverse KL→importance_sampling 更新）完整跑通。
- 2 步太短看不出能力提升，目的是验证本地 OPD 链路可用；本地 teacher 用的是同一 base model（自我蒸馏最小闭环），云端版才用 Qwen3.8-27B。
- 显存约 15GB，5080 16GB 刚好够；每步约 32-56s（含采样 + teacher 前向 + 训练更新）。

本地踩坑（远端版不会遇到）：

- **transformers 5.x kernels 远程 trust 校验拦截**：Qwen3.5 线性注意力默认走 Hub kernels（`kernels-community/fla`），publisher trust 校验失败直接报错。解决：`USE_HUB_KERNELS=NO` 禁用 Hub kernels，回退到 PyTorch 参考实现（慢但可用）。
- **ModelScope SDK 与本地 datasets 版本不兼容**：`MsDataset.load` 报 `verification_mode` 参数错误。解决：照搬 `01-demo-sync.py` 的 URL 下载 parquet 方式，绕开 SDK。
- **teacher logprob 右移对齐**：completion 第 1 个 token 由最后一个 prompt 位置预测，teacher 取 logprob 时要从 `len(prompt_ids)-1` 开始切到 `len(all_ids)-1`，不能直接切 `len(prompt_ids):`。

## 总结

通用 OPD 最小流程五步：

1. 当前 student 采样 completion；
2. 保存 student 采样时的 token logprob；
3. teacher 给同一条 completion 计算 token logprob；
4. 用两者之差构造 reverse-KL advantage；
5. 通过 importance sampling 更新 student，并刷新 sampler。

做代码、对话或 Agent 轨迹蒸馏基本可以照搬，通常只改数据读取和 `build_prompt`。前提两个：数据能构造成 prompt，student 和 teacher 的 tokenizer 兼容。

## 参考资料

- [On-Policy Distillation of Language Models / GKD](https://arxiv.org/abs/2306.13649)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)