# Task 3｜本地跑 GRPO
2026-12-18 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

代码在 [code/local-grpo/train.py](code/local-grpo/train.py)（本地保留，不入库）。

## GRPO 是什么

GRPO（Group Relative Policy Optimization）是 DeepSeekMath 提出的 RL 算法，核心是**用组内相对比较代替 value model**：

1. 对同一道题采样一组（`group_size` 条）回答；
2. 每条回答按规则打分（GSM8K 是 0/1：boxed 答案对 = 1，错 = 0）；
3. 每条回答的 advantage = 自己的 reward − 组内平均 reward；
4. 用 advantage 加重要性采样比率更新 policy。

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

## 打卡记录（2026-12-21）

发布至社交媒体，配训练日志截图（`images/local-grpo-training.png`）：

```text
【Agentic-RL 学习打卡 · Day 3】本地跑通 GRPO 🎉

不租云 GPU，在 RTX 5080 16GB 上把 GRPO 完整复现了一遍：

· 模型：Qwen3.5-4B + LoRA（rank 32，可训练参数仅 42M）
· 数据：GSM8K 数学题，0/1 规则奖励（\boxed{} 答案匹配）
· 算法：组内相对优势（advantage = reward - 组均值）+ importance_sampling loss
· 训练：10 steps，batch mean reward 从 0.625 → 0.875

踩坑记录：第 1 步 16 组全部退化（全对或全错、无相对信号），正确跳过更新；
后面大部分组仍是 degenerate 12/16——小模型 + 短训练下 GRPO 的有效信号很稀疏，
这正好印证了 DAPO 论文里 Dynamic Sampling 想解决的问题。

最大的感受：GRPO 核心代码其实只有几百行，采样→打分→组内比较→更新，
不需要训推一体、不需要 8 卡机器。算法本身没那么神秘。

笔记仓库：kyrie114/agentic-rl-notes
```