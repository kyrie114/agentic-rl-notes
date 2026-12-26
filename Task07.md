# Task 7｜Search-R1：让模型学会边推理边搜索

2026-12-26 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

![Search-R1 论文示意图](images/Search-R1 · Paper Diagram.png)

## Search-R1 解决什么问题

传统 RAG 是回答前检索一次：

```text
问题 → 检索 → 把结果塞进 prompt → 模型回答
```

简单事实题好用，但多跳问题需要多轮搜索。比如"《小王子》的作者出生在哪个国家？"：

```text
先搜 The Little Prince author → 得到 Antoine de Saint-Exupéry
再搜 Antoine de Saint-Exupéry birthplace country → 回答 France
```

真正困难的不是搜到信息，而是让模型学会一连串决策：当前信息够不够？下一条 query 写什么？搜索结果里哪个实体是下一跳？该继续搜还是停止回答？

如果这些决策只写在 prompt 里，模型是推理时临时照说明书操作。Search-R1 更进一步：**让模型通过强化学习，把"推理与搜索交替进行"学进参数里**。搜索从回答前的固定步骤，变成模型在推理轨迹中可以反复选择的动作。

> 训练对象是大模型的 LoRA 权重；搜索引擎和 embedding 模型都作为固定环境保留。模型学习的是：什么时候调用工具、怎样构造 query、如何使用返回的证据、什么时候停止搜索并回答。

## 复现思路：换掉最重的基础设施

原论文建立在 veRL 上，默认下载 Wikipedia corpus（约 160 GB）+ E5 索引，另起本地 retriever server（约 180 GB 内存）。学习算法时很容易先卡在索引下载、Faiss 启动、retriever OOM 这些与算法无关的工程问题上。

所以把本地 retriever 换成可切换的在线搜索环境——算法只要求存在这样一个接口：

```text
search(query) → observations
```

只要模型仍然自己生成 query、读取 observation、继续推理并获得最终 reward，Search-R1 的核心训练闭环就没有改变。

| 搜索后端 | 返回内容 | 默认并发 | 默认超时 | 成本 |
| --- | --- | ---: | ---: | --- |
| DeepSeek 官方 Search API | Top 3 网页短摘要、标题、来源和 URL | 16 | 60 秒 | 每千次有效请求 5 元 |
| Wikipedia | Top 3 英文词条正文片段和 URL | 3 | 15 秒 | 免费、无需 API Key |

实现配置：

| 项目 | 配置 |
| --- | --- |
| Base Model | `Qwen/Qwen3.5-4B`（LoRA rank 32） |
| 搜索环境 | DeepSeek 官方 Search API / Wikipedia，参数切换 |
| 训练数据 | NQ + HotpotQA（169,615 道题，无人工搜索标注） |
| 每个 step | 8 道问题 × 8 条轨迹 = 64 条多轮轨迹 |
| 轨迹限制 | 最大搜索 4 次 / 最大 assistant turns 6 / 8,192 tokens |
| Reward | Exact Match + Format |
| Advantage | `reward - group_mean` |
| Loss | `importance_sampling` |

## 训练结果

固定 70 题评测集（7 个 benchmark × 10 题），DeepSeek Search 后端：

![Base 与 Step 30 的 Macro EM 和 Format 对比](images/deepseek_api_base_vs_step30.png)

| 模型 / Checkpoint | Macro EM | Format |
| --- | ---: | ---: |
| Base Model | 40.00% | 82.86% |
| RL Step 30 | 42.86% | 91.43% |
| **变化** | **+2.86 pp** | **+8.57 pp** |

30 step 净多答对 2 题，格式合规增加 6 题；平均搜索次数从每题 1.76 次增加到 2.77 次——训练确实改变了搜索和作答行为。但一次训练 + 70 道开发题，还需更多题目与重复实验确认稳定。

## 训练闭环 7 步拆解

```text
experiments/search-r1/
├── prepare_data.py   # 下载并整理训练与评测数据
├── data.py           # 读取本地 JSONL
├── protocol.py       # search tool schema、prompt 和 tool-call 解析
├── search.py         # DeepSeek / Wikipedia 两种搜索后端
├── rollout.py        # 多轮工具调用状态机
├── reward.py         # EM + Format reward
├── train.py          # 训练循环
├── eval.py           # Base / checkpoint 统一评测
└── analyse.py        # 绘制结果图
```

### 第 1 步：数据只有问题和答案

训练集只需要四个字段：`id`、`question`、`answers`、`data_source`。**没有人工标注的搜索 query，也没有写好的推理轨迹**——没有用 SFT 教模型模仿固定搜索路径，最终结果提供 reward，让模型自己探索更有效的搜索路径。

### 第 2 步：搜索声明成模型工具

工具 schema 很短（`search` 函数，一个 `query` 参数）。每轮用模型自己的 chat template 注入工具：

```python
prompt_tokens = tokenizer.apply_chat_template(
    messages, tools=[SEARCH_TOOL], tokenize=True,
    add_generation_prompt=True, enable_thinking=False,
)
```

无需靠 stop word 猜模型是否想搜索：模型生成结构化 `<tool_call>`，`protocol.py` 解析成 query；环境执行真实搜索后以 `role="tool"` 把 observation 写回对话。

### 第 3 步：一组轨迹在搜索后真正分叉（最易忽略的细节）

![Group Rollout：共享根与分叉上下文](images/Group Rollout · Shared Root and Diverged Contexts.png)

第一轮 8 条轨迹共享同一 prompt，可以 `num_samples=8` 一次采样。但第一轮搜索后，8 条轨迹生成 8 个不同 query、得到 8 份不同结果：

```text
query_i 不同 → observation_i 不同 → 下一轮 prompt_tokens_i 不同
```

不能继续对 shared prompt 用 `num_samples=8`，必须每条轨迹独立推进（`num_samples=1` 并发执行）：

```text
第一轮：每道题 1 个 shared prompt × num_samples=8
搜索后：每条未结束轨迹 1 个独立 prompt × num_samples=1（asyncio.gather 并发）
```

一条轨迹内部严格串行（generation → search → observation → next generation），不同轨迹之间才并发——既保留因果顺序，又不让 64 条轨迹完全串行等待。

### 第 4 步：只用最终答案计算 Reward

模型最终必须留下且只留下一个 `Answer: <short answer>`，三档 reward：

| 最终结果 | Reward |
| --- | ---: |
| 格式合法且答案正确 | `1.0` |
| 格式合法但答案错误 | `0.0` |
| 格式非法，或没有最终答案 | `-0.1` |

**不给"搜索了几次"单独奖励，也不给中间 query 加人工分数**——中间 reward 容易诱导 reward hacking：奖励搜索次数模型可能学会不停搜索，奖励关键词命中又让模型只优化 query 表面形式。保持最简单的 outcome reward：最后答对就行，中间怎么搜让策略自己探索。

### 第 5 步：同题内部计算 Advantage

每题 8 条轨迹得到 8 个 reward，`A_i = r_i - mean(r_1..r_8)`。例如 reward `[1.0, 0.0, 0.0, -0.1, 1.0, 0.0, 0.0, -0.1]`，组均值 `0.225`：

```text
1.0  → +0.775（提高概率）
0.0  → -0.225（压低概率）
-0.1 → -0.325（压低概率）
```

一整组 reward 全相同时 advantage 全 0，不提供策略梯度；整批都无信号时跳过参数更新。**搜索环境必须稳定**：API 错误让整组轨迹一起失败，就白白完成一轮昂贵 rollout 却没有有效梯度。

### 第 6 步：搜索结果保留在上下文，但不参与 Loss（Search-R1 最值得讲的地方）

![Reward / Advantage / Token Mask](images/Reward Advantage Token Mask Artwork.png)

一条多轮轨迹里同时存在四类 token：

```text
system + user          ← 上下文
assistant search(query) ← 动作，参与策略更新
tool observation        ← 环境状态，保留在上下文但不训练
assistant final Answer  ← 动作，参与策略更新
```

处理方式：给 observation token 填零 advantage 和零 old logprob：

```text
system / user / tool observation: advantage = 0
assistant tool call / final answer: advantage = trajectory_advantage
```

```python
old_logprobs_by_token += [0.0] * len(delta_observation) + turn.logprobs
advantages_by_token += (
    [0.0] * len(delta_observation)
    + [trajectory.advantage] * len(turn.completion_tokens)
)

input_tokens = full_tokens[:-1]
target_tokens = full_tokens[1:]
```

四个序列经过同一次自回归右移且长度严格一致；old logprobs 必须来自 rollout 当时的 sampler，不能更新后重算。这样搜索结果仍然影响后面的 assistant 决策，却不会被错误地当成模型动作参与 policy loss。

### 第 7 步：完整轨迹更新策略

每 step 64 条轨迹先在每题 group 内算 reward 和 advantage，再全部构造成 `Datum` 一次交给 `forward_backward`（SDK 自动梯度累加）。advantage 为零的轨迹也保留在 batch 中，保持完整 rollout 的归一化分母。

## 训练时最应该看哪些指标

Search-R1 不能只看一个 reward 曲线：

| 指标 | 回答什么问题 |
| --- | --- |
| `reward/correct` | 最终答案正确率是否变化 |
| `reward/format` | 模型是否学会结束搜索并按格式回答 |
| `rollout/search_calls` | 每条轨迹平均搜索多少次 |
| `rollout/degenerate_group_rate` | 多少问题没有组内相对训练信号 |
| `search/success_rate` | 工具环境是否可靠 |
| `search/error_rate` | reward 是否可能被外部错误污染 |
| `search/latency` | 工具调用是否成为 rollout 瓶颈 |

**如果 `reward/correct` 下跌同时 `search/error_rate` 上升，不能立刻得出模型退化的结论——先确认环境，再解释策略。** 这是 Agentic RL 和纯数学 RL 很不一样的地方：数学题的 verifier 是确定的，但工具环境可能超时、限流、返回空结果，环境质量本身就是实验变量。

## 运行命令

```bash
uv sync && trio login

# 1. 下载数据（生成 train.jsonl 169,615 题 + dev.jsonl 70 题）
uv run python experiments/search-r1/prepare_data.py

# 2. 配置搜索后端（DeepSeek 需要 key；Wikipedia 免密钥）
cp experiments/search-r1/.env.example experiments/search-r1/.env
# 填 DEEPSEEK_API_KEY=...

# 3. 20-step 训练（DeepSeek 后端）
cd experiments/search-r1
uv run python train.py \
    --max-steps 20 --questions-per-batch 8 --group-size 8 \
    --save-every 5 --base-model Qwen/Qwen3.5-4B \
    --search-backend deepseek --swanlab-mode online
# Wikipedia 免密钥：--search-backend wikipedia

# 4. 评测 Base 与 checkpoint（同一后端、同一配置）
uv run python eval.py --base-model Qwen/Qwen3.5-4B \
    --search-backend deepseek --output eval_result/eval_results_base.jsonl
uv run python eval.py --model-path 'trio://YOUR_STEP_20_SAMPLER_WEIGHTS' \
    --search-backend deepseek --output eval_result/eval_results_rl.jsonl
```

20 step 足够观察：`reward/format` 是否上升、模型是否稳定输出 `Answer:`、平均搜索次数和 turns 是否变化、`search/success_rate` 是否稳定、degenerate group 是否过多。

## 实验边界

- 聚焦核心算法复现，替换了模型、搜索后端、训练框架，绝对指标不能与论文直接比较
- 评测只有固定 70 题（每 benchmark 10 道），适合检查行为变化，不能替代大规模正式实验
- DeepSeek Search 与 Wikipedia 证据范围不同，不同搜索环境的结果不能混比
- 单次训练 + 小规模评测不足以证明稳定收益

## 我的总结

Search-R1 的核心三件事：**只用最终答案算 reward、同题多轨迹算相对 advantage、只训练模型生成的 assistant token（observation mask 置零）**。把约 160 GB 的本地检索环境换成在线搜索服务后，多轮搜索与训练的核心流程完整保留——学习 Agentic RL 不必先啃基础设施。

前置知识串起来：advantage 组内相对（[Task 2](Task02.md)）→ 多轮轨迹的 observation mask 是 GRPO 里 logprobs/advantages 填 0 的具象化 → importance_sampling loss 修正 rollout 与训练的 policy 偏差。

## 参考资料

- [Search-R1: Training LLMs to Reason and Leverage Search Engines with RL](https://arxiv.org/abs/2503.09516)
- [PeterGriffinJin/Search-R1 官方实现](https://github.com/PeterGriffinJin/Search-R1)
- [DeepSeek 官方 Search API](https://api-docs.deepseek.com/zh-cn/api/search/)