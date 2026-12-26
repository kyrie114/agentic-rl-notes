# Task 6｜Medical OPD：增强医疗能力，同时保住通用能力

2026-12-26 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

![Medical OPD](images/OPD-head.png)

> SAR-OPD 和 IDT-OPD 是描述两套实验方案的名字，不是论文里的标准算法名。复现的是 OPD 核心训练机制，再探索医疗能力与通用能力的平衡方法。

## 要研究的问题

前置知识见 [Task 5 General OPD](Task05.md)。GRPO 的信号来自 reward，OPD 的信号来自 teacher 对 student 轨迹的评价——不要求标准答案，也不需要写 reward function。

先做 Medical SFT 会遇到什么问题：用 `medical-o1-reasoning-SFT-zh` 对 `Qwen/Qwen3.5-4B` 做 SFT，医疗评测提高了，但 C-Eval 通用能力从 `81.67%` 掉到 `69.33%`——**领域能力学进去了，通用能力被明显破坏**。

所以真正想研究的是：

> 能不能让一个 Medical Teacher 教 Student 医疗能力，同时让原始 Base Model 充当通用能力锚点，最后得到一个医疗能力和通用能力都比 Base 更好的模型？

两套方案：
1. **SAR-OPD（Staged Anchor-Restoration OPD）**：先做 Medical OPD，再用 Base Teacher 分阶段恢复通用能力。
2. **IDT-OPD（Interleaved Dual-Teacher OPD）**：同一个训练循环里，Medical Teacher 和 Base Teacher 按 step 交替指导同一个 Student。

## 先看最终结果

统一评测口径（固定两套测试集，不同阶段可直接比较）：

| 能力 | 评测集 | 样本数 | 输出预算 | 指标 |
| --- | --- | ---: | ---: | --- |
| 医疗能力 | MedQA-zh 4 options | 600 | 1024 tokens | Accuracy |
| 通用能力 | C-Eval non-med | 300 | 8192 tokens | Accuracy |

关键 checkpoint：

| 模型 / Checkpoint | MedQA-zh（600 题） | C-Eval non-med（300 题） |
| --- | ---: | ---: |
| 4B Base | 72.17% `433/600` | 81.67% `245/300` |
| Medical SFT epoch 3 | 79.00% `474/600` | 69.33% `208/300` |
| Medical OPD step 300 | 80.00% `480/600` | 73.00% `219/300` |
| **SAR-OPD step 300** | **84.33% `506/600`** | **84.67% `254/300`** |
| IDT-OPD step 100 | 79.17% `475/600` | 81.67% `245/300` |
| IDT-OPD step 200 | 76.50% `459/600` | **86.00% `258/300`** |

三个有意思的现象：
1. Medical SFT 把医疗准确率从 `72.17%` 提到 `79.00%`，但 C-Eval 同时掉了 `12.34` 个百分点——只看领域 benchmark 会忽略这种能力交换。
2. SAR-OPD 最终 MedQA-zh `84.33%`（比 Base 高 `12.17` pp），C-Eval `84.67%`（比 Base 高 `3.00` pp），综合最好。
3. IDT-OPD 没有"所有指标持续上涨"的终点，形成一条能力 trade-off 曲线——**多 Teacher 训练里，选 checkpoint 和早停比把训练跑到最后更重要**。

## 数据准备

三类数据，全部 prompt-only distillation（监督信号来自 Teacher 分布，不是数据集答案）：

| 数据 | 用途 | 训练时使用的字段 |
| --- | --- | --- |
| `FreedomIntelligence/medical-o1-reasoning-SFT` 中文数据 | Medical SFT、Medical OPD prompt pool | SFT 用 `question + complex_cot + response`；OPD 只用 `question` |
| `bigbio/med_qa` 的 MedQA-zh 4 options | 医疗能力评测 | 只做 held-out evaluation |
| `ceval/ceval-exam` 精选 8 个 non-med subset | Base-anchor OPD、通用能力评测 | 只用题目和选项，忽略 `answer_idx` |

C-Eval 先按 `80%/20%` 划分 OPD train pool 和 held-out test pool，再固定抽 300 道题。为减少医疗领域重叠，排除 `basic_medicine`、`clinical_medicine`、`physician`、`veterinary_medicine`、高中/初中生物，保留 8 个非医疗 subset（computer_network、college_programming、advanced_mathematics、discrete_mathematics、college_physics、logic、chinese_language_and_literature、college_economics）。

刻意保留的边界：
- MedQA-zh 600 道测试题不进任何训练；C-Eval held-out test 不进 OPD
- C-Eval train pool 的 `answer_idx` 训练时明确忽略
- Medical OPD 不读 `complex_cot` 和 `response`，只读 `question`
- Teacher 不生成训练答案，只给 Student 实际生成的 completion 算 logprobs

## 第一步：训练 Medical Teacher

两套方案共用同一个 Medical Teacher。`02-medical-sft.py` 在中文 medical-o1-reasoning-SFT 上训练 `Qwen/Qwen3.5-4B`，把 `complex_cot` 与 `response` 整理成 `<think>...</think>\n\n{response}` 格式。

SFT 时 system/user prompt 只作上下文不参与 loss，assistant completion 和 EOS 才有非零权重：

```python
tokens = prompt_tokens + assistant_tokens
weights = [0.0] * len(prompt_tokens) + [1.0] * len(assistant_tokens)

datum = trio.Datum(
    model_input=trio.ModelInput.from_ints(tokens[:-1]),
    loss_fn_inputs={
        "target_tokens": np.asarray(tokens[1:], dtype=np.int32),
        "weights": np.asarray(weights[1:], dtype=np.float32),
    },
)
```

训练 3 个 epoch 的评测结果：

| Checkpoint | MedQA-zh（600 题） | C-Eval non-med（300 题） |
| --- | ---: | ---: |
| 4B Base | 72.17% | 81.67% |
| Medical SFT epoch 1 | 77.67% | 71.67% |
| Medical SFT epoch 2 | **79.17%** | 69.33% |
| Medical SFT epoch 3 | 79.00% | 69.33% |

医疗上去了，C-Eval 从 `81.67%` 掉到 `69.33%`。统一选 epoch 3 的 checkpoint 冻结作 Medical Teacher。

两类保存路径不能混用：

| 路径类型 | 用途 |
| --- | --- |
| `trio://.../sampler_weights/...` | 推理、评测、作为冻结 Teacher |
| `trio://.../training_states/...` | 恢复 TrainingClient 继续训练 |

## 方案一：SAR-OPD，分阶段锚点恢复

![SAR-OPD 流程](images/SAR-OPD.png)

想法很直接：先让 Student 专心学医疗能力，再用原始 Base Model 把通用能力拉回来。三个阶段：

```text
Stage 1: Qwen3.5-4B --Medical SFT--> Medical Teacher

Stage 2: Fresh 4B Student --Medical Teacher OPD--> Medical OPD Student

Stage 3: Medical OPD Student --4B Base Teacher OPD--> SAR-OPD Student
```

### Stage 2：fresh Student 学 Medical OPD

不从 SFT 权重继续，而是重新从 `Qwen/Qwen3.5-4B` 创建 fresh LoRA Student。每步流程与 Task 5 的 General OPD 一致：导出 sampler → student 采样 → teacher 对同一条 `prompt + completion` 算 logprobs → reverse-KL advantage → PPO 更新。

```text
Student: Qwen/Qwen3.5-4B fresh LoRA
Teacher: Medical SFT epoch 3
Steps: 300 | Batch size: 4 | Group size: 4
Max completion tokens: 2048 | Learning rate: 4e-5 | Loss: PPO
```

300 step 后医疗 `72.17% → 80.00%`，但 C-Eval 只有 `73.00%`——通用能力还没回到 Base 水平，继续第三阶段。

### Stage 3：Base Teacher 恢复通用能力

把 Medical OPD step 300 的完整 Train state 恢复成新的 TrainingClient，原始 `Qwen/Qwen3.5-4B` 作冻结 Teacher，训练 prompt 换成 C-Eval non-med（不读 `answer_idx`）。目标是让 Student 重新靠近原始 Base 在通用问题上的 token 分布——Base Model 当 anchor，所以叫 Base-anchor C-Eval OPD。

```text
Student initialization: Medical OPD step 300 Train state
Teacher: original Qwen/Qwen3.5-4B
Steps: 300 | Learning rate: 5e-6（从 4e-5 降下来）| Checkpoint: every 50 steps
```

学习率降一个量级，因为这一阶段更像能力恢复和细调，不希望一次更新把刚学到的医疗能力冲掉。

### SAR-OPD 结果

![SAR-OPD 能力恢复轨迹](images/sar_opd_analysis.png)

| 阶段 / Checkpoint | MedQA-zh | C-Eval non-med |
| --- | ---: | ---: |
| Medical OPD step 300（第三阶段 step 0） | 80.00% | 73.00% |
| Base-anchor OPD step 50 | 84.17% | 76.67% |
| Base-anchor OPD step 150 | 83.00% | 80.33% |
| **Base-anchor OPD step 300** | **84.33%** | **84.67%** |

C-Eval 恢复趋势清楚：`73.00% → 84.67%`，整体越过 Base 的 `81.67%`。更意外的是 MedQA-zh：第三阶段没用医疗问题、Teacher 是原始 Base，医疗准确率反而从 `80.00%` 升到 `84.33%`——**恢复通用分布和保持医疗能力不一定零和**。但这只是一次训练结果，学习率、prompt、生成预算、checkpoint 方差都可能影响数值，不能直接推断成普遍规律。

最终选择：

```text
trio://run_1vbwh91n5le5/sampler_weights/opd-ceval-async-qwen35-4b-base-anchor-ppo-steps300-step000300

MedQA-zh:       72.17% -> 84.33%  (+12.17 pp)
C-Eval non-med: 81.67% -> 84.67%  (+3.00 pp)
```

## 方案二：IDT-OPD，交替双教师训练

![IDT-OPD 流程](images/IDT-OPD.png)

SAR-OPD 工程流程长（训练 SFT Teacher → Medical OPD → 保存恢复 Train state → Base-anchor OPD）。于是试另一种设计：**同一个 fresh Student 在一条训练循环里同时接受两个 Teacher 的监督**，固定 `1:1` 调度：

```text
Medical -> C-Eval -> Medical -> C-Eval -> ...
```

Medical step 用 Medical SFT epoch 3 作 Teacher；C-Eval step 用原始 4B Base 作 Teacher。两种 step 共用同一个 LoRA Student、同一个 TrainingClient、同一份 Adam state、同一个全局 step。

调度实现：

```python
def build_task_schedule(args):
    return (
        ("medical",) * args.medical_steps_per_cycle
        + ("ceval",) * args.ceval_steps_per_cycle
    )

task = schedule[step % len(schedule)]
```

再给两种任务分别维护 task step（`{"medical": 0, "ceval": 0}`），各自按自己的进度取 batch，不因全局 step 交替而跳过一半数据。

```text
Schedule: Medical 1 step + C-Eval 1 step
Global steps: 600 = M300 + C300 | Learning rate: 1e-5 | Loss: PPO
```

每 100 个全局 step，Medical 和 C-Eval 实际各完成 50 个 optimizer step——step 200 对应 `M100 + C100`。

### IDT-OPD 结果

![IDT-OPD Pareto frontier](images/idt_opd_analysis.png)

| Checkpoint | 任务进度 | MedQA-zh | C-Eval non-med |
| --- | --- | ---: | ---: |
| **IDT-OPD step 100** | `M50 + C50` | **79.17%** | 81.67% |
| **IDT-OPD step 200** | `M100 + C100` | 76.50% | **86.00%** |
| IDT-OPD step 600 | `M300 + C300` | 75.00% | 82.00% |

step 100 偏医疗（C-Eval 保持 Base 水平），step 200 偏通用（C-Eval 全场最高 `86.00%`，相对 Base 两项都 +4.33 pp）。训练到 step 600 没有继续提高——固定 1:1 调度不会自动收敛到越来越好的平衡点。最重要的结果不是"最后一步多少"，而是 step 100 / step 200 两个 **Pareto 有效 checkpoint**。

## 两套方案怎么选

| 对比项 | SAR-OPD | IDT-OPD |
| --- | --- | --- |
| 训练结构 | 分阶段顺序训练 | 双 Teacher 按 step 交替 |
| Teacher 使用 | 先 Medical 再 Base | 交替 |
| 最佳 MedQA-zh | **84.33%** | 79.17% |
| 最佳 C-Eval | 84.67% | **86.00%** |
| 主要优点 | 综合效果最好，恢复过程清楚 | 结构统一，易扩展任务比例和更多 Teacher |
| 主要难点 | 流程长，要正确保存/恢复 Train state | 对 schedule、学习率、早停敏感 |
| 适合场景 | 追求最终综合性能 | 多领域、多 Teacher、Pareto 探索 |

这轮实验选最终模型：SAR-OPD step 300。IDT-OPD 的意义在结构——今天两个 Teacher，以后可以扩展成代码、数学、Agent tool-use 多个 Teacher，用调度比例控制能力侧重。但 Teacher 多了问题也更复杂：tokenizer 必须兼容、prompt 要对齐、调度比例要调、optimizer state 会把不同任务的更新历史混在一起——**更灵活不等于天然更稳定**。

## 运行命令

```bash
uv sync
trio login
cp experiments/medical-opd/.env.example experiments/medical-opd/.env  # 填 PYTRIO_API_KEY

# 1. 下载数据
uv run python experiments/medical-opd/00-download-dataset.py

# 2. Medical SFT Teacher（记录 epoch 3 的 sampler_weights 路径）
uv run python experiments/medical-opd/02-medical-sft.py --num-epochs 3 --batch-size 16 --max-length 2048 --swanlab-mode online

# 3. Medical OPD（SAR-OPD Stage 2）
uv run python experiments/medical-opd/03-medical-opd-async.py \
  --teacher-model-path YOUR_SFT_SAMPLER_WEIGHTS_PATH \
  --steps 300 --batch-size 4 --group-size 4 --max-tokens 2048 \
  --learning-rate 4e-5 --save-every-steps 300 --swanlab-mode online

# 4. SAR-OPD Stage 3：Base-anchor（必须传 Train state，不能传 sampler_weights 路径）
uv run python experiments/medical-opd/04-ceval-opd-async.py \
  --student-state-path YOUR_MEDICAL_OPD_TRAIN_STATE_PATH \
  --steps 300 --batch-size 4 --group-size 4 --max-tokens 2048 \
  --learning-rate 5e-6 --save-every-steps 50 --swanlab-mode online

# 5. IDT-OPD（1:1 调度；试 2:1 改 --medical-steps-per-cycle 2 --ceval-steps-per-cycle 1）
uv run python experiments/medical-opd/05-interleaved-multi-teacher-opd.py \
  --medical-teacher-model-path YOUR_SFT_SAMPLER_WEIGHTS_PATH \
  --steps 600 --medical-steps-per-cycle 1 --ceval-steps-per-cycle 1 \
  --batch-size 4 --group-size 4 --max-tokens 2048 \
  --learning-rate 1e-5 --save-every-steps 50 --swanlab-mode online

# 6. 评测
uv run python experiments/medical-opd/01-eval-medical.py --model YOUR_SAMPLER_WEIGHTS_PATH --max-tokens 1024 --concurrency 16
uv run python experiments/medical-opd/01-eval-ceval.py --model YOUR_SAMPLER_WEIGHTS_PATH --max-tokens 8192 --concurrency 16
```

IDT-OPD 的 checkpoint 最好保存在完整调度周期结束后：`1:1` 周期长度 2 → 保存间隔取 2 的倍数；`2:1` 周期长度 3 → 取 3 的倍数。

## 训练指标怎么看

| 指标 | 含义 |
| --- | --- |
| `opd/reverse_kl_mean` | Student 与 Teacher 在采样 token 上的平均 logprob 差 |
| `opd/reverse_kl_std` | token 级 reverse KL 的离散程度 |
| `data/datums` | 当前 step 实际进入训练的 completion 数 |
| `data/completion_tokens_per_second` | 整步 OPD 吞吐（含采样、teacher logprob、forward/backward、optim、sampler refresh） |
| `trainer/*` | PyTRIO 返回的 PPO loss 等训练指标 |

IDT-OPD 额外把 Medical/C-Eval 指标分开记录（`medical/*`、`ceval/*`、`train/medical_ratio` 等）。**reverse KL 下降只表示 Student 更接近当前 Teacher，不代表 benchmark 一定提高**；IDT-OPD 有两个目标不同的 Teacher，单独看 loss 或 KL 很难判断能力平衡，要定期存 checkpoint 用独立评测集验证。

## 实验边界

- 每套方案只有一条训练轨迹，没有多随机种子均值方差，`84.33%` 可能包含 checkpoint 波动
- 两套方案学习率不同（`4e-5` / `5e-6` / `1e-5`），结果差异不能全部归因于"顺序 vs 交替"
- 没有系统消融 `group_size`、`kl_penalty_coef`、PPO vs importance sampling、调度比例；`1:1` 不代表最优
- MedQA-zh 和 C-Eval 都是选择题 benchmark，不能代表真实临床问答安全性，也不能解释成可用于医疗诊断

## 我的总结

这次实验最初只是想给 4B 模型加点中文医疗能力，真正遇到的问题却是**领域增强和通用能力遗忘之间的平衡**。

OPD 最有意思的地方：它不只是"大模型压缩到小模型"的蒸馏方法。只要 Teacher 和 Student 能在同一条 token 轨迹上对齐 logprobs，就可以让不同 Teacher 分别代表不同能力，再决定 Student 什么时候、在哪类 prompt 上向谁学习。

## 参考资料

- [GKD: On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)
- [MiniLLM: Knowledge Distillation of Large Language Models](https://arxiv.org/abs/2306.08543)
- [HuatuoGPT-o1](https://arxiv.org/abs/2412.18925)
- [MedQA](https://arxiv.org/abs/2009.13081) · [C-Eval](https://arxiv.org/abs/2305.08322)