# Task 8｜学习复盘与总结

2026-12-27 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

## 学习路径回顾

```text
Task 1  环境配置与启动踩坑（uv / PyTRIO / SwanLab）
Task 2  损失函数基础（Importance Sampling / PPO / CISPO）
Task 3  本地跑 GRPO（RTX 5080）
Task 4  Vision GRPO（多模态，看图做几何题）
Task 5  General OPD（reverse KL 蒸馏 + 同步/异步对比）
Task 6  Medical OPD（SAR-OPD / IDT-OPD 多能力平衡）
Task 7  Search-R1（Agentic RL，多轮搜索）
```

一条主线：**先懂 loss（Task 2）→ 单轮 RL（Task 3/4）→ 蒸馏换信号源（Task 5/6）→ 多轮 Agentic RL（Task 7）**。

## 每个阶段的核心收获

### 阶段一：环境与基础概念（Task 1）

- PyTRIO 把训练拆成"本地写算法 + 云端跑训练"，按 token 计费，显卡空转不收钱——天然适合 Agentic RL 这种"环境交互长、有效训练短"的任务
- 第一个坑就是余额不足（`billing_insufficient_balance`），后来干脆转本地 5080 跑通全链路

### 阶段二：损失函数（Task 2）

三个变量贯穿后面所有章节：

- `advantage`：定方向（组内相对 reward，正推高负压低）
- `sampling_logprobs`：定基准（采样时刻的历史快照）
- `target_logprobs`：定目标（当前模型的实时偏好）
- `ratio = exp(target - sampling)`：衡量偏好变化率，修正"旧数据训新模型"的偏差

PPO 给 ratio 加 clip 防止一步冲太远；CISPO 把 clip 后的 ratio detach 成固定砝码，真正优化 logprob。

### 阶段三：GRPO 与多模态（Task 3/4）

- 同题采一组回答，advantage = reward - 组内平均；全对或全错的组没有信号（degenerate group）
- 本地跑通的关键：LoRA + gradient checkpointing 把显存压进 16GB；`USE_HUB_KERNELS=NO` 绕过 transformers 5.x 的 kernels 远程 trust 校验
- Vision GRPO 多了图片编码（`expected_tokens` 必须与远端视觉 token 计数一致）和 format reward

### 阶段四：OPD 蒸馏（Task 5/6）

- 信号源从 reward 换成 teacher logprob：`reverse_kl = student_logprob - teacher_logprob`，`advantage = -β · reverse_kl`
- teacher 不重新生成答案，只对 student 的同一条轨迹算 logprob——token 级对齐是 OPD 的命门
- Medical OPD 的启发：**领域增强和通用能力遗忘是一对矛盾**，SAR-OPD（先学后恢复）综合最好，IDT-OPD（交替双教师）给出 Pareto checkpoint——多 Teacher 训练里选 checkpoint 比跑到最后更重要

### 阶段五：Search-R1（Task 7）

- 搜索从固定步骤变成模型可选动作，"推理与搜索交替"学进参数
- 三个关键设计：轨迹搜索后分叉（num_samples 8→1 并发）、纯 outcome reward 防 reward hacking、**observation mask 置零**（环境状态不是模型动作，不进 loss）
- Agentic RL 特有变量：环境质量本身影响实验——reward 下跌先查 `search/error_rate`，再怀疑策略

## 踩过的坑汇总

| 坑 | 场景 | 解决 |
| --- | --- | --- |
| PyTRIO 余额不足 | 启动训练报 `billing_insufficient_balance` | 充值；或本地 5080 跑通链路 |
| transformers 5.x kernels 校验 | Qwen3.5 线性注意力加载报 trust 错误 | `USE_HUB_KERNELS=NO` 回退 PyTorch 实现 |
| ModelScope SDK 不兼容 | `MsDataset.load` 报 `verification_mode` 错误 | 改用 URL 下载 parquet + datasets 本地读取 |
| teacher logprob 对齐 | completion 首 token 由最后 prompt 位置预测 | 从 `len(prompt)-1` 切到 `len(all_ids)-1` |
| 多行命令跨平台 | bash 用 `\`，PowerShell 用反引号 | 命令写成一行 |
| `trio` 不是 `pytrio` | 登录命令报找不到 | `uv run trio login`；粘贴 key 不回显是正常的 |

## 关键概念怎么一环扣一环

```text
importance sampling（Task 2）
  └─ ratio 修正旧数据训新模型的偏差
       └─ GRPO 的 advantage 来自组内 reward（Task 3）
            └─ OPD 把 reward 换成 teacher logprob（Task 5）
                 └─ 多 Teacher 交替 = 多能力调度（Task 6）
                      └─ Search-R1 把单轮问答扩成多轮轨迹（Task 7）
                           └─ observation mask = "只训练模型生成的 token"的具象化
```

一句话总结这条线：**reward 怎么来（GRPO/OPD）→ 信号乘在哪些 token 上（loss mask）→ 模型在什么环境里行动（Agentic RL）**。

## 下一步计划

- [ ] 把 Search-R1 用 Wikipedia 免密钥后端跑一遍（不花搜索费）
- [ ] 试 GSPO（sequence 级重要性比率）对比 token 级 GRPO
- [ ] 给 local-opd 加真正的异尺寸 teacher（本地只有 4B，云端充值后可试 27B）
- [ ] 整理一份"从零复现一篇 Agentic RL 论文"的通用 checklist

## 写在最后

这次学习最大的体会：**框架越轻，越看得清算法本身**。verl/veRL 很强，但学习阶段先被 infra 吃掉注意力；PyTRIO -style 的"本地写算法 + 云端跑训练"让我能把时间花在 reward、advantage、loss mask 这些真正的核心问题上。

论文里最核心的内容往往只有几行公式——GRPO 的 advantage、OPD 的 reverse KL、Search-R1 的 token mask，都是几行代码的事。剩下的复杂度大多来自基础设施，而基础设施是可以替换的。