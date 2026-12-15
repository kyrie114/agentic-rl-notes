# Task 2｜强化学习基础：损失函数篇

2026-12-15 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

![三种 RL loss 的卡通解释](images/rl_losses_cartoon_cover.png)

- 左边：Importance Sampling。模型走过一串 token，有的选择被奖励，有的选择被惩罚；loss 的工作就是把好选择的概率推高，把坏选择的概率压低。
- 中间：PPO。模型不能因为一次奖励就猛冲，clip 像限速门，防止一步改太大。
- 右边：CISPO。clip 后的 ratio 像一个固定砝码，只调节梯度大小；真正被优化的是当前 token 的 `logprob`。

很多人第一次看强化学习 loss，会有一个很自然的困惑：监督学习的 loss 我能理解，答案对不上就惩罚；可强化学习里，模型自己生成了一段话，后面才拿到一个 reward，那 loss 到底在优化什么？

## 理解 RL loss 的三个变量

强化学习里的很多 loss，本质是在做一件事：如果某些 token 后来被证明对结果有帮助，就让模型下次更容易生成它们；如果某些 token 拖了后腿，就让模型下次少生成它们。

拆开之后是三个变量：

- `advantage`：这一步是好是坏。
- `sampling_logprobs`：生成答案时，采样模型当时有多喜欢这个 token。
- `target_logprobs`：训练时，当前模型现在有多喜欢这个 token。

### advantage：reward 相对组内平均的偏差

GRPO 对同一道题采一组回答（比如 4 条），算组内平均 reward，每条回答的 advantage = 自己的 reward - 平均。

| 回答 | reward | advantage |
|---|---|---|
| 答对 | 1 | 1 - 0.75 = +0.25 |
| 答对 | 1 | +0.25 |
| 答错 | 0 | 0 - 0.75 = -0.75 |
| 答对 | 1 | +0.25 |

正数推高（比平均好，鼓励），负数压低（比平均差，惩罚）。用组内平均而不是绝对 reward，是为了把"绝对分数"变成"相对分数"，让有难有易的题信号最强。

### sampling_logprobs 与 target_logprobs：两个时刻的"喜欢程度"

训练是动态过程，模型每一步都在变，所以存在两个时间点：

- **采样时刻**：模型用当时的权重生成回答，`sampling_logprobs` 记录生成这一刻模型有多想选这个 token。它是这条回答的"出生证明"。
- **训练时刻**：模型已更新过几次，`target_logprobs` 是"现在的我"对同一个 token 的实时偏好。

**历史快照**：`sampling_logprobs` 是生成那一刻拍下的照片，之后模型怎么变它都不变，被冻结保存下来当基准；`target_logprobs` 每次训练实时重算。

同一个 token，两个时刻的偏好不同——旧模型觉得概率 0.5，新模型现在觉得 0.8。直接拿旧数据硬训新模型会有偏差，所以要用比率修正。

### 为什么要取 exp

代码里存的是 logprob（对数概率），不是原始概率。概率相除不能直接拿 logprob 相除，要借助 log 和 exp 的互逆关系：

```
ratio = p_θ / p_old = exp(log p_θ) / exp(log p_old)
      = exp(target_logprobs - sampling_logprobs)
```

数值例子：采样模型概率 0.5（logprob ≈ -0.693），当前模型概率 0.8（logprob ≈ -0.223），ratio = exp(0.470) ≈ 1.6，等于 0.8 / 0.5。用 log 存是为了数值稳定：概率接近 0 时直接算会下溢，log 空间里是有限的小负数。

### 一句话总结

```
advantage:           定方向（推还是压）
sampling_logprobs:   定基准（历史快照，修正采样偏差）
target_logprobs:     定目标（当前模型要往哪调）
ratio = exp(target_logprobs - sampling_logprobs)  衡量偏好变化率
```