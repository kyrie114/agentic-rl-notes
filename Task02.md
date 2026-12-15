# Task 2｜强化学习基础：损失函数篇

2026-12-15 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

![三种 RL loss 的卡通解释](images/rl_losses_cartoon_cover.png)

- 左边：Importance Sampling。模型走过一串 token，有的选择被奖励，有的选择被惩罚；loss 的工作就是把好选择的概率推高，把坏选择的概率压低。
- 中间：PPO。模型不能因为一次奖励就猛冲，clip 像限速门，防止一步改太大。
- 右边：CISPO。clip 后的 ratio(重要性采样比率) 像一个固定砝码，只调节梯度大小；真正被优化的是当前 token 的 `logprob`。

## 理解 RL loss 的三个变量

强化学习里的很多 loss，本质是在做一件事：
>如果某些 token 后来被证明对结果有帮助，就让模型下次更容易生成它们；如果某些 token 拖了后腿，就让模型下次少生成它们。

拆开之后是三个变量：

- `advantage`：优势，一次回答的reward相较于组内的平均水平来衡量的，大于0就是好点，反之同理，衡量这一步是好是坏。
- `sampling_logprobs`：采样对数概率，生成答案时，采样模型当时有多喜欢这个 token。
- `target_logprobs`：目标对数概率，训练时，当前模型现在有多喜欢这个 token。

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

### 为什么会有"新"有"旧"：采样和训练的时间线

"新"和"旧"不是绝对的，是相对某一步训练而言的。模型每训练一步权重就更新一次，对每个 token 的偏好也跟着变：

```
第 0 步：模型 M0
第 1 步：更新后变成 M1
第 2 步：更新后变成 M2
...
```

M0、M1、M2 是同一个模型的不同版本，就像同一个人不同年龄的照片。

每一步训练里，两件事按顺序发生：

```
第 N 步：
  ① 采样：用 M_N 生成一条回答，存下 M_N 的 logprob（sampling_logprobs）
  ② 训练：用这条回答更新模型 → M_N 变成 M_{N+1}
```

采样在前，训练在后。所以"采样时的模型"（M_N）和"训练完后的模型"（M_{N+1}）不是同一个版本。

- **旧数据**：第 N 步采样出来的那条回答（连同 M_N 的 logprob）
- **新模型**：第 N+1 步（或更往后）正在被训练的模型 M_{N+1}

"拿旧数据训练新模型" = 用 M_N 时刻采的回答，去更新 M_{N+1}（甚至 M_{N+5}）的模型。训练要跑很多步，实际是采一批数据反复用好几步去训，于是就会出现：数据是 M_N 采的，但模型已经练到 M_{N+3} 了。

为什么这样会有偏差：同一个 token，M_N 和 M_{N+3} 的偏好不一样。如果不修正，直接用 M_N 采的数据去训 M_{N+3}，等于默认"M_{N+3} 对 8 的偏好还是 0.5"，可它现在是 0.8 了。这个错位就是偏差，会让训练不稳。

比率修正就是消除这个错位：`ratio = exp(target - sampling) = 0.8 / 0.5 = 1.6`，告诉训练"相对于采样那一刻，当前模型对 8 的偏好涨了 1.6 倍"，把数据按这个比率折算，旧数据就能正确用到新模型上。

### Importance Sampling 公式

Importance Sampling 最直接。它问的是：当前模型和采样模型对同一个 token 的概率比例是多少？

```math
\mathcal{L}_{\text{IS}}(\theta) = -\mathbb{E}_{x\sim q}\Bigl[\frac{p_\theta(x)}{q(x)}A(x)\Bigr]
```

公式里每个符号的含义：

- `p_θ(x)`：当前模型（target）给 token x 的概率，对应 `exp(target_logprobs)`
- `q(x)`：采样模型（old policy）给 token x 的概率，对应 `exp(sampling_logprobs)`
- `p_θ(x) / q(x)`：就是重要性采样比率 ratio，当前偏好 ÷ 采样时偏好
- `A(x)`：advantage，这个 token 是好是坏
- `E_{x∼q}[...]`：对采样分布里的 token 求期望（把所有 token 的贡献平均）
- 前面的负号：因为优化器默认最小化 loss，而我们真正想最大化 `ratio * advantage`

实现时把概率比例写成 `exp(target_logprobs - sampling_logprobs)`，代码里加负号：

```python
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
loss = -(prob_ratio * advantages).sum()
```

- advantage 是正的 → 这个 token 有用，训练推高它的概率
- advantage 是负的 → 这个 token 没用，训练压低它的概率

负号只是因为优化器默认最小化 loss。真正想最大化的是 `ratio * advantage` 这个目标。

### 为什么要取 exp

代码里存的是 logprob（对数概率），不是原始概率。概率相除不能直接拿 logprob 相除，要借助 log 和 exp 的互逆关系：

```
ratio = p_θ / p_old = exp(log p_θ) / exp(log p_old)
      = exp(target_logprobs - sampling_logprobs)
```

数值例子：采样模型概率 0.5（logprob ≈ -0.693），当前模型概率 0.8（logprob ≈ -0.223），ratio = exp(0.470) ≈ 1.6，等于 0.8 / 0.5。用 log 存是为了数值稳定：概率接近 0 时直接算会下溢，log 空间里是有限的小负数。

注意：公式代入的是 logprob（-0.223 和 -0.693），不是概率（0.8 和 0.5）。结果等于概率之比，是 log 和 exp 互逆关系在起作用：

```
exp(target_logprobs - sampling_logprobs)
= exp(log(0.8) - log(0.5))        ← 把 logprob 还原回 log 形式
= exp(log(0.8 / 0.5))             ← log 相减 = log 除法（log(a) - log(b) = log(a/b)）
= 0.8 / 0.5                      ← exp 和 log 抵消
= 1.6
```

关键数学性质：`log(a) - log(b) = log(a/b)`，`exp(log(x)) = x`。所以 `exp(target_logprobs - sampling_logprobs)` 数学上必然等于"当前概率 / 采样概率"。公式用 logprob 是为了数值稳定，结果却和直接用概率相除完全一致。

| 步骤 | 内容 |
|---|---|
| 代码里存的 | logprob：-0.693（旧）、-0.223（新） |
| 公式代入 | `exp(-0.223 - (-0.693)) = exp(0.470) ≈ 1.6` |
| 数学等价 | `exp(log(0.8) - log(0.5)) = 0.8 / 0.5 = 1.6` |
| 为什么用 log 存 | 概率接近 0 时直接算会下溢，log 空间里是有限的小负数 |

### PPO：给 ratio 加 clip，防止一步冲太远

PPO 解决的是另一个问题：如果 ratio 太大，模型可能一次更新就走太远。所以 PPO 给 ratio 加了一个 clip：

```math
\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_{x \sim q}\left[\min\left(\frac{p_\theta(x)}{q(x)} \cdot A(x), \text{clip}\left(\frac{p_\theta(x)}{q(x)}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\right) \cdot A(x)\right)\right]
```

公式里每个符号的含义：

- `p_θ(x) / q(x)`：还是重要性采样比率 ratio
- `clip(ratio, 1-ε_low, 1+ε_high)`：把 ratio 限制在 `[1-ε_low, 1+ε_high]` 区间内，比如 `[0.8, 1.2]`
- `min(...)`：在"未裁剪的 ratio × advantage"和"裁剪后的 ratio × advantage"里取**更小**的那个
- `A(x)`：advantage
- 负号：优化器最小化 loss

核心直觉：比如一个 token 的 advantage 很高，ratio 已经到了 `1.8`，说明当前模型已经比采样时更喜欢它很多。PPO 不会继续按 `1.8` 的力度推，而是把它限制到比如 `1.2`。**可以学习，但别一步冲太远。**

注意 `min` 不是随便取小，而是在做保守更新：取两者中更保守（更新力度更小）的那个，防止策略更新过猛。

### CISPO：clip ratio 当固定砝码，真正优化 logprob

CISPO 和 PPO 的区别更细一点：

- PPO 是 clip **objective**（裁剪整个目标）
- CISPO 是 clip **ratio**，然后把这个 ratio 当成固定系数，去乘 `logprob * advantage`

```math
\mathcal{L}_{\text{CISPO}}(\theta) = -\mathbb{E}_{x \sim q}\left[\textbf{sg}\left( \text{clip}\left(\frac{p_\theta(x)}{q(x)}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\right) \right) \cdot \log p_\theta(x) \cdot A(x)\right]
```

公式里每个符号的含义：

- `clip(ratio, 1-ε_low, 1+ε_high)`：ratio 同样被限制在区间内
- `sg(...)`：即 `detach`，表示括号里的 clipped ratio **不再参与梯度回传**，只作为一个固定权重
- `log p_θ(x)`：当前模型给这个 token 的对数概率，**真正被优化的是它**
- `A(x)`：advantage

最关键的是 `detach`：clipped ratio 不走梯度，只当固定权重。所以 CISPO 可以理解成：**给每个 token 的学习力度加一个上限，但不直接把某些 token 的梯度剪没。** 真正被优化的是 `target_logprob`。

### 一句话比较

| Loss | 人话比喻 | 核心动作 | 最容易误解的点 |
|---|---|---|---|
| Importance Sampling | 按功劳发奖金 | `ratio * advantage` | loss 可能为负，这是因为代码在最小化负目标 |
| PPO | 奖金有预算上限 | `min(unclipped, clipped)` | `min` 不是随便取小，而是在做保守更新 |
| CISPO | 给学习力度挂固定砝码 | `detach(clipped_ratio) * logprob * advantage` | `.detach()` 后 ratio 不走梯度，主要是 `logprob` 在被优化 |

更短的总结：

```text
IS:    有用就提高概率，没用就降低概率；ratio 负责修正采样偏差。
PPO:   还是这么做，但 ratio 不能太离谱，防止策略更新过猛。
CISPO: ratio 也会被 clip，但 clip 后只当固定权重，真正优化 logprob。
```

### 一句话总结

```
advantage:           定方向（推还是压）
sampling_logprobs:   定基准（历史快照，修正采样偏差）
target_logprobs:     定目标（当前模型要往哪调）
ratio = exp(target_logprobs - sampling_logprobs)  衡量偏好变化率
```