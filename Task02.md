# Task 2｜强化学习基础：损失函数篇

2026-12-15 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

![三种 RL loss 的卡通解释](images/loss-functions/rl_losses_cartoon_cover.png)

## 我的困惑

很多人第一次看强化学习 loss 都会问：监督学习的 loss 我能理解，答案对不上就惩罚；可强化学习里，模型自己生成了一段话，后面才拿到一个 reward，那 loss 到底在优化什么？

我的理解是，先不要把它想成复杂公式。强化学习里的很多 loss，本质是在做一件事：

> 如果某些 token 后来被证明对结果有帮助，就让模型下次更容易生成它们；如果某些 token 拖了后腿，就让模型下次少生成它们。

这件事拆开之后，就会出现三个变量：

- `advantage`：这一步是好是坏。
- `sampling_logprobs`：生成答案时，采样模型当时有多喜欢这个 token。
- `target_logprobs`：训练时，当前模型现在有多喜欢这个 token。

用这三个东西，就能理解 Importance Sampling、PPO 和 CISPO 的区别。

## 1. Importance Sampling

Importance Sampling 最直接。它问的是：当前模型和采样模型对同一个 token 的概率比例是多少？

```math
\mathcal{L}_{\text{IS}}(\theta) = -\mathbb{E}_{x\sim q}\Bigl[\frac{p_\theta(x)}{q(x)}A(x)\Bigr]
```

实现时再把概率比例写成 `exp(target_logprobs - sampling_logprobs)`，并因为优化器最小化 loss，所以代码里加负号：

```python
prob_ratio = torch.exp(target_logprobs - sampling_logprobs)
loss = -(prob_ratio * advantages).sum()
```

- advantage 为正 → 这个 token 有用，训练推高它的概率。
- advantage 为负 → 这个 token 没用，训练压低它的概率。

负号只是因为优化器默认最小化 loss。真正想最大化的是 `ratio * advantage`。

## 2. PPO

PPO 解决另一个问题：ratio 太大时，模型可能一次更新就走太远。

所以 PPO 给 ratio 加了 clip：

```math
\mathcal{L}_{\text{PPO}}(\theta) = -\mathbb{E}_{x \sim q}\left[\min\left(\frac{p_\theta(x)}{q(x)} \cdot A(x), \text{clip}\left(\frac{p_\theta(x)}{q(x)}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\right) \cdot A(x)\right)\right]
```

比如 advantage 很高、ratio 已到 `1.8`，说明当前模型比采样时更喜欢它很多。PPO 不按 `1.8` 的力度推，而是限制到比如 `1.2`。核心直觉：**可以学习，但别一步冲太远**。

## 3. CISPO

CISPO 和 PPO 的区别更细：

- PPO 是 clip **objective**。
- CISPO 是 clip **ratio**，然后把 ratio 当固定系数去乘 `logprob * advantage`。

```math
\mathcal{L}_{\text{CISPO}}(\theta) = -\mathbb{E}_{x \sim q}\left[\textbf{sg}\left( \text{clip}\left(\frac{p_\theta(x)}{q(x)}, 1-\epsilon_{\text{low}}, 1+\epsilon_{\text{high}}\right) \right) \cdot \log p_\theta(x) \cdot A(x)\right]
```

最关键的是 `detach`：clipped ratio 不再参与梯度回传，只作固定权重。真正被优化的是 `target_logprob`。

可以理解成：给每个 token 的学习力度加一个上限，但不直接把某些 token 的梯度剪没。

## 4. 一句话比较

| Loss | 人话比喻 | 核心动作 | 最容易误解的点 |
| --- | --- | --- | --- |
| Importance Sampling | 按功劳发奖金 | `ratio * advantage` | loss 可能为负，代码在最小化负目标 |
| PPO | 奖金有预算上限 | `min(unclipped, clipped)` | `min` 不是随便取小，是保守更新 |
| CISPO | 给学习力度挂固定砝码 | `detach(clipped_ratio) * logprob * advantage` | `.detach()` 后 ratio 不走梯度 |

更短的总结：

```text
IS:    有用就提高概率，没用就降低概率；ratio 负责修正采样偏差。
PPO:   还是这么做，但 ratio 不能太离谱，防止策略更新过猛。
CISPO: ratio 也会被 clip，但 clip 后只当固定权重，真正优化 logprob。
```

## 我的收获

读 loss 公式前先把三个变量（advantage / sampling_logprobs / target_logprobs）摆清楚，再看 clip 作用在哪个位置，三个 loss 的差异就一目了然。下一步按计划进入 GRPO 复现，它的 advantage 就来自这里讲的组内相对 reward。