# Task 2｜强化学习基础：损失函数篇

2026-12-15 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

![三种 RL loss 的卡通解释](images/rl_losses_cartoon_cover.png)

- 左边：Importance Sampling。模型走过一串 token，有的选择被奖励，有的选择被惩罚；loss 的工作就是把好选择的概率推高，把坏选择的概率压低。
- 中间：PPO。模型不能因为一次奖励就猛冲，clip 像限速门，防止一步改太大。
- 右边：CISPO。clip 后的 ratio 像一个固定砝码，只调节梯度大小；真正被优化的是当前 token 的 `logprob`。

很多人第一次看强化学习 loss，会有一个很自然的困惑：监督学习的 loss 我能理解，答案对不上就惩罚；可强化学习里，模型自己生成了一段话，后面才拿到一个 reward，那 loss 到底在优化什么？