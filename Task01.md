# Task 1｜启动训练踩坑记录

2026-12-15 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

> 这篇只记我实际踩到的坑，教程正文不搬。

## 坑：启动训练报余额不足

跑 `experiments/grpo/01-demo-sync.py` 启动训练，数据加载和 GSM8K 预处理都正常，但创建训练任务时报错：

```text
trio: TrainingRun creation failed: workspace balance is exhausted or cash balance is overdue.
Service Session=..., Status=409, Code=billing insufficient balance, Message=billing insufficient balance
```

![trio 启动失败：余额不足](images/trio失败.png)

这是 PyTRIO 账户余额用尽或欠费，不是代码问题。本地命令、登录、数据链路都是好的，卡在云端创建 TrainingRun 这一步。

**解决**：去 [pytrio.com 控制台](https://pytrio.com/dashboard) 看余额和用量，充值后重跑。demo 都是小参数（十几步），花费不多，但新账户要先确认有余额。