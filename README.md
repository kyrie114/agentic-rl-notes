# Agentic-RL 学习笔记

Agentic-RL 学习打卡记录：从零开始复现前沿 LLM 强化学习算法，用 PyTRIO 把 GRPO、OPD、OPSD、GSPO、DAPO、Search-R1、ReTool、ToolRL、ALFWorld 等方法跑起来。

课程目录参考 [datawhalechina/agentic-rl-lab](https://github.com/datawhalechina/agentic-rl-lab)，笔记结构参考 [t1210225435-a11y/Zero-to-SGLang-notes](https://github.com/t1210225435-a11y/Zero-to-SGLang-notes)。

## 学习进度

| 任务 | 笔记 | 实践代码 | 状态 |
| --- | --- | --- | --- |
| Task 1 | [启动训练踩坑](Task01.md) | 见笔记内命令 | ✅ 已完成 |
| Task 2 | [损失函数篇](Task02.md) | 见笔记内公式 | ✅ 已完成 |
| Task 3 | [本地跑 GRPO（RTX 5080）](Task03.md) | experiments/local-grpo/train.py | ✅ 已完成 |
| Task 4 | [Vision GRPO：看图做几何题](Task04.md) | experiments/local-vision-grpo/train.py | ✅ 已完成 |
| Task 5 | [General OPD：训练实战与对比分析](Task05.md) | experiments/local-opd/train.py（本地 RTX 5080） | ✅ 已完成 |
| Task 6 | [Medical OPD：增强医疗能力保住通用能力](Task06.md) | experiments/medical-opd/ | ✅ 已完成 |
| Task 7 | [Search-R1：边推理边搜索](Task07.md) | experiments/search-r1/ | ✅ 已完成 |
| Task 8 | [学习复盘与总结](Task08.md) | — | ✅ 已完成 |

## 仓库结构

```
.
├── README.md          # 本文件：进度表
├── Task01.md         # 每课一篇打卡笔记
├── images/            # 笔记截图
├── pyproject.toml    # 项目依赖
├── .python-version     # Python 版本（3.13）
└── .venv/             # 项目虚拟环境（git 忽略）
```

## 运行示例

先装依赖并登录（见 [Task 1 笔记](Task01.md)），在已激活 `.venv` 的终端从仓库根目录执行：

```bash
uv sync
trio login
swanlab login
```

若连接被拒绝，先确认 PyTRIO 凭据是否有效：

```bash
uv run python -c "import pytrio as trio; print(*trio.ServiceClient().get_supported_models(), sep='\n')"
```

## 环境速查

- Python 3.13（`.venv`），pytrio 0.2.11，swanlab 0.10.4
- 训练与采样跑在 PyTRIO 云端 GPU，本地只负责数据、reward 和训练循环
- 模型：Qwen3.5-4B（远端，无需本地下载）
- 本地 torch 为 CPU 版（`pyproject.toml` 指定 `pytorch-cpu` 源），不要装 CUDA 版