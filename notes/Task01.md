# Task 1｜环境配置与基础概念

2026-12-15 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

## 实验环境

- 全程不需要 GPU：训练和采样跑在 PyTRIO 云端 GPU 上，本地只负责数据、reward 和训练循环，一台能联网的笔记本就够。
- Python 3.13（项目内 `.venv`，uv 管理），pytrio 0.2.11，swanlab 0.10.4。
- 本地 torch 是 CPU 版（`pyproject.toml` 指定 `pytorch-cpu` 源），不要装 CUDA 版。

## 谁在干什么

| 组件 | 跑在哪 | 负责什么 |
| --- | --- | --- |
| PyTRIO（`pytrio==0.2.11`） | 云端 | 前向、反向、优化器更新、采样、权重保存 |
| SwanLab（`swanlab==0.10.4`） | 云端 + 本地日志 | 指标曲线、超参数、终端输出 |
| 本仓库的代码 | 本地 | 数据集、tokenizer、reward、训练循环，把上面两家串起来 |

torch 只在写自定义损失函数时才用得上：内置 loss（`cross_entropy`、`importance_sampling`、`ppo`）全程在云端算；走 `forward_backward_custom`（cispo、DAPO、GSPO 等）时 loss 在本地跑 autograd，才需要本地 torch。

## 我是怎么安装的

装 uv（装过跳过），然后同步依赖：

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
# Windows（PowerShell）
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
git clone https://github.com/datawhalechina/agentic-rl-lab.git
cd agentic-rl-lab
uv sync
```

`uv sync` 按 `uv.lock` 创建 `.venv` 并装好全部依赖。本地 Python 低于 3.13 时 uv 会自动下载合适的版本。

验证版本：

```bash
uv run python -c "from importlib.metadata import version; print(version('pytrio'), version('swanlab'))"
# 输出 0.2.11 0.10.4 即成功
```

命令都加 `uv run` 前缀，或先激活虚拟环境：

```bash
# macOS / Linux
source .venv/bin/activate
# Windows Git Bash
source .venv/Scripts/activate
```

`trio`、`swanlab` 可执行文件在 `.venv` 里，系统终端直接敲会报 command not found。

网络不顺畅时：

```bash
# uv sync 慢
uv sync --default-index https://mirrors.cernet.edu.cn/pypi/web/simple
# GSM8K 下载超时
export HF_ENDPOINT=https://hf-mirror.com
```

## PyTRIO：注册、登录、验证

PyTRIO 是远程后训练服务，思路接近 Tinker 的 Train API。

1. 官网 [pytrio.com](https://pytrio.com) 邮箱注册（免费），控制台复制 API Key。
2. 登录：

```bash
uv run trio login
```

粘贴 key 时屏幕不回显，正常，粘完回车。成功：

```text
trio: Login successfully. Hi, <your username>!
```

命令是 `trio`，不是 `pytrio`。凭据保存在本地，之后不用再登录。

验证连接（几乎不消耗额度）：

```bash
uv run python -c "import pytrio as trio; print(*trio.ServiceClient().get_supported_models(), sep='\n')"
```

能打印出 `Qwen/Qwen3.5-4B` 一类的模型清单就说明通了。

## SwanLab：注册、登录、选模式

SwanLab 负责实验记录：reward/loss 曲线、超参数、终端输出。国内服务，不用翻墙。

1. [swanlab.cn](https://swanlab.cn) 注册，个人设置页复制 API Key。
2. 登录并检查：

```bash
uv run swanlab login
uv run swanlab verify
```

`swanlab.init(mode=...)` 四种模式：

| 模式 | 数据去向 | 什么时候用 |
| --- | --- | --- |
| `online` | 本地 + 云端 | 默认，需要登录 |
| `local` | 仅本地，用 `swanlab watch` 看 | 不想注册账号 |
| `offline` | 仅本地，之后可 `swanlab sync` 补传 | 机器暂时没网 |
| `disabled` | 不记录 | 纯跑训练，不看曲线 |

组队学习建议直接用 `online`：作业评审要训练记录链接。

## 基础概念：读懂代码的最小词汇表

- **SFT 与 RL**：SFT 给标准答案按 cross_entropy 学；RL 让模型自己作答用 reward 打分。
- **policy、rollout、on-policy**：policy 是当前训练的权重；从 prompt 生成一次回答叫一条 rollout；on-policy 指训练数据由当前权重采样而来。
- **reward**：给一条回答打的分。GSM8K 是 0/1（boxed 答案是否匹配）。
- **advantage 与组**：GRPO 对同一题采 `group_size` 个回答，advantage = reward - 组内平均 reward。整组全对或全错时 advantage 全 0，这组白采（degenerate group）。
- **old logprobs 与重要性比率**：同一 token 在新旧 policy 下的概率之比。RL loss 基本都在对这个比率乘 advantage 做文章，直觉见 [Task 2](Task02.md)。
- **LoRA 与权重**：不动 base model，只训低秩适配器（rank 32）。`save_weights_for_sampler` 存给采样评测，`save_state` 存完整 checkpoint 续训。权重地址是 `trio://` 形式。
- **OPD**：信号不是 reward，teacher 对 student 回答逐 token 算 logprobs，用 reverse KL 当 advantage。
- **多轮与 observation mask**：工具返回的内容拼进上下文但不参与 loss，体现为这些 token 的 logprobs 和 advantages 填 0。

## 附：命令速查

```bash
uv sync                                                            # 装 / 恢复依赖
uv run trio login                                                  # PyTRIO 登录
uv run swanlab login                                               # SwanLab 登录
uv run swanlab verify                                              # 检查 SwanLab 凭据
uv run swanlab watch experiments/grpo/swanlog                      # 看本地日志
```

训练命令写成一行，是为了在 PowerShell、CMD 和 bash 里都能直接粘贴。