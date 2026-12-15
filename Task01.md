# Task 1｜环境配置踩坑记录

2026-12-15 · [Agentic-RL Lab 课程](https://github.com/datawhalechina/agentic-rl-lab)

> 这篇只记我装环境、跑命令时踩的坑和解决办法，教程正文不搬。

## 实验环境

- 全程不需要 GPU：训练和采样跑在 PyTRIO 云端，本地只负责数据、reward 和训练循环。
- Python 3.13（`.venv`，uv 管理），pytrio 0.2.11，swanlab 0.10.4。
- 本地 torch 是 CPU 版（`pyproject.toml` 指定 `pytorch-cpu` 源），**不要装 CUDA 版**。

## 坑 1：torch 装成 CUDA 版，白占几个 G

`pyproject.toml` 里指定了 `pytorch-cpu` 源，装依赖时 torch 只走 CPU 版。

如果手动 `pip install torch` 装成了 CUDA 版，几个 G 白下，而且本地根本用不上——内置 loss 全在云端算，只有写自定义 loss（`forward_backward_custom`）时本地 torch 才参与 autograd。

**解决**：统一用 `uv sync`，别手动装 torch。

## 坑 2：`trio` / `swanlab` 命令报 command not found

这两个可执行文件在 `.venv` 里，系统终端直接敲找不到。

**解决**：先激活虚拟环境，或者所有命令加 `uv run` 前缀：

```bash
source .venv/bin/activate    # macOS / Linux
# 或
uv run trio login
```

## 坑 3：`uv sync` 慢 / GSM8K 下载超时

**解决**：

```bash
# uv sync 慢：换镜像
uv sync --default-index https://mirrors.cernet.edu.cn/pypi/web/simple
# GSM8K 下载超时：HF 镜像
export HF_ENDPOINT=https://hf-mirror.com
```

## 坑 4：PyTRIO 登录命令是 `trio` 不是 `pytrio`

装的是 `pytrio` 包，但登录命令叫 `trio`。敲 `pytrio login` 会报找不到。

**解决**：`uv run trio login`。粘贴 API Key 时屏幕不回显，不是卡了，粘完直接回车。

## 坑 5：SwanLab 登录 key 在哪拿

登录命令会打印 key 的获取地址，但容易漏看。

**解决**：直接去 [swanlab.cn 个人设置页](https://swanlab.cn/space/~/settings#development) 复制 API Key，然后：

```bash
uv run swanlab login
uv run swanlab verify   # 检查凭据
```

上传失败或模式意外回退时，先 `uv run swanlab ping` 查网络。

## 启动训练踩的坑

第一次跑训练命令：

```bash
uv run python experiments/grpo/01-demo-sync.py \
    --steps 10 \
    --batch-size 4 \
    --group-size 8 \
    --max-tokens 512 \
    --loss-fn importance_sampling \
    --swanlab-mode online
```

**坑**：训练命令写成多行时，bash 里换行用 `\`，但 PowerShell 里要用反引号 `` ` ``，直接抄多行命令会报错。

**解决**：命令写成一行，在 PowerShell、CMD 和 bash 里都能直接粘贴。

## 验证环境装好了

```bash
uv run python -c "from importlib.metadata import version; print(version('pytrio'), version('swanlab'))"
# 输出 0.2.11 0.10.4 即成功

uv run python -c "import pytrio as trio; print(*trio.ServiceClient().get_supported_models(), sep='\n')"
# 能打印出 Qwen/Qwen3.5-4B 一类的模型清单就说明 PyTRIO 通了
```