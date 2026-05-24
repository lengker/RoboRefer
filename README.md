# RoboRefer

本仓库提供 **RoboRefer** 的最小复现说明，目标是尽快跑通官方公开的推理、评测与训练入口。

## 复现对象

- 论文：<https://arxiv.org/abs/2506.04308>
- 官方仓库：<https://github.com/Zhoues/RoboRefer>
- 项目主页：<https://zhoues.github.io/RoboRefer/>
- 模型与数据：
  - 模型集合：<https://huggingface.co/collections/Zhoues/roborefer-and-refspatial-6857c97848fab02271310b89>
  - RefSpatial：<https://huggingface.co/datasets/JingkunAn/RefSpatial>
  - RefSpatial-Bench：<https://huggingface.co/datasets/BAAI/RefSpatial-Bench>

## 复现范围

当前仓库还是一个轻量骨架，因此本次先补齐一条**可执行的最小复现路径**：

1. 按官方环境要求准备运行环境；
2. 跑通 API 推理；
3. 跑通 RefSpatial-Bench 评测；
4. 给出训练复现入口。

## 1. 环境准备

官方实现使用 Python 3.10，并通过 `env_setup.sh` 安装依赖。建议直接参考官方仓库中的脚本：

```bash
conda create -n roborefer python=3.10.14 -y
conda activate roborefer
```

随后在官方仓库根目录执行：

```bash
bash env_setup.sh roborefer
```

该脚本会安装官方依赖，包括 FlashAttention、训练/评测依赖、`triton==3.1.0` 与兼容版本的 `protobuf`。

## 2. 最小推理复现

### 需要准备的模型

1. 下载一个 RoboRefer 权重（例如 `RoboRefer-2B-SFT`）。
2. 下载一个深度估计模型权重（例如 `Depth-Anything-V2-Large`）。

### 启动 API

在官方仓库的 `API` 目录执行：

```bash
python api.py \
  --port 25547 \
  --depth_model_path /path/to/depth_anything_v2_vitl.pth \
  --vlm_model_path /path/to/roborefer
```

### 运行示例推理

```bash
python use_api.py \
  --image_path ../assets/tabletop.jpg \
  --prompt "Pick the apple in front of the logo side of the leftmost cup." \
  --output_path ../assets/my_tabletop_result.jpg \
  --url http://127.0.0.1:25547
```

说明：

- `enable_depth=0` 表示仅使用 RGB；
- `enable_depth=1` 表示启用深度输入，若没有深度图可由 Depth Anything V2 推断。

## 3. RefSpatial-Bench 评测复现

先下载基准数据：

```bash
git lfs install
git clone https://huggingface.co/datasets/BAAI/RefSpatial-Bench
```

然后在 API 服务运行时执行：

```bash
python test_benchmark.py \
  --model_name RoboRefer-2B-SFT-Depth \
  --task_name Location \
  --url http://127.0.0.1:25547
```

汇总结果：

```bash
python summarize_acc.py \
  --model_name RoboRefer-2B-SFT-Depth \
  --task_name Location
```

## 4. 训练复现入口

1. 下载并解压 RefSpatial 数据集；
2. 按官方方式在 `llava/data/datasets_mixture.py` 中注册数据；
3. 使用 `scripts/roborefer` 下的脚本启动训练，例如：

```bash
bash scripts/roborefer/depth_align_2B.sh
bash scripts/roborefer/depth_sft_2B.sh
```

## 当前仓库说明

由于当前仓库尚未引入官方源码，本次提交聚焦于把复现路径整理为一份可直接执行的最小实现说明。若后续需要继续落地到本仓库，建议下一步按以下顺序推进：

1. 引入官方代码所需的目录结构；
2. 固化环境脚本；
3. 增加推理与评测自动化脚本；
4. 再补充训练侧配置。
