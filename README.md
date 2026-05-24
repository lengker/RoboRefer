# RoboRefer — Task 1.2 复现

RefSpatial-Bench 上 **RoboRefer-2B-SFT** 的推理评测复现（考核 Task 1.2）。

- **官方仓库：** https://github.com/Zhoues/RoboRefer
- **本复现基于官方 commit `d97a995`，并新增 `repro/` 一键脚本与工程适配**
- **W&B Report：** https://wandb.ai/2898323429-sichuan-university/roborefer-refspatial/reports/RoboRefer-RefSpatial-Bench-Reproduction--VmlldzoxNjk3ODA5NA==

## 复现结果（277 题）

| 子任务 | 本复现 | 官方 2B-SFT |
|--------|--------|-------------|
| Location | 50.0% | 47.0% |
| Placement | 51.0% | 48.0% |
| Unseen | 42.9% | 33.8% |
| Overall | 48.4% | — |

## 目录结构

```
task1.2/
├── RoboRefer/          # 官方代码（含少量工程 patch）
├── repro/              # 一键复现脚本（推荐入口）
├── report/             # LaTeX 报告
├── reports/            # decoding 扫描、定性分析
└── docs/               # 答辩指南
```

## 快速开始

```bash
# 1. 环境（conda roborefer，Python 3.10）
# 2. 下载权重到 weights/（RoboRefer-2B-SFT + Depth-Anything-V2-Large）
cp repro/config.example.env repro/config.env   # 填写路径

# 3. Sanity check
bash repro/start_api_server_with_decoding.sh repro/config.env
bash repro/run_sanity_check.sh repro/config.env

# 4. 全量 RefSpatial-Bench
MODEL_NAME=RoboRefer-2B-SFT-Depth TASK_NAME=all LOG_WANDB=1 \
  bash repro/run_refspatial_bench.sh repro/config.env

# 5. Decoding 扫描（可选）
bash repro/run_decoding_sweep.sh repro/config.env
```

## 工程改动（相对官方）

- `llava/model/multimodal_encoder/builder.py`：延迟导入非 SigLIP encoder，避免 flash_attn 依赖
- `llava/model/multimodal_encoder/siglip_encoder.py`：注意力改为 SDPA
- `repro/api_server_with_decoding.py`：新增 `/query_decoding` 支持 temperature/top_p
- **未修改**官方 mask 命中率判定逻辑

## 权重说明

`weights/` 未纳入 Git（体积过大）。请从 HuggingFace 下载：

- `Zhoues/RoboRefer-2B-SFT`
- `depth-anything/Depth-Anything-V2-Large`

详见 `repro/config.example.env`。
