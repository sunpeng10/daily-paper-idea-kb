# S3OD `DiffDual-Select`（v1）→ `JAFAR-DiffDual`（v2）渐进式消融框架

本目录提供了一个零重训、CPU 友好的最小可运行框架，用于按 **v1 → v2** 两步验证：
- **v1（Day 2 Idea 1 · `DiffDual-Select`）**：对称差集 $M_1 \triangle M_2$ + `UnionSeg` 前景（`P004`/`M010`）+ `EASE` 背景（`P006`/`M013`，可选 `M014` SR）+ 开发集 Z-Score 校准（`P002`/`M006`）+ `DSS` 成对锦标赛与冲突弃权门控（`P005`/`M012`）。
- **v2（Day 3 Idea 3 · `JAFAR-DiffDual`）**：在 v1 跑出稳定净收益后，挂载 `JAFAR` 高清特征上采样（`P008`/`M018`）与无-SAM 凝聚聚类区域内聚（`P007`/`M017`），并支持仅在窄边界带 / 临界分差样本上按需触发（CPU 友好）。

> **诚实声明**：`--mode demo` 中使用的 `edge_guided_proxy_upsample` 仅是用于端到端干跑测试的轻量化双边边缘代理，**不是**预训练 JAFAR 神经权重。接入真实实验时，请加载官方 [JAFAR](https://github.com/PaulCouairon/JAFAR) 权重并传入 `JAFARUpsampler(jafar_callable=...)`。

---

## 目录结构

- `metrics.py`：`IoU`、`MAE`、`MaxF`（$\beta^2=0.3$）、`wF`（Margolin et al. CVPR 2014）及聚合指标 `Top-1` / `Regret` / `+/-`。
- `evidence.py`：`EASE G2L`（`M013`）、`EASE SR`（`M014`）、`BC` 边界接触率（`M012`）、`bilinear` 对照、`JAFARUpsampler` 封装、`M017` 无-SAM 层次凝聚聚类。
- `selector.py`：`ZScoreCalibrator`（`M006`）、对称差集定向打分 `score_pair_on_diff`、自底向上 3 候选锦标赛与开发集 `gamma` 预算标定 `fit_gamma_on_dev`。
- `adapters.py`：`.npz` 缓存目录加载器、JSON/JSONL manifest 加载器、合成 S3OD 干跑基准生成器。
- `run_ablation.py`：11 行渐进式消融 CLI（导出 `ablation_results.json` 与 `ablation_results.csv`）。
- `test_pipeline.py`：核心数学不变量与端到端单元测试。

---

## 快速运行

### 1. 运行单元测试
```powershell
python -m unittest discover -s prototypes/s3od_diffdual -v
```

### 2. 运行合成干跑（v1 → v2 全 11 组消融）
```powershell
python prototypes/s3od_diffdual/run_ablation.py --mode demo --rerank-budget 0.10
```

### 3. 接入你现有的 S3OD 三候选缓存

#### 方式 A：`.npz` 目录（推荐，每图一个 `.npz`）
支持以下常用键名别名：
- `candidates`（或 `masks` / `pred_masks`）：`[3, H, W]`（`[0,1]` 或 `[0,255]`）
- `pred_ious`（或 `ious` / `scores`）：`[3]`
- `gt`（或 `gt_mask`）：`[H, W]`（仅离线评估用，绝不参与开发集选参）
- `fg_map`（或 `fg_prob` / `unionseg`）：`[H, W]`（如 UnionSeg 软概率）
- `bg_map`（或 `bg_score` / `ease_g2l`）：`[H, W]`（如 EASE G2L 相似度）
- `bg_sr_map`（可选）：`[H, W]`（如 EASE G2L+SR 相似度）
- `feat_lr`（可选，v2 用）：`[C, h, w]`（如冻结 DINOv2 粗特征）
- `image`（可选，v2 用）：`[H, W, 3]`

```powershell
python prototypes/s3od_diffdual/run_ablation.py `
  --mode npz `
  --dev-path path\to\dev_npz `
  --test-path path\to\test_npz `
  --rerank-budget 0.10 `
  --target-grid 48
```

#### 方式 B：JSON / JSONL manifest
```json
[
  {
    "id": "img_0001",
    "candidates": ["masks/0001_c0.png", "masks/0001_c1.png", "masks/0001_c2.png"],
    "pred_ious": [0.84, 0.79, 0.65],
    "gt": "gt/0001.png",
    "image": "images/0001.jpg",
    "fg_map": "unionseg/0001.npy",
    "bg_map": "ease_g2l/0001.npy",
    "feat_lr": "dino_feat/0001.npy"
  }
]
```

---

## 挂载真实预训练权重
- **前景证据（`M010`）**：使用 [UnionCut / UnionSeg](https://github.com/YFaris/UnionCut) 预训练 `UnionSeg` 头离线生成 `[H, W]` 连续概率存为 `fg_map`。
- **背景证据（`M013`）**：直接复用 [EASE](https://github.com/xiaohainku/EASE) 公开环境图像（跳过 48GB DiffPro），调用 `compute_ease_g2l_bg_score` 生成 `bg_map`。
- **高清上采样（`M018`）**：克隆 [JAFAR](https://github.com/PaulCouairon/JAFAR) 并加载与主干匹配的权重，实例化 `JAFARUpsampler(jafar_callable=fn)` 传入 `DiffDualSelector`。

---

## 11 组渐进消融对照表

| 组号 | 配置名 | 说明 |
| :--- | :--- | :--- |
| 0 | `0_orig_s3od` | 原始 S3OD Predicted IoU 基线 |
| 1 | `1_v1_fg_only` | 仅前景（UnionSeg） |
| 2 | `2_v1_bg_g2l_only` | 仅背景（EASE G2L） |
| 3 | `3_v1_bg_g2l_sr_only` | 仅背景（EASE G2L + SR） |
| 4 | `4_v1_dual_uncalibrated` | 双证据未校准直接相加 |
| 5 | `5_v1_dual_zscore` | 双证据 + `M006` Z-Score（无弃权） |
| 6 | `6_v1_diffdual_select` | **v1 核心：`M006` + 冲突弃权门控（@ dev 预算）** |
| 7 | `7_v1_diffdual_bc` | v1 + `BC` 边界接触率惩罚（`M012`） |
| 8 | `8_v2_ctrl_bilinear` | v2 对照：双线性上采样特征 |
| 9 | `9_v2_jafar_diffdual` | **v2 核心：高清上采样（`M018`）+ 凝聚聚类（`M017`）** |
| 10 | `10_v2_selective_trigger` | v2 轻量模式：仅窄差集/临界样本触发高清增强 |
