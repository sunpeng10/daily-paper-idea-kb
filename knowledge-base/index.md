# 论文总索引（Persistent Paper Index）

> **维护规则**：
> - 每次处理新论文前，先读取本文件确定当前最大编号，严格按 `P001`, `P002`, `P003`, ... 递增，不重号、不跳号。
> - 每次完成单篇论文深度笔记后，在下方表格追加一行，笔记链接使用相对路径（如 `./papers/P001_2026-12-25_short-slug.md`）。
> - `信息完整度` 仅使用以下三档：`Full PDF`、`Web Full-Text & Code`、`Abstract/Secondary（建议补传 PDF）`。

| ID | 入库日期 | 标题 | 会议/年份 | 领域标签 | 核心痛点 | 核心模块 ID | 信息完整度 | 笔记链接 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| P001 | 2026-12-25 | Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection | CVPR 2025 | 异常检测 / MUAD / DINOv2-R | 多类别重建中的恒等映射（过泛化）导致异常被原样恢复 | M001, M002, M003 | Full PDF | [P001](./papers/P001_2026-12-25_dinomaly.md) |
| P002 | 2026-12-25 | Towards Training-free Anomaly Detection with Vision and Language Foundation Models | CVPR 2025 | 异常检测 / VLM / 逻辑异常 | 单一 Patch 检索难以处理高层区域/逻辑异常，多分支分数尺度不一 | M004, M005, M006 | Full PDF | [P002](./papers/P002_2026-12-25_logsad.md) |
| P003 | 2026-12-25 | Cross-View Completion Models are Zero-shot Correspondence Estimators | CVPR 2025 | 密集匹配 / 3D 视觉 / 跨视角补全 | 仅用 CroCo 编码/解码特征浪费了最锐利的交叉注意力几何代价体 | M007, M008 | Full PDF | [P003](./papers/P003_2026-12-25_zeroco.md) |
| P004 | 2026-12-26 | Ensemble Foreground Management for Unsupervised Object Discovery | ICCV 2025 Highlight | 无监督目标发现 / 显著性检测 / DINO | 启发式前景先验脆弱，难以区分前背景并确定多目标停止时机 | M009, M010 | Full PDF | [P004](./papers/P004_2026-12-26_unioncut.md) |
| P005 | 2026-12-26 | Discover, Segment, and Select: A Progressive Mechanism for Zero-shot Camouflaged Object Segmentation | CVPR 2026 | 伪装目标分割 / 零样本分割 / MLLM | 两阶段 MLLM-SAM 定位不准、多实例漏检且缺少多候选纠错选择机制 | M011, M012 | Full PDF | [P005](./papers/P005_2026-12-26_dss.md) |
| P006 | 2026-12-26 | Shift the Lens: Environment-Aware Unsupervised Camouflaged Object Detection | CVPR 2025 | 伪装目标检测 / 无监督分割 / 检索增强 | 伪装目标与背景高度相似，直接前背景对比难以分离 | M013, M014, M015 | Full PDF | [P006](./papers/P006_2026-12-26_ease.md) |
| P007 | 2026-12-27 | INSID3: Training-Free In-Context Segmentation with DINOv3 | CVPR 2026 Oral | 上下文分割 / 密集匹配 / DINOv3 | DINOv3 强位置偏差导致跨图同位置不同语义 Patch 误匹配 | M016, M017 | Full PDF | [P007](./papers/P007_2026-12-27_insid3.md) |
| P008 | 2026-12-27 | JAFAR: Jack up Any Feature at Any Resolution | NeurIPS 2025 | 特征上采样 / 视觉基础模型 / 密集预测 | VFM 下采样（14×/16×）导致粗网格特征淹没边界与细小目标 | M018, M019 | Full PDF | [P008](./papers/P008_2026-12-27_jafar.md) |
| P009 | 2026-12-27 | CorrCLIP: Reconstructing Patch Correlations in CLIP for Open-Vocabulary Semantic Segmentation | ICCV 2025 Oral | 开放词表分割 / 相关性重构 / VLM | CLIP 末尾自注意力跨语义区域错误交互且相关性图噪声大 | M020, M021, M022 | Full PDF | [P009](./papers/P009_2026-12-27_corrclip.md) |
| P010 | 2026-12-28 | AnomalyVFM – Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors | CVPR 2026 | 零样本异常检测 / 合成数据 / VFM | 纯 VFM 受限于辅助数据多样性不足且只微调浅层输出头 | M023, M024, M025 | Full PDF | [P010](./papers/P010_2026-12-28_anomalyvfm.md) |
| P011 | 2026-12-28 | Training-Free Industrial Defect Generation with Diffusion Models | ICCV 2025 | 缺陷生成 / 扩散模型 / 工业异常检测 | 少样本/单样本下复杂与微小缺陷合成易失真且背景纹理割裂 | M026, M027, M028 | Full PDF | [P011](./papers/P011_2026-12-28_tf-idg.md) |
| P012 | 2026-12-28 | Towards Real Unsupervised Anomaly Detection Via Confident Meta-Learning | ICCV 2025 | 抗噪异常检测 / 元学习 / 置信学习 | 真实训练集混有少量异常或边界噪声会高估正常协方差致漏检 | M029, M030 | Full PDF | [P012](./papers/P012_2026-12-28_comet.md) |
| P013 | 2026-12-29 | RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection | ICCV 2025 | 异常检测 / VLM / 在线零样本 | 逐图孤立零样本忽视异常稀疏性，批处理零样本延迟显存失控 | M031, M032 | Full PDF | [P013](./papers/P013_2026-12-29_rareclip.md) |
| P014 | 2026-12-29 | ADPretrain: Advancing Industrial Anomaly Detection via Anomaly Representation Pretraining | NeurIPS 2025 | 异常检测 / 表征预训练 / 对比学习 | ImageNet 预训练缺少正常/异常先验且存在自然-工业域偏移 | M033, M034, M035 | Full PDF | [P014](./papers/P014_2026-12-29_adpretrain.md) |
| P015 | 2026-12-29 | Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection | CVPR 2025 | 异常检测 / 通用 AD / DINOv2-R | 外部训练集原型与待测图存在正常性错位导致误报/漏检 | M036, M037, M038 | Full PDF | [P015](./papers/P015_2026-12-29_inp-former.md) |
| P016 | 2026-12-30 | DictAS: A Framework for Class-Generalizable Few-Shot Anomaly Segmentation via Dictionary Lookup | ICCV 2025 | 异常检测 / 少样本分割 / VLM | 跨类 FSAS 依赖已见真实异常且稠密重建易过重建异常区域 | M039, M040 | Full PDF | [P016](./papers/P016_2026-12-30_dictas.md) |
| P017 | 2026-12-30 | Fine-grained Abnormality Prompt Learning for Zero-shot Anomaly Detection | ICCV 2025 | 异常检测 / 零样本 / VLM | 单一粗提示难覆盖多样细微异常且图像级条件易污染正常样本 | M041, M042 | Full PDF | [P017](./papers/P017_2026-12-30_faprompt.md) |
| P018 | 2026-12-30 | Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection | CVPR 2025 | 异常检测 / 零样本 / 贝叶斯学习 | 确定性单一提示缺乏分布正则易过拟合辅助类且语义覆盖受限 | M043, M044 | Full PDF | [P018](./papers/P018_2026-12-30_bayes-pfl.md) |
| P019 | 2026-12-31 | Hard-normal Example-aware Template Mutual Matching for Industrial Anomaly Detection | IJCV 2024 (arXiv:2303.16191v5) | 异常检测 / 工业质检 / 逻辑异常 | 决策边界被简单正常主导致困难正常误报且单向匹配漏逻辑异常 | M045, M046 | Full PDF | [P019](./papers/P019_2026-12-31_hetmm.md) |
| P020 | 2026-12-31 | TailedCore: Few-Shot Sampling for Unsupervised Long-Tail Noisy Anomaly Detection | CVPR 2025 | 异常检测 / 抗噪学习 / 长尾分布 | 未知长尾+缺陷污染下抗噪删尾类、核心集留噪声的两难困境 | M047, M048 | Full PDF | [P020](./papers/P020_2026-12-31_tailedcore.md) |
| P021 | 2026-12-31 | ReMP-AD: Retrieval-enhanced Multi-modal Prompt Fusion for Few-Shot Industrial Visual Anomaly Detection | ICCV 2025 | 异常检测 / 少样本检测 / VLM | 参考图等权合并受类内变异噪声干扰且多模态先验缺中间层聚焦 | M049, M050 | Full PDF | [P021](./papers/P021_2026-12-31_remp-ad.md) |
| P022 | 2027-01-01 | MARCO: Navigating the Unseen Space of Semantic Correspondence | CVPR 2026 Oral (arXiv:2604.18267v1) | 语义对应 / 密集匹配 / 自蒸馏 | 稀疏关键点监督致表征坍缩且双编码器（950M）过于沉重 | M051, M052 | Full PDF | [P022](./papers/P022_2027-01-01_marco.md) |
| P023 | 2027-01-01 | Visual Consensus Prompting for Co-Salient Object Detection | CVPR 2025 | 协同显著性检测 / 视觉提示微调 / 频域特征 | 传统三阶段 CoSOD 共识无法早注编码器且全量微调伤预训练知识 | M053, M054 | Full PDF | [P023](./papers/P023_2027-01-01_vcp.md) |
| P024 | 2027-01-01 | DINOv2 Meets Text: A Unified Framework for Image- and Pixel-Level Vision-Language Alignment | CVPR 2025 (arXiv:2412.16334v1) | 图文对齐 / 开放词表分割 / 基础模型 | DINOv2 缺语言接口且标准 LiT 对齐 `[CLS]` 毁坏密集像素分割 | M055, M056, M057 | Full PDF | [P024](./papers/P024_2027-01-01_dino-txt.md) |
