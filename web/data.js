window.__DAILY_IDEA_DATA__ = {
  "generatedAt": "2027-01-01T06:25:08.122Z",
  "stats": {
    "paperCount": 24,
    "moduleCount": 57,
    "reportCount": 8,
    "ideaCount": 30,
    "crossDayIdeaCount": 26,
    "starredCount": 3,
    "runningCount": 1,
    "validatedCount": 0
  },
  "papers": [
    {
      "id": "P001",
      "file": "knowledge-base/papers/P001_2026-12-25_dinomaly.md",
      "dateAdded": "2026-12-25",
      "title": "Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection",
      "shortTitle": "Dinomaly（极简纯 Transformer 多类别无监督异常检测）",
      "authors": "Jia Guo et al.",
      "venueYear": "CVPR 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/CVPR2025/papers/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.25/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.25/Guo_Dinomaly_The_Less_Is_More_Philosophy_in_Multi-Class_Unsupervised_Anomaly_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Computer Vision",
        "Self-Supervised ViT"
      ],
      "tags": [
        "MUAD",
        "DINOv2-R",
        "Linear Attention",
        "Feature Reconstruction",
        "Dropout"
      ],
      "tldr": "针对多类别无监督异常检测（MUAD）中“恒等映射 / 过泛化”导致重建失效的瓶颈 → 提出仅用冻结 DINOv2-R + Dropout 噪声瓶颈 + 无聚焦线性注意力解码器 + 宽松分组重建的极简框架 → 在 MVTec-AD / VisA / Real-IAD 达 99.6% / 98.7% / 89.3% Image AUROC，逼近甚至超越单类别 SoTA。",
      "moduleIds": [
        "M001",
        "M002",
        "M003",
        "M006"
      ],
      "bodyMarkdown": "# P001 · Dinomaly（极简纯 Transformer 多类别无监督异常检测）\n\n> **一句话定位（TL;DR）**：针对多类别无监督异常检测（MUAD）中“恒等映射 / 过泛化”导致重建失效的瓶颈 → 提出仅用冻结 DINOv2-R + Dropout 噪声瓶颈 + 无聚焦线性注意力解码器 + 宽松分组重建的极简框架 → 在 MVTec-AD / VisA / Real-IAD 达 99.6% / 98.7% / 89.3% Image AUROC，逼近甚至超越单类别 SoTA。\n> **信息覆盖度**：`Full PDF`（已完整核对 CVPR 2025 正文 11 页及 Tables 1–5、Figs. 1–5；开源代码：https://github.com/guojiajeremy/Dinomaly ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 传统单类别建模（one-class-one-model）存储与维护成本高；\n  - 统一多类别异常检测（MUAD）中正常模式极度多样，重建解码器容易学会“恒等映射（identity mapping）”，把未见过的异常也原样恢复，导致重建误差失效。\n  - 先前工作多依赖复杂的启发式模块（特征抖动、矢量量化、扩散模型、人工伪异常等），通用性与易用性受限。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 将“恒等映射”重新定义为**“过泛化（over-generalization）”**——网络泛化能力在正常检测场景下反而是有害的；\n  - 不需要精巧的新模块，仅需通过四个极简机制刻意限制解码器的“局部拷贝与过拟合能力”：**Scalable Foundation ViT + Noisy MLP Bottleneck + Unfocused Linear Attention + Loose Reconstruction**。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体数据流：冻结预训练 DINOv2-R（默认 ViT-Base/14，输入 $448^2$ 中心裁剪至 $392^2$，特征图 $28\\times 28$）提取 8 个中间层特征并聚合送入 **Noisy MLP Bottleneck** → 经 8 层 **Unfocused Linear Attention Decoder** 恢复特征 → 按低/高语义 2 组做 **Loose Group-to-Group Reconstruction**（余弦距离损失 + 批内硬挖掘梯度缩放）→ 推理期取 2 组逐点余弦距离均值作为异常图。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M001 | Noisy MLP Bottleneck（噪声瓶颈） | `8层编码器中间特征聚合` -> `带随机失活的瓶颈 Token 序列` | 在 MLP 瓶颈内直接启用内置 Dropout（默认 0.2，多样数据集 Real-IAD 升至 0.4），充当通用特征伪异常，将“重建”转化为“去噪恢复（restoration）”，抑制恒等映射。 | 高 | 零额外参数/架构改造；需与训练式解码器配合使用（对纯零样本检索无作用）。 |\n| M002 | Unfocused Linear Attention Decoder（失焦线性注意力解码器） | `瓶颈 Token (N×d)` -> `恢复后的多层 Token (N×d)` | 采用无 Softmax 的线性注意力 $\\mathrm{LA}(Q,K,V)=\\phi(Q)(\\phi(K)^T V)$（$\\phi(x)=\\mathrm{elu}(x)+1$，复杂度从 $O(N^2d)$ 降至 $O(Nd^2)$），反向利用其“无法局部聚焦”的副效应，强迫从全局上下文恢复特征，避免直接拷贝局部异常。 | 高 | 需正常数据训练解码器；在空间高度随机、全局上下文无法预测局部纹理的场景（如多晶硅随机晶粒）可能抬高正常区域误差。 |\n| M003 | Loose Group-to-Group Reconstruction + Hard-Mining Global Cosine Loss | `编码器/解码器 8 层特征图` -> `标量训练损失 / 2组余弦异常图` | 将层间严格逐层对齐放宽为低/高语义 2 组相加对齐（Loose Constraint）；结合全局扁平余弦距离与批内前 $k\\%$ 易重建点的梯度缩放 $\\mathrm{sg}(\\cdot)_{0.1}$（避免完全 stop-grad 导致训练震荡）。 | 中 | 仅适用于柱状同构 Transformer 层（top-to-bottom 一致性）；**必须与 M001（NB）联合使用**，单独使用会降低难度反而掉点。 |\n\n> 补充工程细节（原文 Sec. 4.1）：优化器采用 StableAdamW + AMSGrad（`lr=2e-3`, $\\beta=(0.9,0.999)$, `wd=1e-4`）；训练步数 MVTec-AD / VisA 为 10,000 iter，Real-IAD 为 50,000 iter。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：MVTec-AD（15 类）、VisA（12 类）、Real-IAD（30 类 × 5 视角），指标覆盖 Image-level AUROC / AP / $F_1$-max 与 Pixel-level AUROC / AP / $F_1$-max / AUPRO。\n- **核心结论（Table 1 & Table 2）**：\n  - **MUAD（统一多类别，ViT-B 默认配置）**：\n    - MVTec-AD：I-AUROC **99.6%** / I-AP 99.8% / $F_1$-max 99.0%；P-AUROC 98.4% / P-AP **69.3%** / AUPRO **94.8%**。\n    - VisA：I-AUROC **98.7%** / I-AP 98.9% / $F_1$-max 96.2%；P-AUROC 98.7% / P-AP **53.2%** / AUPRO **94.5%**。\n    - Real-IAD：I-AUROC **89.3%** / I-AP 86.8% / $F_1$-max 80.2%；P-AUROC 98.8% / P-AP **42.8%** / AUPRO **93.9%**。\n  - **Class-Separated（单类别对照，Table 2）**：I-AUROC 为 MVTec-AD **99.7%**、VisA **98.9%**、Real-IAD **92.0%**（Real-IAD 在 MUAD 下相比单类别仍有 2.7 个点落差）。\n  - **模型与分辨率可扩展性（Tables 4–5 & Fig. 5）**：\n    - MVTec-AD ViT-S（37.4M, 153.6 im/s）**99.26%** → ViT-B（148.0M, 58.1 im/s）**99.60%** → ViT-L（275.3M, 24.2 im/s）**99.77%**（RTX 3090, bs=16）。\n    - 输入分辨率从 $280^2 \\to 336^2 \\to 392^2$ 时，P-AP 从 65.2% → 67.2% → 69.3%，未出现 RD4AD / ReContrast 的大图掉点问题。\n    - 异常检测性能与基座在 ImageNet 上的 Linear-Probing 精度强正相关（MAE 除外）。\n- **关键消融发现（Table 3, MVTec-AD）**：\n  - 基线（无噪声瓶颈 + Softmax 注意力 + 逐层监督 + 全局余弦损失）：I-AUROC 98.41% / P-AP 62.96%。\n  - **贡献最大的组件**：Noisy Bottleneck（NB）单独增益最大（I-AUROC 98.41% → **99.06%**, P-AP 62.96% → **66.22%**）；Loose Loss（LL）单独有效（98.41% → **99.03%**）。\n  - **重要边界条件**：**Loose Constraint（LC）在没有 NB 时单独使用反而掉点**（I-AUROC 98.41% → **98.35%**, P-AP 62.96% → **61.05%**），因为缺少噪声扰动时宽松约束让重建过于容易。仅当 NB + LA + LC + LL 四者协同才达 **99.60% / 69.29%**。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **并非 Training-Free，且重建头在低缺陷样本对比下存在平滑/误报风险**：需 10k–50k iter 正常数据训练；对于多晶硅片（Poly）这类空间纹理随机的样本，失焦全局恢复可能在罕见正常晶粒处产生假阳性，同时微弱细长裂纹需单独监测是否被重建头“顺带恢复”而漏检。（*潜在补强方向：与检索分支/正常记忆库结合，构建双证据共裁与硬样本挖掘。*）\n2. **缺少显式区域级与组合逻辑约束**：仅做单图特征级重建，无法理解“部件数量/颜色-标签一致性/对称性”等高层逻辑异常。（*潜在补强方向：接入 P002 的多粒度区域二分图匹配与规则校准。*）\n3. **复杂多视角场景仍有明显差距**：Real-IAD MUAD I-AUROC 仅 89.3%（比单类别低 2.7 个点），纯单图重建未显式建模跨视角几何对齐。（*潜在补强方向：引入 P003 的跨视角交叉注意力代价体先对齐再恢复。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P002（LogSAD）**：Dinomaly 的余弦重建误差与 LogSAD 的 Patch 检索距离、区域二分图匹配分属于**正交证据源**；可借用 LogSAD 的验证集 Z-score 校准机制（`M006`）对齐两种误差尺度。\n  - 与 **P003（ZeroCo）**：理论呈现有趣对偶——Dinomaly 刻意利用**“失焦（Unfocused）Linear Attention”**防拷贝，ZeroCo 则利用**“高度聚焦（Sharp）Cross-Attention”**做跨视图精确对应；在多视角场景下可形成“先跨图聚焦对齐 → 再图内失焦重建”的互补链路。\n- **与历史知识库的联想点**：暂无历史库（Day 1），作为后续 UAD / 表征恢复类论文的核心基线与模块源。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/guojiajeremy/Dinomaly`；关联前作 ReContrast（NeurIPS 2023，Hard-mining global cosine loss 来源）。\n"
    },
    {
      "id": "P002",
      "file": "knowledge-base/papers/P002_2026-12-25_logsad.md",
      "dateAdded": "2026-12-25",
      "title": "Towards Training-free Anomaly Detection with Vision and Language Foundation Models",
      "shortTitle": "LogSAD（基于视觉语言基础模型的免训练逻辑与结构异常检测）",
      "authors": "Jinjin Zhang et al.",
      "venueYear": "CVPR 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Towards_Training-free_Anomaly_Detection_with_Vision_and_Language_Foundation_Models_CVPR_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.25/Zhang_Towards_Training-free_Anomaly_Detection_with_Vision_and_Language_Foundation_Models_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.25/Zhang_Towards_Training-free_Anomaly_Detection_with_Vision_and_Language_Foundation_Models_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Vision-Language Models",
        "Open-Vocabulary Segmentation"
      ],
      "tags": [
        "Training-Free",
        "Logical AD",
        "Match-of-Thought",
        "Bipartite Matching",
        "Score Calibration"
      ],
      "tldr": "针对传统异常检测只关注局部结构缺陷而忽视高层组合逻辑异常、且依赖大量标注训练的痛点 → 提出 Match-of-Thought（MoT）规则生成 + 多粒度检测器（Patch / Interest / Composition）+ 验证集分数校准融合的免训练框架 → 在 MVTec LOCO 达全量 90.2%、4-shot 86.3% Image AUROC，大幅超越 PatchCore（81.0%）。",
      "moduleIds": [
        "M004",
        "M005",
        "M006"
      ],
      "bodyMarkdown": "# P002 · LogSAD（基于视觉语言基础模型的免训练逻辑与结构异常检测）\n\n> **一句话定位（TL;DR）**：针对传统异常检测只关注局部结构缺陷而忽视高层组合逻辑异常、且依赖大量标注训练的痛点 → 提出 Match-of-Thought（MoT）规则生成 + 多粒度检测器（Patch / Interest / Composition）+ 验证集分数校准融合的免训练框架 → 在 MVTec LOCO 达全量 90.2%、4-shot 86.3% Image AUROC，大幅超越 PatchCore（81.0%）。\n> **信息覆盖度**：`Full PDF`（已完整核对 CVPR 2025 正文 10 页及 Eqs. 1–5、Algorithm 1、Tables 1–7、Figs. 1–5；开源代码：https://github.com/zhang0jhon/LogSAD ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - MVTec-AD、VisA 上的主流方法偏向检测划痕、凹陷等局部**结构异常**，面对部件数量错误、颜色与标签不一致、位置对称性违背等**逻辑异常**表现薄弱。\n  - 直接用 LMM（如 LLaVA、Mini-Gemini）进行视觉推理虽能识别部分属性，但在精确计数、左右方位区分等组合推理上存在严重幻觉与事实性错误（Fig. 5）。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 将“**高层逻辑规则规划**”与“**测试期视觉细粒度检测**”彻底解耦：仅在离线阶段用 GPT-4V 生成兴趣物体词表和可验证的组合规则，推理期交由冻结视觉/语言基础模型在 Patch、区域（Interest）和规则（Composition）三个粒度上分别打分并校准融合。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体架构：冻结 OpenCLIP ViT-L/14（DataComp-1B）+ DINOv2 ViT-L/14 + SAM ViT-H/16（输入 $448\\times 448$，4 阶段特征上采样至 $64\\times 64$）。包含三条分支：\n- **Patch 分支**：基于正常库（全量时用 greedy coreset 下采样）做余弦最近邻最大距离 $s_p = \\max(\\mathbf{1} - \\frac{mn^\\top}{\\|m\\|\\|n\\|})$（Eq. 1）；\n- **Interest 分支**：利用 SAM + CLIP 开放词表分割出兴趣区域 mask，平均池化后做二分图匹配 $s_{in}$（Eqs. 2–3）；\n- **Composition 分支**：用 CLIP 零样本属性分类核验 MoT 规则是否被违反，输出二值分 $s_c \\in \\{0,1\\}$（Eq. 4）；\n- **校准与融合**：统计正常验证集均值/标准差做 Z-score + Sigmoid 标准化后取 `max`（Eq. 5）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M004 | Match-of-Thought（MoT 思维匹配规则生成） | `少量正常示例图 + 自然语言约束描述` -> `兴趣目标列表 (含背景词) + 组合匹配规则` | 离线调用 GPT-4V 通过多步提示提取前景/背景词表（背景词用于提升开放词表分割精度）与结构化组合规则，规避测试期直接问 LMM 引发的计数与空间幻觉。 | 高 | 需领域具备可被自然语言明确描述的对象与逻辑规则；多晶硅微结构等无日常语义词表场景适用度受限。 |\n| M005 | Interest-Granularity Hungarian Bipartite Matcher（区域集合匈牙利二分图匹配） | `查询图区域特征集 P (i×d), 正常库集合 Q (j×d)` -> `最小权匹配平均余弦距离 s_in` | 通过开放词表分割得到区域级 mask 并平均池化特征，将异常检测重述为二分图最小权匹配（Hungarian 算法，Eqs. 2–3），自然建模区域组成与数量分布变化。 | 中 | 默认依赖 SAM+CLIP 产生高质量区域分割；**在无语义工业纹理上可替换为无监督超像素/连通域特征集合**。 |\n| M006 | Validation-Statistics Z-Score + Sigmoid Score Calibration | `多分支异构原始异常分 s_k + 正常验证集` -> `对齐到 (0,1) 的标准化分 g((s_k - μ_k)/σ_k)` | 使用正常验证集上的无偏均值/标准差 $(\\mu_k, \\sigma_k)$ 标准化异构检测器得分，再经 Sigmoid 函数 $g(\\cdot)$ 对齐量纲，解决多分支分数不可比问题（Eq. 5）。 | 高 | 需要独立干净的正常验证集估计 $(\\mu, \\sigma)$；注意原文 `max` 融合为 OR 门，只能放大告警，**若用于抑制误报需改写为门控加权**。 |\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：MVTec LOCO（全量 1,772 训练 / 304 验证 / 1,568 测试，及 1/2/4-shot）、MVTec-AD 与 VisA（few-shot）。\n- **核心结论（Tables 1–4）**：\n  - **MVTec LOCO 全量 Image AUROC**：LogSAD **90.2%**（超越训练式 GRAD 87.5%、SINBAD 86.8%、THFR 86.0%，大幅领先同为免训练的 PatchCore 81.0%、SPADE 68.8%）。\n  - **MVTec LOCO 分项（Table 3）**：Logical **89.3%** / Structural **93.1%**（Avg **91.2%**，高于 EfficientAD 90.7%）。\n  - **MVTec LOCO Few-shot（Table 2）**：1-shot **78.5%** / 2-shot **82.1%** / 4-shot **86.3%**（Avg **82.3%**，较 PromptAD 72.4% 提升约 10–17 个点）。\n  - **MVTec-AD / VisA Few-shot（Table 4）**：MVTec-AD 1/2/4-shot Image **96.1 / 96.5 / 97.0%**、Pixel **97.0 / 97.3 / 97.6%**；VisA Image **88.2 / 90.0 / 93.0%**、Pixel **97.6 / 97.8 / 98.1%**。\n- **关键消融发现（Tables 6–7, MVTec LOCO）**：\n  - **分支互补性（Table 6, full-data）**：Patch 强结构弱逻辑（93.1 vs 71.8）；Composition 强逻辑弱结构且不受正常样本数影响（78.2 vs 58.0）；Interests 最均衡（81.7 / 80.6）。\n  - **融合增益（Table 7）**：仅 Patch `81.0%`（$F_1$-max 81.3%）→ 仅 Interests `80.7%` → Patch+Interests `85.1%` → Patch+Composition `86.4%` → 三者校准融合 **`90.2%`（$F_1$-max 88.8%）**。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **多基础模型开销重，且开放词表分割难迁移到无自然语言语义的纹理工业图**：完整方案需同时加载 GPT-4V、SAM ViT-H/16、OpenCLIP ViT-L/14 和 DINOv2 ViT-L/14；对多晶硅晶粒/微裂纹等缺乏日常语义词表的工业缺陷，CLIP 文本提示和开放词表分割容易失效。（*潜在补强方向：仅复用 `M005` 的区域集合思想和 `M006` 的验证集校准机制，分割层改用无监督邻域/超像素。*）\n2. **Eq. (5) 的 `max` 融合是“单向 OR 门”**：只要任一分支高分即判异常，擅长提高逻辑缺陷召回，却**无法利用可靠的正常结构证据去压制 Patch 分支的误报（假阳性）**。（*潜在补强方向：改为基于匹配可靠度的非对称门控校准。*）\n3. **区域匹配不含几何/拓扑一致性**：Interest 分支只池化区域外观特征做二分图匹配，缺乏像素级或 Patch 级的双向几何/空间关系约束。（*潜在补强方向：引入 P003 的双向互惠一致性约束。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P001（Dinomaly）**：`M006` 验证集 Z-score 校准可直接对齐“检索距离（AnomalyDINO）”与“重建误差（Dinomaly）”两种量纲不同的异常证据；同时 Dinomaly 缺乏的区域/逻辑视角恰是 LogSAD 强项。\n  - 与 **P003（ZeroCo）**：LogSAD 的二分图匹配解决“无序集合元素对应”，ZeroCo 的交叉注意力互惠代价体解决“密集空间几何对应”，二者分别覆盖语义集合与几何拓扑两个层面的匹配。\n- **与历史知识库的联想点**：暂无历史库（Day 1），`M006` 作为通用多分支异常分数校准标准工具留档。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/zhang0jhon/LogSAD`；关联 PatchCore（CVPR 2022）、SAM-CLIP（CVPR 2024）、PSAD（AAAI 2024）。\n"
    },
    {
      "id": "P003",
      "file": "knowledge-base/papers/P003_2026-12-25_zeroco.md",
      "dateAdded": "2026-12-25",
      "title": "Cross-View Completion Models are Zero-shot Correspondence Estimators",
      "shortTitle": "ZeroCo（跨视角补全模型即零样本密集对应关系估计器）",
      "authors": "Honggyu An et al.",
      "venueYear": "CVPR 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/CVPR2025/papers/An_Cross-View_Completion_Models_are_Zero-shot_Correspondence_Estimators_CVPR_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.25/An_Cross-View_Completion_Models_are_Zero-shot_Correspondence_Estimators_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.25/An_Cross-View_Completion_Models_are_Zero-shot_Correspondence_Estimators_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Dense Correspondence",
        "3D Vision",
        "Cross-View Pretraining"
      ],
      "tags": [
        "Zero-Shot Matching",
        "CroCo-v2",
        "Cross-Attention",
        "Reciprocity",
        "Multi-Frame Depth"
      ],
      "tldr": "针对现有工作（DUSt3R/MASt3R 等）只利用 CroCo-v2 解码器特征而忽视交叉注意力图几何信息的局限 → 揭示跨视角补全（CVC）交叉注意力与自监督匹配代价体数学同构，提出 Pre-Softmax 双向互惠融合推理策略 → 零样本下 HPatches-240 AEPE 降至 9.41（DINOv2 为 28.08），轻量头 ZeroCo-flow/depth 达多基准 SoTA。",
      "moduleIds": [
        "M005",
        "M006",
        "M007",
        "M008"
      ],
      "bodyMarkdown": "# P003 · ZeroCo（跨视角补全模型即零样本密集对应关系估计器）\n\n> **一句话定位（TL;DR）**：针对现有工作（DUSt3R/MASt3R 等）只利用 CroCo-v2 解码器特征而忽视交叉注意力图几何信息的局限 → 揭示跨视角补全（CVC）交叉注意力与自监督匹配代价体数学同构，提出 Pre-Softmax 双向互惠融合推理策略 → 零样本下 HPatches-240 AEPE 降至 9.41（DINOv2 为 28.08），轻量头 ZeroCo-flow/depth 达多基准 SoTA。\n> **信息覆盖度**：`Full PDF`（已完整核对 CVPR 2025 正文 13 页及 Eqs. 1–7、Tables 1–7、Figs. 1–4；补充材料 MegaDepth 与耗时显存数据来自用户摘录并单独标注；开源代码：https://github.com/cvlab-kaist/ZeroCo ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 跨视角补全预训练（CVC，如 CroCo/CroCo-v2，遮挡 90% 目标图并参考源图重建）虽然推动了 DUSt3R、MASt3R 等 3D 突破，但其内部表征机理尚未厘清；此前方法仅提取编码器/解码器特征做相关性匹配或接头，未能充分利用最核心的几何线索。\n  - DINOv2、扩散模型（DIFT / SD-DINO）等在极端视角变换或大几何形变下匹配误差骤增（HPatches-Original AEPE 均 > 100）。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 跨视角补全解码器的**交叉注意力图（Cross-Attention Map）**与经典自监督密集匹配中的**代价体（Cost Volume）**在计算链路与重建目标上高度同构（Fig. 2）。\n  - 可视化证明（Fig. 3 & Fig. 4）：CroCo 交叉注意力图比编码器/解码器特征相关性**锐利得多且噪声极低**，真正的几何对应知识主要存储在交叉注意力而非特征描述子中。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n骨干采用冻结的 CroCo-v2（ViT-Large 24 层编码器 + 12 层解码器）。ZeroCo-zeroshot 在推理时对原图对 $(I_t, I_s)$ 与交换图对 $(I_s, I_t)$ 分别前向，提取所有解码层 **Softmax 之前**的 Q-K 点积代价图并跨层平均、转置相加实现双向互惠，最后经 `softargmax` 输出密集流（可选 dense zoom-in 精细化）；有监督变体 ZeroCo-flow 与 ZeroCo-depth 在冻结代价体上增加轻量聚合与上采样/DPT 头。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M007 | Pre-Softmax Reciprocal Cross-Attention Cost Volume（未归一化双向互惠交叉注意力代价体） | `图像对 (I_t, I_s)` -> `双向互惠代价体 C' (h×w×h×w) 与光流 F` | 提取 **Softmax 之前**的 $C^l(i,j)=D_t^{l,Q}(i)\\cdot D_s^{l,K}(j)$，避免 Softmax 单向归一化破坏对称性，按 $C' = \\frac{1}{L}\\sum_l C^l + (\\frac{1}{L}\\sum_l C^l_{\\text{swap}})^T$（Eq. 7）融合双向互惠证据。 | 高（思想可迁移至任意相似度矩阵） | 完整版需两图双向过 CroCo-v2（补充材料用户摘录：RTX 3090、224×224、关 zoom-in 约 100.5 ms/对、1.61 GB 显存）；隐含“同物理场景/物体”强几何假设。 |\n| M008 | Cost Aggregation & Target-Axis-Only Upsampling Head（目标轴独立上采样代价聚合头） | `低分辨率代价体 C_att + 解码特征 D_{t->s}` -> `高分辨率精细代价体 C''` | 先经双向融合代价聚合模块 $\\mathcal{T}_c$ 精修粗代价体，再使用**仅沿目标轴上采样、避免与源轴交互**的浅层卷积头 $\\mathcal{U}(C')$ 恢复细节，保护源轴匹配分布完整性。 | 中 | 需有监督匹配数据训练（如 DPED-CityScapes-ADE + MegaDepth）；适合从粗 ViT Patch 代价体恢复细粒度定位。 |\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **零样本密集匹配（Tables 1–2, AEPE↓）**：\n  - **HPatches-240**：ZeroCo **9.41**（vs DINOv2 28.08、DIFT_SD 29.06、DIFT*\\_ADM 26.14、SD-DINO 29.19、CroCo Enc+Dec 35.84）。\n  - **HPatches-Original**：ZeroCo **35.39**（vs DINOv2 121.41、DIFT*\\_ADM 100.78、CroCo Enc+Dec 153.68）。\n  - **ETH3D**：ZeroCo **12.72**（vs DIFT_SD 25.69、DINOv2 42.64、CroCo Enc+Dec 59.39）。\n  - *补充材料数据（用户提供，未在正文 PDF 重复出现）*：MegaDepth 零样本 AEPE 47.63（对照 DINO 85.04）；RTX 3090 224×224 关闭 dense zoom-in 约 100.5 ms/图像对、1.61 GB 显存。\n- **有监督几何任务（Tables 3–6）**：\n  - **ZeroCo-flow**：HPatches-Original AEPE **13.61**（超越 MASt3R 17.01、DUSt3R 17.56）；ETH3D **2.88**（接近使用 MIX14 更大数据的 MASt3R 2.62）。\n  - **ZeroCo-depth**：KITTI AbsRel **0.090** / RMSE **4.128** / $\\delta_1$ **0.915**；Cityscapes 动态物体 AbsRel **0.127**（优于 DynamicDepth 0.143）；KITTI 图像噪声下（当前帧）mDEE **0.118** / mRR **0.967**（大幅优于 DualRefine 0.268 / 0.801）。\n- **关键消融发现（Table 7, HPatches-240 AEPE↓）**：\n  - **(I) Encoder-corr**：47.52；**(II) Decoder-corr**：44.63；**(III) Cross-attn 裸基线**：**10.85**（证明交叉注意力图是质变源头）。\n  - **(IV) + Reciprocity**：降至 **10.24**（双向互惠显著降错）。\n  - **极其关键的实证细节 (V)–(VIII)**：加 **L2-Norm 或 Softmax** 在单向时有益（10.85 → 10.66 / 10.53），**但在开启 Reciprocity 后反而变差**（10.24 → **10.34 / 10.45**）！验证了**必须在未归一化的 pre-softmax 空间做双向互惠融合**。\n  - **(IX) + Dense zoom-in**：进一步降至 **9.41**。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **强几何同源假设（跨个体随机纹理不成立）**：CroCo 预训练与 ZeroCo 评估默认 $(I_t, I_s)$ 是**同一物理 3D 场景/物体**的不同视角；当两张图是**不同工业个体且内部纹理随机分布**（如不同多晶硅电池片的晶粒分布）时，像素级几何对应并不成立，直接强套 CroCo 匹配会制造伪对应噪声。（*潜在补强方向：迁移其 `M007` 的 Pre-Softmax 双向互惠思想到特征空间检索，先验证匹配可靠性再决定是否引入完整 CroCo。*）\n2. **成对推理成本随记忆库线性增长**：每张查询图若与 $K$ 张参考图做双向交叉注意力需运行 $2K$ 次解码器，不适合直接遍历大规模正常样本库。（*潜在补强方向：粗检索筛选 Top-1/Top-k 原型图，或仅在多视角固定模板场景下启用。*）\n3. **原生 ViT 分辨率较粗**：不开启 dense zoom-in 或上采样头时，精细边缘与微裂纹级别定位受限于 Patch 网格。\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P001（Dinomaly）**：在多视角工业场景（如 Real-IAD）中，ZeroCo 跨图聚焦对齐恰好弥补单图 Dinomaly 面对视角差的性能落差（89.3% vs 单类别 92.0%）。\n  - 与 **P002（LogSAD）**：LogSAD 提供区域集合匹配（`M005`）和分数校准（`M006`），ZeroCo 的互惠代价体可作为更精细的几何一致性证据来源，或将 `M007` 的 pre-softmax 双向互惠准则直接迁入 AnomalyDINO 的 Patch 检索矩阵。\n- **与历史知识库的联想点**：暂无历史库（Day 1）。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/cvlab-kaist/ZeroCo`；关联 CroCo-v2（ICCV 2023）、DUSt3R（CVPR 2024）、MASt3R（arXiv 2024）。\n"
    },
    {
      "id": "P004",
      "file": "knowledge-base/papers/P004_2026-12-26_unioncut.md",
      "dateAdded": "2026-12-26",
      "title": "Ensemble Foreground Management for Unsupervised Object Discovery",
      "shortTitle": "UnionCut / UnionSeg（集成前景联合管理用于无监督目标发现）",
      "authors": "Ziling Wu et al.",
      "venueYear": "ICCV 2025 Highlight",
      "sourceUrl": "https://openaccess.thecvf.com/content/ICCV2025/papers/Wu_Ensemble_Foreground_Management_for_Unsupervised_Object_Discovery_ICCV_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.26/Wu_Ensemble_Foreground_Management_for_Unsupervised_Object_Discovery_ICCV_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.26/Wu_Ensemble_Foreground_Management_for_Unsupervised_Object_Discovery_ICCV_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Unsupervised Object Discovery",
        "Salient Object Detection",
        "Self-Supervised ViT"
      ],
      "tags": [
        "Foreground Prior",
        "Min-Cut",
        "Ensemble Voting",
        "Knowledge Distillation",
        "DINO"
      ],
      "tldr": "针对无监督目标发现（UOD）依赖脆弱启发式前景先验（易将背景误判为前景、不知何时停止迭代）的瓶颈 → 提出基于 784 个全 Patch 种子 min-cut 投票集成的 **UnionCut** 及其蒸馏替代模型 **UnionSeg** → 无需重改 UOD 主干即可提升 LOST/TokenCut/FOUND/CutLER 在定位、显著性与自监督实例分割基准上的表现（DUTS-TE 上 FOUND+UnionCut IoU 66.0% → 66.7%、MaxF 75.4% → 76.7%，CutLER+UnionSeg MaxF +18.1%）。",
      "moduleIds": [
        "M006",
        "M009",
        "M010",
        "M012"
      ],
      "bodyMarkdown": "# P004 · UnionCut / UnionSeg（集成前景联合管理用于无监督目标发现）\n\n> **一句话定位（TL;DR）**：针对无监督目标发现（UOD）依赖脆弱启发式前景先验（易将背景误判为前景、不知何时停止迭代）的瓶颈 → 提出基于 784 个全 Patch 种子 min-cut 投票集成的 **UnionCut** 及其蒸馏替代模型 **UnionSeg** → 无需重改 UOD 主干即可提升 LOST/TokenCut/FOUND/CutLER 在定位、显著性与自监督实例分割基准上的表现（DUTS-TE 上 FOUND+UnionCut IoU 66.0% → 66.7%、MaxF 75.4% → 76.7%，CutLER+UnionSeg MaxF +18.1%）。\n> **信息覆盖度**：`Full PDF`（已完整核对 ICCV 2025 正文 12 页及 Eqs. 1–7、Tables 1–6、Figs. 1–5；开源代码：https://github.com/YFaris/UnionCut ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有 UOD 方法（LOST、TokenCut、FOUND、MaskCut/CutLER）在缺乏标注时面临两大难题：1）无法可靠判断发现的区域是前景还是背景；2）图像中目标数量未知，固定迭代次数易导致欠分割或过分割。\n  - 先前方法采用的“前景先验”均属启发式规则假设（如“前景面积小于背景”、“宽度不超过 95%”、“不太可能同时占满 3–4 个角”、“背景占至少两条边”等），在复杂或多目标场景下极易失效。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 将“判断前景联合区域（foreground union）”重述为**并行集成学习问题**：把图像中每个 Patch 作为独立种子构建一个弱分类器（Unit Voter, UV）做图割（min-cut），聚合全部弱分类器投票即可形成强分类器，利用统计学稳定性压倒单一启发式假设。\n  - 再利用**IoU 门控自去噪蒸馏**将慢速图割集成压缩为单个冻结 ViT + `1×1` 卷积的端到端头（UnionSeg），兼得高速度与高于教师模型的精度。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体数据流：图像缩放至 $224\\times 224$ → 冻结 **DINO ViT-S/8**（注意：原文 Sec. 3.1/4 实现细节写明提取 $28\\times 28 = 784$ 个 Patch 最后一层的 L2 归一化 **Key 向量** $K$，而部分实验表集成对象使用 ViT-S/16 或 ViT-B/8）→ **UnionCut**：对每个 Patch $p_f$ 构建有向图，以 $B_f=\\{p_b \\mid b\\neq f, k_b^T k_f < 0\\}$ 为反种子集合，8 邻域 n-link（Eq. 1）与 Source/Target t-link（Eqs. 2–3）求解 min-cut 得 $m_f$；聚合 784 票得背景热图 $A(x,y)=\\sum m_f(x,y)$（Eq. 4），反转为前景热图 $H(x,y)=255-255\\frac{A-\\min A}{\\max A-\\min A}$（Eq. 5）→ Mean-Shift 聚类取上半中心二值化 + 四角反转先验得 $U_{\\text{cut}}$。**UnionSeg**：冻结 DINO ViT-S/8 + 可学习 `1×1` 卷积 + Sigmoid 直接输出软前景概率 $U_{\\text{seg}}^s$。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M009 | Unit-Voter Min-Cut Ensemble Foreground Union（全 Patch 种子图割集成前景先验） | `冻结 DINO 最后层 L2 归一化 Key 特征 (28×28×d)` -> `连续前景热图 H (Eq. 5) / 二值联合 Mask U_cut` | 对全部 784 个 Patch 并行构建 min-cut 弱分类器（$B_f$ 为负余弦反种子，n-link 与 t-link 见 Eqs. 1–3），投票聚合后反转并经 Mean-Shift + 四角先验二值化。无训练但可提供高召回前景覆盖先验。 | 高（独立视觉证据） | **极慢**：Table 6 实测 Intel 14700KF + RTX 4070Ti Super 上仅 **0.1 FPS（~10 s/图）**；在多晶随机纹理等无“显著前景物体”的图上不适用。 |\n| M010 | IoU-Gated Self-Denoising Distillation（IoU 门控自去噪蒸馏头 UnionSeg） | `图像 / 冻结 DINO ViT-S/8 特征` -> `连续前景置信度图 U_seg^s ∈ (0,1) 与二值 Mask U_seg^h` | 仅在冻结 ViT 后接 `1×1` Conv + Sigmoid；以 $L=U_{\\text{cut}}$（若 $\\mathrm{IoU}(U_{\\text{seg}}^h, U_{\\text{cut}})<0.5$）否则 $U_{\\text{seg}}^h$（Eq. 6）做动态自纠错标签，前 100 iter 附加教师监督项 $\\mathbf{1}(\\text{iter}<100)\\Lambda$（Eq. 7）。 | 高（仅需 1×1 卷积头，可复用已训练权重） | Table 6 实测 **125 FPS**（比 UnionCut 快 **1250×**）；在 DUTS-TR（10,553 图）上蒸馏训练 600 iter（bs=50, lr=0.05, 每 50 iter 衰减至 95%, AdamW）。 |\n\n> **关键工程发现（面向 S3OD 候选纠错）**：\n> - 二值化的 $U_{\\text{cut}}$ 会丢失内部响应强度差异；评估两个候选 Mask 的对称差集像素时，直接读取 **UnionSeg 连续软概率 $U_{\\text{seg}}^s$**（首选，兼顾高精确率与 125 FPS）或 **UnionCut 反转连续热图 $H$（Eq. 5）**（仅小规模 dev 核对用）比硬二值 Mask 信息量高得多。\n> - 原文 Sec. 4.4 明确区分了两者分工：**UnionSeg 精确率更高（80.9% vs 70.7%），更适合判断某个候选区域“是不是前景”**；**UnionCut 召回率更高（84.6% vs 78.6%），更适合判断多目标发现“是否已全部覆盖”**。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：\n  - 单目标发现（CorLoc, Table 1）：PASCAL VOC07 / VOC12 / COCO20K；\n  - 无监督显著性检测（Acc / IoU / maxFβ, $\\beta=0.3$, Table 2）：DUT-OMRON / DUTS-TE / ECSSD；\n  - 自监督实例分割（AP, Table 3）：COCO20K / COCO val2017；\n  - 前景联合质量（P / R / IoU / CorUnion, Table 4 & Figs. 4–5）：VOC12 像素标注子集（2,913 图）。\n- **核心结论**：\n  - **Table 2（显著性检测，与用户摘录一致）**：\n    - `FOUND(ViT-S/16)‡`：DUTS-TE IoU **66.0% → 66.7% (+UnionCut) / 66.6% (+UnionSeg)**，maxFβ **75.4% → 76.7% / 77.1%**；DUT-OMRON IoU **60.8% → 61.8% / 61.7%**，maxFβ **69.4% → 71.2% / 71.7%**；ECSSD IoU **81.0% → 80.6% / 80.2%（略降）**，maxFβ **93.0% → 93.3% / 93.4%**。\n    - `TokenCut(ViT-S/16)`：DUTS-TE maxFβ **75.5% → 80.2% (+UnionCut) / 80.6% (+UnionSeg)**；ECSSD maxFβ **87.4% → 91.0%**。\n    - `CutLER(ViT-B/8)† + UnionSeg`：DUTS-TE IoU **46.5% → 61.4% (+14.9)**，maxFβ **54.2% → 72.3 (+18.1)**。\n  - **Table 1（单目标发现 CorLoc）**：TokenCut VOC07/VOC12/COCO20K 从 68.8/72.1/58.8 → +UnionCut 69.2/72.3/62.1 → +UnionSeg **69.7/72.7/62.6**；CutLER+UnionSeg COCO20K **70.7 → 72.4**。\n  - **Table 4（VOC12 前景联合精度）**：FOUND（P 69.2 / R 81.1 / IoU 57.9）、ProMerge（73.4 / 78.4 / 59.9）、**UnionCut（P 70.7 / R 84.6 / IoU 60.9）**、**UnionSeg（P 80.9 / R 78.6 / IoU 65.7）**。\n  - **Table 6（PDF 已核实推理速度与硬件！）**：Python 3.11.9 / PyTorch 2.3.1 / CUDA 12.1，**Intel 14700KF + NVIDIA RTX 4070Ti Super**：FOUND 2 FPS、ProMerge 3 FPS、**UnionCut 0.1 FPS（约 10 秒/图）**、**UnionSeg 125 FPS**。\n- **关键消融发现（Table 5, TokenCut CorLoc）**：\n  - **贡献最大的组件**：集成投票 `aU` 在多场景复杂的 COCO20K 上贡献最大（58.8 → **62.0**, +3.2）；蒸馏 `d`（UnionSeg）进一步全面拉升（VOC07 69.2→69.7 / VOC12 72.3→72.7 / COCO20K 62.1→62.6）。\n  - **边际增益与边界条件**：四角先验 `cp` 贡献温和（VOC07 +0.2 / COCO20K +0.1）；而在 ECSSD 等高对比度单物体数据集上，给已很强的 FOUND 加前景先验会导致 IoU 略微下降（81.0 → 80.6/80.2），说明**盲目用全局前景先验覆盖强候选可能引入误伤**。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **UnionCut 原版计算开销过高（0.1 FPS），不适合直接大规模批跑**：原文 4.3 节也承认，在 ImageNet 全量上跑 UnionCut 需要 **4 周（18 进程并行）**，因此实际部署必须优先采用 UnionSeg（125 FPS）或仅在小规模开发集上运行 UnionCut 对比验证。（*潜在补强方向：使用 `M010` UnionSeg 连续概率图，或在低分辨率特征缓存上做一次近似验证。*）\n2. **仅刻画“像前景”，缺少显式“不像背景”的第三方面证据**：在伪装目标或复杂杂乱背景（与前景特征高度相似）场景下，仅依赖图内 Key 相似度投票容易发生背景渗漏（leakage）。（*潜在补强方向：与 **P006（EASE）** 的外部环境原型库背景检索构成正交双证据。*）\n3. **跨不同基础模型（DINO ViT-S/8）与其他检测分支分数不可直接相加**：UnionSeg 软概率与 S3OD Pred IoU、DINOv2 背景相似度分布量纲不同。（*潜在补强方向：跨日复用 **P002（LogSAD）** 的 `M006` 正常/开发集 Z-Score 校准对齐尺度。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P005（DSS）**：DSS Table 6 暴露出即使接入 7B 多模态大模型仍有显著候选选择 Oracle 差距；UnionSeg 的 125 FPS 连续前景置信度可直接作为 DSS 成对锦标赛（`M012`）的超轻量前景裁判信号。\n  - 与 **P006（EASE）**：构成完美的**“前景联合先验（UnionCut/UnionSeg）× 外部背景剥离（EASE）”对偶证据**——两者互相校验，不一致时拒绝改选，避免单证据翻车。\n- **与历史知识库的联想点**：\n  - 复用 **P002（LogSAD）** 的 `M006`（验证集 Z-Score + Sigmoid 分数校准）：统一 `M010` UnionSeg（DINO ViT-S/8）与 `P006`（DINOv2）两套异构分支的分数尺度，并沿用 Day 1 Idea 1 的“可靠时才干预、冲突时弃权”思想。\n  - 注：P004 面向显著前景物体假设，**不应硬套至多晶硅（Poly）随机晶粒微裂纹检测**（Anti-Forcing）。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/YFaris/UnionCut`；关联 FOUND（CVPR 2023）、TokenCut（CVPR 2022）、CutLER（CVPR 2023）、ProMerge（ECCV 2024）。\n"
    },
    {
      "id": "P005",
      "file": "knowledge-base/papers/P005_2026-12-26_dss.md",
      "dateAdded": "2026-12-26",
      "title": "Discover, Segment, and Select: A Progressive Mechanism for Zero-shot Camouflaged Object Segmentation",
      "shortTitle": "DSS（发现-分割-选择：渐进式零样本伪装目标分割）",
      "authors": "Yilong Yang et al.",
      "venueYear": "CVPR 2026",
      "sourceUrl": "https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_Discover_Segment_and_Select_A_Progressive_Mechanism_for_Zero-shot_Camouflaged_CVPR_2026_paper.pdf",
      "pdfPath": "pdfs/2026.12.26/Yang_Discover_Segment_and_Select_A_Progressive_Mechanism_for_Zero-shot_Camouflaged_CVPR_2026_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.26/Yang_Discover_Segment_and_Select_A_Progressive_Mechanism_for_Zero-shot_Camouflaged_CVPR_2026_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Camouflaged Object Segmentation",
        "Zero-Shot Segmentation",
        "MLLM Reasoning"
      ],
      "tags": [
        "Discover-Segment-Select",
        "Pairwise Selection",
        "Leiden Clustering",
        "Part Composition",
        "SAM2"
      ],
      "tldr": "针对两阶段零样本 COS（MLLM 定位 → SAM 分割）在伪装场景下定位不准、多实例漏检且无纠错机制的瓶颈 → 提出 **Discover-Segment-Select（DSS）** 三阶段框架：DINOv2 特征 Leiden 聚类 + 迭代部件整合（PC）+ 相似度框去重（SBG）产出多候选，再经启发式初筛与自底向上成对锦标赛选模（SMS） → COD10K 零样本 $F_\\beta^w$ 0.849 / MAE 0.022 / $S_\\alpha$ 0.887 / $E_\\phi$ 0.942，显著领先 Qwen+SAM2 基线。",
      "moduleIds": [
        "M006",
        "M010",
        "M011",
        "M012",
        "M014"
      ],
      "bodyMarkdown": "# P005 · DSS（发现-分割-选择：渐进式零样本伪装目标分割）\n\n> **一句话定位（TL;DR）**：针对两阶段零样本 COS（MLLM 定位 → SAM 分割）在伪装场景下定位不准、多实例漏检且无纠错机制的瓶颈 → 提出 **Discover-Segment-Select（DSS）** 三阶段框架：DINOv2 特征 Leiden 聚类 + 迭代部件整合（PC）+ 相似度框去重（SBG）产出多候选，再经启发式初筛与自底向上成对锦标赛选模（SMS） → COD10K 零样本 $F_\\beta^w$ 0.849 / MAE 0.022 / $S_\\alpha$ 0.887 / $E_\\phi$ 0.942，显著领先 Qwen+SAM2 基线。\n> **信息覆盖度**：`Full PDF`（已完整核对 CVPR 2026 正文 10 页，并以页面图像核验核心公式 Eqs. 1–8、Tables 1–6、Figs. 1–6；开源代码：https://github.com/ynulonger/DSS ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 主流零样本 COS 管线（如 GenSAM、ProMaC、RDVP-MSD、Qwen+SAM2）依赖 MLLM 或 CLIP 直接输出框/点提示再送 SAM，但 MLLM 偏向高层语义而忽视细粒度纹理线索，在低对比度伪装场景下易出现**过/欠分割、误检以及多实例严重漏检**（Fig. 6 显示随着实例数从 1 增至 3+，基线性能大幅滑坡）。\n  - 既有流程缺少**多候选生成后的质量裁决（Select）阶段**，提示错了就一步错到底。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 将发现阶段从“纯语言驱动”转向“**视觉特征一致性驱动（FOD）+ 语言提示（VLOS）互补**”，并显式引入**渐进式成对比较（Pairwise Tournament）**而非一次性将全部候选丢给 MLLM（减少选择空间过大的幻觉）。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体三阶段管线（Table 1 超参：$r=0.5$, $\\epsilon=1.0$, $\\tau=0.95$, $K=5$）：\n1. **Discover (FOD)**：冻结 DINOv2 提取 Patch 特征 $X$ → PCA 降至 16 维 → **Leiden 聚类**（自动决定簇数，避免 K-means 固定 K 偏置）→ **Part Composition (PC)** 迭代软更新聚合碎片部件（Eqs. 1–4）→ **SBG** 计算前背景余弦自相似度图并按 Pearson 相关阈值 $\\tau=0.95$ 合并去重后抽框（Eqs. 5–6）。\n2. **Segment**：将 SBG 框输入 SAM2（ViT-L）得候选池 $M_{\\text{FOD}}$，并把 Qwen2.5-VL+SAM2 的 VLOS Mask 纳入候选池（赋予 top-K 均值初分）。\n3. **Select (SMS)**：用 $s_i = \\mathrm{corr}(m_i, \\mathbf{sim}_i) + (1 - \\mathrm{BC}(m_i))$（Eq. 7，其中 $\\mathrm{BC}$ 为边界接触率）初筛出 Top-$K$ 候选，再由 Qwen2.5-VL-7B 从**最低分两张开始**逐轮成对 PK（Eq. 8），共 $K-1$ 轮输出最终 Mask。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M011 | Feature-Coherence Part Composition（特征一致性迭代部件整合 PC） | `Patch 特征 X + 初始聚类二值图 Y_c` -> `收敛的软/二值对象区域图 Y^(t)` | 迭代按距背景/前景质心欧氏距离差更新软概率 $y_i^{(t)}=\\sigma(\\|x_i-\\mu_b^{(t-1)}\\|_2-\\|x_i-\\mu_f^{(t-1)}\\|_2)$（Eqs. 1–2），最小化类内紧致度减类间分离度能量 $E^{(t)}$（Eq. 3）直至 $\\|E^{(t)}-E^{(t-1)}\\|<\\epsilon$（Eq. 4）。 | 高（无训练，纯特征聚类精化） | 低算力（DINOv2 PCA-16 后迭代几次收敛，属 FOD 7.74s 的一部分）；无监督目标碎片合并通用，易与 `P006` `M014` 统一。 |\n| M012 | Heuristic-Pruned Bottom-Up Pairwise Mask Tournament（启发式初筛 + 自底向上成对锦标赛选模 SMS） | `原图 I + 候选 Mask 集合 M_FOD + 相似度图 sim_i` -> `最终优选 Mask m̂` | 先用自相似相关性与边界接触率惩罚 $s_i=\\mathrm{corr}(m_i,\\mathbf{sim}_i)+(1-\\mathrm{BC}(m_i))$（Eq. 7）裁剪到 Top-$K$，再**从最低分两张起**逐轮成对比较决出胜者（Eq. 8），降低一次性多选幻觉。 | 高（排序框架与裁判模型解耦，可将 MLLM 替换为轻量双证据打分器） | **原版 MLLM 极慢**：Table 3 实测 Qwen2.5-VL-7B 占 **30.59s/图（总耗时 72.9%）** 与 **17.90 GB 显存**，**不适合直接搬到 CPU 项目**；且传整张掩膜图 $I\\odot m_a, I\\odot m_b$ 浪费注意力在重合区域。 |\n\n> **关键公式与图表核验备注**：\n> - Table 2 标题写 `CHAMELEON(87)` 而正文 Sec. 4.1 写 `76 images`，系原文排版笔误；此外 **DSS Table 2 中引用的 `EASE` 在 COD10K 列误复制了 NC4K 的数值（.833/.039/.866/.915）**，引用 EASE 成绩时**必须**以 EASE 原文（`P006`）Table 2 为准（COD10K+SAM-ViT-H: $S_\\alpha$ 0.856 / $E_\\phi$ 0.914 / $F_\\beta^w$ 0.801 / $M$ 0.028）。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：CAMO-Test（250）、NC4K（4,121）、COD10K-Test（2,026）、CHAMELEON（正文 76 / Table 2 表头标 87）；指标为 $F_\\beta^w\\uparrow, M\\downarrow, S_\\alpha\\uparrow, E_\\phi\\uparrow$；消融综合分 $\\text{score} = \\frac{S_\\alpha + E_\\phi + F_\\beta^w}{3} - M$。硬件：单张 **RTX 3090 24GB**。\n- **核心结论（Table 2）**：\n  - **COD10K**：Qwen+SAM2（$F_\\beta^w$ 0.827 / $M$ 0.027 / $S_\\alpha$ 0.873 / $E_\\phi$ 0.930）→ DSS **0.849 / 0.022 / 0.887 / 0.942**。\n  - **NC4K**：Qwen+SAM2（0.846 / 0.037 / 0.875 / 0.924）→ DSS **0.870 / 0.031 / 0.891 / 0.940**。\n  - **CAMO**：Qwen+SAM2（0.741 / 0.085 / 0.790 / 0.849）→ DSS **0.766 / 0.078 / 0.808 / 0.870**。\n  - **CHAMELEON**：Qwen+SAM2（0.785 / 0.045 / 0.838 / 0.884）→ DSS **0.848 / 0.034 / 0.883 / 0.926**。\n  - **效率（Table 3, CHAMELEON）**：总计 **41.96s/图** = FOD **7.74s** + Mask Gen **3.63s** + **SMS 30.59s（72.9%）**；显存 **17.90 GB**（低于 ProMaC 32.85 GB 与 RDVP-MSD 31.51 GB，但总耗时是 RDVP-MSD 18.05s 的 2.32 倍）。\n- **关键消融发现**：\n  - **PC 与 FOD 互补（Table 4, Ideal Seg. 上界）**：仅 Leiden（.778/.797/.689）或仅 PC（.758/.814/.761）均低于 Leiden+PC（.820/.863/.790，在 CHAMELEON 与 CAMO 上**不靠 MLLM 发现即超越 VLOS** .791/.708）；三者全开（Leiden+PC+VLOS）达 **.892 / .888 / .823**。\n  - **SBG 多实例优势（Table 5, 3+ 实例子集）**：NC4K³⁺ $F_\\beta^w$ .795→**.818**、$S_\\alpha$ .812→**.839**；COD10K³⁺ $F_\\beta^w$ .723→**.745**、$S_\\alpha$ .794→**.821**。\n  - **SMS 与 Ideal Seg. 的巨大 Oracle 差距（Table 6 — 今日最关键洞察！）**：\n    - **CAMO**：VLOS .708 → DSS .737 vs **Ideal Seg. .823**（仍有 **0.086** 选择差距！）；\n    - **NC4K**：.845 → .869 vs **.895**（差距 0.026）；\n    - **COD10K**：.850 → .871 vs **.892**（差距 0.021）；\n    - **CHAMELEON**：.791 → .852 vs **.888**（差距 0.036）。\n    - 说明**候选池本身已经很好，真正的性能瓶颈卡在“选择器（Selector）”不够可靠**——这与 S3OD 三候选重排序面临的本质问题是完全同构的！\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **SMS 选择器既极慢又未达 Oracle 上界**：依赖 Qwen2.5-VL-7B 逐对对比整图掩膜 $I\\odot m_a, I\\odot m_b$，占去 72.9% 的推理时间（30.59s/图）且在 CAMO 上仍距 Ideal Seg. 差 0.086。（*潜在补强方向：只聚焦两候选的**对称差集像素** $m_a \\triangle m_b$，并用轻量 `P004` UnionSeg 前景概率 + `P006` EASE 背景证据替代 7B MLLM 裁判。*）\n2. **Part Composition (`M011`) 的背景质心仅来自图内初始聚类，易受伪装混淆污染**：若 Leiden 初始簇把部分背景并入前景，迭代时可能将误差固化。（*潜在补强方向：用 `P006` EASE 的外部环境原型库为 PC 提供干净的背景锚点。*）\n3. **缺少明确的“弃权/拒绝改选”机制**：当两个候选差异微小或视觉证据相互矛盾时，强制选优可能将原本正确的候选换错。（*潜在补强方向：加入置信差阈值与证据冲突弃权门控。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P004（UnionCut/UnionSeg）**：`M010` UnionSeg 125 FPS 软前景图为 `M012` 成对锦标赛提供几乎零开销的独立前景裁判信号。\n  - 与 **P006（EASE）**：**数学结构高度对偶！** DSS 的 `M011` PC 本质是在图内做**多步迭代 L2 质心对比更新**，而 EASE 的 `M014` SR 是在图内做**单步余弦原型对比精化**；把 EASE 外部环境库作为 `M011` 的初始背景锚点，可实现二者无缝融合。\n- **与历史知识库的联想点**：\n  - 复用 **P002（LogSAD）** 的 `M006` 验证集 Z-Score 校准：用于对齐替代 MLLM 后的前景证据、背景证据与边界接触率 $\\mathrm{BC}$ 三个异构裁判打分的量纲。\n  - 呼应 Day 1 Idea 1 的“证据冲突时保持原排序”理念：用对称差集 + 门控弃权保护已有强候选排序（如 S3OD Pred IoU）。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/ynulonger/DSS`；关联 SAM2（2024）、Qwen2.5-VL（2025）、RDVP-MSD（ACM MM 2025）。\n"
    },
    {
      "id": "P006",
      "file": "knowledge-base/papers/P006_2026-12-26_ease.md",
      "dateAdded": "2026-12-26",
      "title": "Shift the Lens: Environment-Aware Unsupervised Camouflaged Object Detection",
      "shortTitle": "EASE（转换视角：环境感知的无监督伪装目标检测）",
      "authors": "Ji Du et al.",
      "venueYear": "CVPR 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/CVPR2025/papers/Du_Shift_the_Lens_Environment-Aware_Unsupervised_Camouflaged_Object_Detection_CVPR_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.26/Du_Shift_the_Lens_Environment-Aware_Unsupervised_Camouflaged_Object_Detection_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.26/Du_Shift_the_Lens_Environment-Aware_Unsupervised_Camouflaged_Object_Detection_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Camouflaged Object Detection",
        "Unsupervised Segmentation",
        "Retrieval-Augmented Vision"
      ],
      "tags": [
        "Environment Prototype",
        "G2L Retrieval",
        "Self-Retrieval",
        "KDE Adaptive Threshold",
        "DINOv2"
      ],
      "tldr": "针对伪装目标与背景视觉特征高度相似、直接前景-背景对比难以分离的痛点 → 提出“倒掉水只留玻璃球（pour off the water）”的反向视角，利用 **DiffPro** 构建纯净环境原型库，结合 **G2L 全局到局部检索**、**SR 图内对比自检索**与 **KDE-AT 双峰自适应阈值**剥离环境 → 无训练无 SAM 下 COD10K 达 $S_\\alpha$ 0.773 / $E_\\phi$ 0.866 / $F_\\beta^w$ 0.656 / $M$ 0.040（超 SOTA ~10%），接 SAM-ViT-H 达 .856/.914/.801/.028。",
      "moduleIds": [
        "M006",
        "M007",
        "M011",
        "M013",
        "M014",
        "M015"
      ],
      "bodyMarkdown": "# P006 · EASE（转换视角：环境感知的无监督伪装目标检测）\n\n> **一句话定位（TL;DR）**：针对伪装目标与背景视觉特征高度相似、直接前景-背景对比难以分离的痛点 → 提出“倒掉水只留玻璃球（pour off the water）”的反向视角，利用 **DiffPro** 构建纯净环境原型库，结合 **G2L 全局到局部检索**、**SR 图内对比自检索**与 **KDE-AT 双峰自适应阈值**剥离环境 → 无训练无 SAM 下 COD10K 达 $S_\\alpha$ 0.773 / $E_\\phi$ 0.866 / $F_\\beta^w$ 0.656 / $M$ 0.040（超 SOTA ~10%），接 SAM-ViT-H 达 .856/.914/.801/.028。\n> **信息覆盖度**：`Full PDF`（已完整核对 CVPR 2025 正文 12 页及 Eqs. 1–13、Tables 1–5、Figs. 1–4；开源代码：https://github.com/xiaohainku/EASE ；另注明仓库环境依赖与显存说明系用户摘录）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有 COD 方法大多聚焦“如何在背景里找到隐藏前景”，而伪装场景下前后景特征本身高度相似（Fig. 1 左），直接比较内部特征相似度（如 TokenCut、LOST、FOUND）会导致前景-背景区分度大幅崩塌。\n  - 若直接从网页或训练集中收集背景原型，容易受“目标-环境共现（如花朵常伴随蜜蜂）”污染，扭曲背景相似度分布。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **“即使两个特征彼此相似，它们对第三方环境原型库的相似度分布也未必一致”**（Sec. 2.2）。与其找水里的玻璃球，不如直接把水倒掉——先用纯净外部环境原型库识别显著环境，再反转得到目标。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（默认冻结 **DINOv2-ViT-L/14**，输入 $476\\times 476$，FAISS 加速检索）：\n1. **DiffPro（Sec. 3.1, Eq. 1）**：LLaVA-1.5-7B 询问显著环境类别（比识别伪装目标更容易、不易幻觉）→ Stable Diffusion v1-5 按 `\"a photo of [class]\"` 为每类生成 $l=32$ 张纯净无目标环境图 → DINOv2 提取局部特征 $P_{i,j}^l$ 与全局均值池化特征 $P^g$。\n2. **G2L 检索（Sec. 3.2, Eqs. 2–4）**：对测试图每个 Patch 计算与库中 Top-$N$（$N=1024$）全局原型的平均余弦相似度 → KDE-AT 得粗背景 Mask $M_c$；用 $M_c$ 池化出 $F_{\\text{map}}$ 检索 Top-$K$（$K=64$）最相似环境图构建局部子库 → 局部 Patch 检索得精背景 Mask $M_f$，合成 $M_1 = (M_c+M_f)/2$。\n3. **SR 自检索（Sec. 3.3, Eqs. 5–10）**：为弥补生成环境图与真实图之间的分布落差，用 $M_1$ 在当前图内部池化出背景原型 $P^b$ 与前景原型 $P^f$（Eqs. 5–6），计算对比相似度 $S_{i,j}^s = S_{i,j}^b - S_{i,j}^f$（Eq. 9）→ 归一化后经 KDE-AT 得 $M_2$，最终反转输出前景 $M = 1 - (M_1+M_2)/2$（Eq. 10）。\n4. **KDE-AT（Sec. 3.4, Eqs. 11–13）**：用高斯核（Scott's Rule 带宽 $b=(hw)^{-1/(d+4)}$）估计相似度概率密度，取**双峰谷底极小值**作为逐图自适应阈值。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M013 | Global-to-Local Background Prototype Retrieval（全局到局部背景原型检索 G2L） | `查询图 Patch 特征 F + 外部环境库 {(P^g, P^l)}` -> `粗/精背景相似度图与 Mask (M_c, M_f)` | 先以 Top-$N$ 全局原型平均余弦初筛环境（避免全量局部库检索的 $hw\\times$ 爆炸），再用粗掩膜池化特征 $F_{\\text{map}}$ 检索 Top-$K$ 风格匹配图像组成精简子库做逐 Patch 细检（Eqs. 2–4）。 | 高（**可直接复用已公开环境库或替换为真实正常样本库**） | 无需运行 48GB DiffPro；检索阶段仅需 FAISS + DINOv2 特征（用户摘录仓库说明：检索约 12GB 显存）。 |\n| M014 | Contrastive Self-Retrieval Refinement（图内前背景对比自检索 SR） | `查询图特征 F + 外部粗背景 Mask M_1` -> `对比相似度图 S^s = S^b - S^f 与精修 Mask M_2` | 利用外部掩膜 $M_1$ 在查询图**自身**内部池化出 $(P^b, P^f)$（Eqs. 5–6），以余弦差值拉开前景-背景分布间隙（Eq. 9），弥合外部库与目标图的域偏移。 | 高（纯矩阵运算，零额外模型参数） | 假设图内确实同时存在一定比例的前景与背景区域；在**纯正常无缺陷工业图**上易把正常纹理内部涨落放大成伪对比。 |\n| M015 | KDE-AT Bimodal Inter-Peak Adaptive Thresholding（核密度估计双峰谷底自适应阈值） | `任意一维相似度分布 S (hw,)` -> `逐图自适应二值化阈值 τ*` | 采用高斯 KDE + Scott's Rule 带宽 $b=(hw)^{-1/(d+4)}$（Eqs. 11–13）拟合分布，自动定位双峰之间的谷底极小值，替代人工网格搜索固定阈值。 | 中（适合前背景共存的双峰分布） | **关键失效边界**：在**纯正常硅片（Poly）**等单峰分布图像上不存在真正双峰，强行寻找谷底会导致阈值漂移、误报激增。 |\n\n> **硬件与源码备注**：原文 Sec. 4.1 明确实验运行于 **NVIDIA L20** + FAISS。用户提供的仓库摘录信息（Python 3.8、Torch 1.11 + CUDA 11.3、已公开预提取环境图像、完整 DiffPro 推荐 48GB 显存而仅检索需 12GB）作为工程部署参考单列于此，不与 PDF 正文混淆。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：CHAMELEON（76）、CAMO（250）、COD10K（2,026）、NC4K（4,121），指标 $S_\\alpha\\uparrow, E_\\phi\\uparrow, F_\\beta^w\\uparrow, M\\downarrow$；另在海洋动物分割 MAS3K（1,141）与 RMAS500（500）上测试泛化。\n- **核心结论**：\n  - **Table 1（纯无监督，无 SAM / 无 CRF）**：\n    - `EASE (DINOv2-ViT-L/14)`：CHAMELEON .819 / .899 / .741 / .044；CAMO .749 / .831 / .684 / .098；**COD10K .773 / .866 / .656 / .040**；NC4K .800 / .884 / .735 / .056。\n    - 轻量骨干对照 `EASE (DINOv2-ViT-S/14)` 亦达 COD10K .720 / .804 / .582 / .079，远超 TokenCut/FOUND/VoteCut（后者 COD10K $S_\\alpha$ 最高 0.690）。\n  - **Table 2（Prompt-based 接入 SAM，注意以此为准，勿用 DSS Table 2 误抄数字）**：\n    - `EASE + SAM-ViT-H`：**COD10K $S_\\alpha$ 0.856 / $E_\\phi$ 0.914 / $F_\\beta^w$ 0.801 / $M$ 0.028**；CHAMELEON .853 / .912 / .812 / .044；CAMO .777 / .841 / .748 / .099；NC4K .849 / .902 / .815 / .051。\n    - `EASE + HQSAM-ViT-H`：**COD10K .866 / .918 / .811 / .023**，逼近甚至超越部分全监督方法（如 FDNet/ZoomNet/SegMaR）。\n  - **Table 5（海洋生物泛化）**：MAS3K .780 / .868 / .682 / .048；RMAS500 .720 / .822 / .585 / .049。\n- **关键消融发现**：\n  - **DiffPro 来源对比（Table 3, COD10K）**：直接用训练集遮罩前景的 `GT` 背景原型（.759/.846/.641/.058）**反而不如**爬虫 `Web`（.770/.862/.654/.044）与 `DiffPro`（**.773/.866/.656/.040**），证明干净无共现污染的环境库极具价值。\n  - **检索模块递进增益（Table 4, COD10K）**：\n    - (a) 全局固定阈值：.737 / .830 / .600 / .048；\n    - (b) + **KDE-AT**：.749 / .838 / .615 / .045（$S_\\alpha$ +1.2, $F_\\beta^w$ +1.5）；\n    - (c) + **G2L**：.763 / .857 / .639 / .043（$S_\\alpha$ +1.4, $F_\\beta^w$ +2.4）；\n    - (d) + **SR**：**.773 / .866 / .656 / .040**（$S_\\alpha$ +1.0, $F_\\beta^w$ +1.7）。\n  - **超参鲁棒性（Fig. 4）**：$l=32, N=1024, K=64$ 附近曲线平缓；DINOv2 **最后一层**特征表现最优。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **DiffPro 全量构建显存门槛高，且跨领域需替换原型库**：完整 LLaVA+SD+DINOv2 流程重，但在工业缺陷检测（如 Poly）或 CPU 候选纠错场景中，完全可以直接复用作者公开环境库，或用**正常无缺陷样本特征库**直接替代 SD 生成。（*潜在补强方向：迁移 `M013` G2L 与 `M014` SR 到 Poly 正常晶粒缓存，并强制与等规模随机参考库做对照实验。*）\n2. **KDE-AT (`M015`) 与 SR (`M014`) 的“双峰/前景存在”隐含假设**：在纯正常多晶硅片或无目标背景图上，相似度呈单峰而非双峰，KDE-AT 谷底切分与 SR 强行对比都会制造假阳性。（*潜在补强方向：工业场景下必须用 **P002 `M006` 正常验证集 Z-Score 校准**替代 `M015`，并加入高分疑似裂纹硬保护门控。*）\n3. **单靠背景反转缺乏显式前景连贯性与多实例区分**：反转得到的整体 Mask 在多实例或弱边界处仍需配合候选生成/选择机制。（*潜在补强方向：与 **P004** 前景先验及 **P005** 多实例 FOD/成对排序结合。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P004（UnionCut/UnionSeg）**：正交的**“背景剥离证据（EASE）× 前景联合证据（UnionSeg/UnionCut）”**，为 S3OD 对称差集候选纠错提供双向交叉验证。\n  - 与 **P005（DSS）**：`M014` SR（单步余弦前景-背景对比）与 `M011` PC（多步迭代 L2 质心对比）数学同构，用 EASE 外部环境库锚定 PC 的背景质心可避免初始聚类漂移。\n- **与历史知识库的联想点**：\n  - 复用 **P002（LogSAD）** `M006`（正常验证集 Z-Score 校准）：既解决跨模型（DINOv2 vs DINO ViT-S/8）分数尺度对齐，也替代 `M015` KDE-AT 在纯正常 Poly 晶粒图上的单峰失效问题。\n  - 复用 **P003（ZeroCo）** `M007`（Pre-Softmax 双向互惠准则）：与 `M013` G2L 子库结合，检验正常晶粒 Patch 在风格匹配子库中是否满足反向互惠认可，进一步区分罕见正常晶粒与微裂纹。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/xiaohainku/EASE`；关联 FOUND（CVPR 2023）、VoteCut/CuVLER（CVPR 2024）、FAISS（2019）。\n"
    },
    {
      "id": "P007",
      "file": "knowledge-base/papers/P007_2026-12-27_insid3.md",
      "dateAdded": "2026-12-27",
      "title": "INSID3: Training-Free In-Context Segmentation with DINOv3",
      "shortTitle": "INSID3（基于 DINOv3 的免训练上下文分割与位置偏差消除）",
      "authors": "Claudia Cuttano et al.",
      "venueYear": "CVPR 2026 Oral",
      "sourceUrl": "https://openaccess.thecvf.com/content/CVPR2026/papers/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf",
      "pdfPath": "pdfs/2026.12.27/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.27/Cuttano_INSID3_Training-Free_In-Context_Segmentation_with_DINOv3_CVPR_2026_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "In-Context Segmentation",
        "Dense Matching",
        "Self-Supervised ViT"
      ],
      "tags": [
        "Training-Free",
        "DINOv3",
        "Positional Bias",
        "Orthogonal Projection",
        "Dual-Space Clustering"
      ],
      "tldr": "针对 DINOv3 密集 Patch 特征存在强位置偏差、导致跨图把“同位置不同语义”的 Patch 错误匹配的痛点 → 提出用单张高斯噪声图经 SVD 估计偏差子空间并正交投影去偏，同时保留原特征做图内层次聚类与反向近邻聚合的双空间免训练框架 → 在 9 个单样本分割基准上平均 mIoU 达 **55.1%**（超越 GF-SAM 47.6%、仅将 GF-SAM 换为 DINOv3 的 47.0% 及加去偏后的 48.8%）。",
      "moduleIds": [
        "M006",
        "M007",
        "M016",
        "M017"
      ],
      "bodyMarkdown": "# P007 · INSID3（基于 DINOv3 的免训练上下文分割与位置偏差消除）\n\n> **一句话定位（TL;DR）**：针对 DINOv3 密集 Patch 特征存在强位置偏差、导致跨图把“同位置不同语义”的 Patch 错误匹配的痛点 → 提出用单张高斯噪声图经 SVD 估计偏差子空间并正交投影去偏，同时保留原特征做图内层次聚类与反向近邻聚合的双空间免训练框架 → 在 9 个单样本分割基准上平均 mIoU 达 **55.1%**（超越 GF-SAM 47.6%、仅将 GF-SAM 换为 DINOv3 的 47.0% 及加去偏后的 48.8%）。\n> **信息覆盖度**：`Full PDF`（已核对 CVPR 2026 Oral 正文、Eqs. 3–14、Tables 1–3 及 Fig. 7；另注明附录推理耗时与仓库环境信息来自用户摘录并单独标注；开源代码：https://github.com/visinf/INSID3 ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - DINOv3 虽然在局部几何与语义表征上大幅升级，但其密集 Patch 嵌入带有显著的**位置偏差（Positional Bias）**：跨两张不同图像时，位于相同二维坐标的 Patch 会呈现异常高的余弦相似度，与真实语义无关（论文推测可能源于 DINOv3 的 Gram anchoring 强制局部一致性带来的副效应）。\n  - 现有依赖 SAM 的上下文分割方法（如 Matcher、GF-SAM）模型庞大（如 GF-SAM 达 945M 参数），且跨图匹配时易受位置偏差误导。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **重要前置边界（Sec. 3.1）**：这种强空间位置依赖在 **DINOv2 中明显更弱**，但在 DINOv3 上极为突出。\n  - **双空间分工哲学**：位置偏差会严重破坏**跨图语义匹配（cross-image matching）**，因此跨图匹配应使用正交去偏后的特征 $\\tilde{\\mathbf{F}}$；而**图内区域聚合（intra-image grouping）**恰恰受益于原始特征的空间连贯性，因此应保留原始特征 $\\mathbf{F}$。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n默认配置：冻结 **DINOv3-L**（304M 参数，特征维度 $D=1024$），输入分辨率 $1024\\times 1024$。整体流程：\n1. **噪声子空间估计与正交投影（Eqs. 3–4）**：将单张高斯噪声图 $\\mathbf{I}^{\\text{noise}} \\sim \\mathcal{N}(\\mathbf{0}, \\mathbf{1})$ 输入冻结编码器 $\\Phi$ 得 $\\mathbf{F}^{\\text{noise}} = \\Phi(\\mathbf{I}^{\\text{noise}}) \\in \\mathbb{R}^{P\\times D}$；做 SVD 分解 $\\mathbf{F}^{\\text{noise}} = \\mathbf{U}\\mathbf{\\Sigma}\\mathbf{V}^\\top$，取前 $s$ 个右奇异向量构成位置偏差基底 $\\mathbf{B} = \\mathbf{V}_{[:, 1:s]}$（DINOv3-L 默认固定 $s=500$），分别对参考图与目标图特征做正交投影 $\\tilde{\\mathbf{F}}^r = \\mathbf{F}^r(\\mathbf{I}_D - \\mathbf{B}\\mathbf{B}^\\top)$、$\\tilde{\\mathbf{F}}^t = \\mathbf{F}^t(\\mathbf{I}_D - \\mathbf{B}\\mathbf{B}^\\top)$。\n2. **Stage 1（区域分解）**：在**原始目标特征** $\\mathbf{F}^t$ 上做层次凝聚聚类（Agglomerative Clustering，阈值 $\\tau=0.6$），得到互不相交的候选簇 $\\{\\mathcal{G}_1,\\dots,\\mathcal{G}_K\\}$。\n3. **Stage 2（反向近邻定位，Eqs. 6, 9–11）**：用去偏特征 $\\tilde{\\mathbf{F}}$ 对每个目标 Patch $i$ 在参考图中检索最近邻 $\\mathrm{NN}(i)=\\arg\\max_{j\\in\\Omega}\\langle\\tilde{\\mathbf{F}}_i^t, \\tilde{\\mathbf{F}}_j^r\\rangle$，仅保留落入前景掩膜 $\\mathbf{M}^r$ 的匹配集合 $\\mathcal{C}_{\\text{NN}}=\\{i\\mid \\mathbf{M}^r_{\\mathrm{NN}(i)}=1\\}$（隐式把参考图背景 Patch 用作负样本），选出跨图相似度最高的种子簇 $\\mathcal{G}^*=\\arg\\max_{\\mathcal{G}_k\\in\\mathcal{C}_{\\text{cand}}} s_k^{\\text{cross}}$。\n4. **Stage 3（乘法双空间聚合，Eqs. 13–14）**：联合去偏跨图相似度 $s_k^{\\text{cross}}$ 与原特征图内自相似度 $s_k^{\\text{intra}}=\\langle\\bar{\\mathbf{p}}_k^t,\\bar{\\mathbf{p}}_*^t\\rangle$，按 $S_k = s_k^{\\text{cross}}\\cdot s_k^{\\text{intra}}$ 打分，保留 $S_k\\ge\\alpha$（$\\alpha=0.2$）的区域并经双线性上采样与 CRF 后处理输出 Mask。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M016 | Noise-Estimated Positional Bias Orthogonal Projection（噪声子空间位置偏差正交投影） | `冻结 ViT 密集特征 F ∈ R^(P×D) + 单张噪声图 I^noise` -> `去偏特征 F̃ = F(I_D - BB^T)` | 仅用 1 张纯高斯噪声图通过冻结编码器并做 SVD，离线提取前 $s$ 个主右奇异向量作为位置偏差子空间并正交剔除（Eqs. 3–4），零训练、零额外参数。 | 高（离线计算一次投影矩阵 $\\mathbf{I}_D-\\mathbf{B}\\mathbf{B}^\\top$） | **核心适用前提**：在 DINOv3 上收益显著（$s=500$ 对应 DINOv3-L），Sec. 3.1 指出 DINOv2 偏差明显更弱；若场景中“固定位置”本身有语义（如光伏栅线），全量去除会损失结构信息。 |\n| M017 | Dual-Space Multiplicative Cluster Aggregation（双空间乘法簇聚合与反向近邻定位） | `原始特征 F^t + 去偏特征 (F̃^t, F̃^r) + 参考掩膜 M^r` -> `聚合后目标区域 Mask` | 在原始特征 $\\mathbf{F}^t$ 上凝聚聚类生成一致区域（$\\tau=0.6$），用去偏特征 $\\tilde{\\mathbf{F}}$ 做反向近邻过滤背景负样本，再以 $S_k = s_k^{\\text{cross}}\\cdot s_k^{\\text{intra}}$ 乘法融合跨图语义与图内连贯性（$\\alpha=0.2$）。 | 高（无需 SAM2，可替代重型区域提议） | 需先确保跨图目标具备可匹配纹理或语义；工业异常检测中可将反向近邻改造为正常特征库核验，并作为无-SAM 的区域内聚约束来源。 |\n\n> **工程环境与附录耗时备注（用户摘录，非正文 PDF 核心表）**：Python 3.10、Torch 2.7.1、CUDA 12.6；附录在 RTX 4090、`1024²` 输入下约 `302 ms/对图`；支持 DINOv3 S/B/L 并提供 Colab Demo，但需先获取官方 DINOv3 权重权限。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **Table 1（9 个单样本分割基准 mIoU）**：\n  - `INSID3 (DINOv3-L, 304M)` Avg **55.1%**（LVIS-92i `41.8`, COCO-20i `57.6`, ISIC `54.4`, SUIM `54.9`, iSAID `52.1`, X-Ray `78.8`, PASCAL-Part `50.5`, PACO-Part `38.7`, PerMIS `67.0`）。\n  - 对比：`GF-SAM`（DINOv2+SAM, 945M）Avg **47.6%**；`GF-SAM†`（DINOv3+SAM）Avg **47.0%**；**`GF-SAM† + our debias` Avg `48.8%`（+1.8）**；`Matcher` Avg **46.0%**；`SegIC` Avg **44.1%**；`DiffewS` Avg **40.1%**。\n- **Table 2（SPair-71k 语义对应 PCK@0.05 / 0.10 / 0.15 / 0.20）**：\n  - `DINOv3-S`：26.8→27.9 / 43.8→45.7 / 53.2→55.6 / 59.8→62.6（**+2.8**）；\n  - `DINOv3-B`：29.2→32.3 / 45.0→50.0 / 54.0→59.9 / 59.8→66.4（**+6.6**）；\n  - `DINOv3-L`：32.7→33.6 / 50.6→52.0 / 60.3→62.1 / 66.4→68.6（**+2.2**）。\n- **关键消融发现（Table 3 & Fig. 7）**：\n  - **Table 3（COCO-20i / PASCAL-Part mIoU）**：无聚类（阈值 0.55）仅 `44.2 / 35.4` → 粗聚类（$\\tau=0.5$ 无聚合）`50.6 / 31.1` → 细聚类（$\\tau=0.6$ 无聚合）`42.8 / 36.2` → 仅跨图相似度 `54.6 / 48.5` → **跨图+图内双空间乘法聚合（Eq. 13）`57.6 / 50.5`**。\n  - **Fig. 7（子空间秩 $s$ 敏感性）**：$s=500$ 带来 COCO `+3.1%` / PASCAL `+2.7%` 增益；**过度投影（$s \\ge 700\\text{--}900$）会严重损伤语义表征，性能骤降**。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **强依赖 DINOv3 且“一刀切”去偏可能损伤位置敏感结构**：Sec. 3.1 明确 DINOv2 位置偏差较弱，且在光伏电致发光（EL）等场景中，**主栅线/细栅线的绝对位置本身就是正常结构证据**，直接用去偏特征替代全部特征可能丢失栅线错位/断栅等空间异常。（*潜在补强方向：构建“原特征管位置结构 + 去偏特征管随机纹理”的双空间检索，并务必加入等维随机正交投影对照实验。*）\n2. **秩 $s$ 需随骨干维度校准，且原生特征网格仍受 Patch 下采样限制**：论文固定 $s=500$ 针对 DINOv3-L（$D=1024$），迁移至 S/B 需重新选参；高分辨率输入 $1024^2$ 算力开销较高。（*潜在补强方向：与 **P008（JAFAR）** 搭配时，必须**先在原始特征上做 RoPE 引导上采样，再在跨图纹理分支做正交去偏**，避免破坏上采样器的空间位置编码对齐。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P008（JAFAR）**：**严格存在接口先后顺序**——JAFAR 强依赖 RoPE（Table 11 去掉掉点 16–25 个点），因此不能把去偏特征直接喂给 JAFAR；正确顺序是“原始特征 → JAFAR 高清化 → 仅在跨图匹配分支应用 `M016` 去偏”。\n  - 与 **P009（CorrCLIP）**：`M017` 的无-SAM 凝聚聚类机制可直接替代 CorrCLIP 中沉重的 SAM2，在缺乏自然语义边界的多晶硅纹理上构造轻量区域作用域掩膜。\n- **与历史知识库的联想点**：\n  - 与 **P003（ZeroCo）** `M007`（Pre-Softmax 双向互惠）：INSID3 的反向近邻仅是单向硬 `argmax` 过滤背景；将去偏特征接入 `M007` 未归一化双向互惠相似度，可进一步过滤跨晶粒伪匹配。\n  - 与 **P002（LogSAD）** `M006`（验证集 Z-Score 校准）：用于对齐“位置保留分支（原始特征）”与“纹理去偏分支（投影特征）”两套不同尺度的异常距离。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/visinf/INSID3`；关联 DINOv3（2025）、GF-SAM（2024）、Matcher（ICLR 2024）。\n"
    },
    {
      "id": "P008",
      "file": "knowledge-base/papers/P008_2026-12-27_jafar.md",
      "dateAdded": "2026-12-27",
      "title": "JAFAR: Jack up Any Feature at Any Resolution",
      "shortTitle": "JAFAR（任意分辨率通用特征上采样器）",
      "authors": "Paul Couairon et al.",
      "venueYear": "NeurIPS 2025",
      "sourceUrl": "https://papers.neurips.cc/paper_files/paper/2025/file/8eed150084dc3534f01ba63f9b7d32d2-Paper-Conference.pdf",
      "pdfPath": "pdfs/2026.12.27/NeurIPS-2025-jafar-jack-up-any-feature-at-any-resolution-Paper-Conference.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.27/NeurIPS-2025-jafar-jack-up-any-feature-at-any-resolution-Paper-Conference.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Feature Upsampling",
        "Vision Foundation Models",
        "Dense Prediction"
      ],
      "tags": [
        "DINOv2",
        "DINOv3",
        "SFT Modulation",
        "RoPE",
        "Value-Free Cross-Attention"
      ],
      "tldr": "针对 DINOv2/CLIP 等视觉基础模型因 14×/16× 下采样导致粗粒度特征淹没边界与细小目标的痛点 → 提出仅 **0.7M 参数**、结合高分辨率原图 Query + SFT 调制低清特征 Key + RoPE 位置编码的**无 Value 投影交叉注意力上采样器**，并通过分辨率无关的下采样自监督蒸馏训练 → 冻结 DINOv2-S/14 线性探针分割下 VOC mIoU 从双线性 `80.70%` 升至 **`84.44%`**、Cityscapes 从 `59.37%` 升至 **`61.47%`**，ADE20K 与 COCO 全面优于 FeatUp 并持平/超越重 6 倍的 LoftUp（4.3M）。",
      "moduleIds": [
        "M010",
        "M012",
        "M013",
        "M016",
        "M018",
        "M019"
      ],
      "bodyMarkdown": "# P008 · JAFAR（任意分辨率通用特征上采样器）\n\n> **一句话定位（TL;DR）**：针对 DINOv2/CLIP 等视觉基础模型因 14×/16× 下采样导致粗粒度特征淹没边界与细小目标的痛点 → 提出仅 **0.7M 参数**、结合高分辨率原图 Query + SFT 调制低清特征 Key + RoPE 位置编码的**无 Value 投影交叉注意力上采样器**，并通过分辨率无关的下采样自监督蒸馏训练 → 冻结 DINOv2-S/14 线性探针分割下 VOC mIoU 从双线性 `80.70%` 升至 **`84.44%`**、Cityscapes 从 `59.37%` 升至 **`61.47%`**，ADE20K 与 COCO 全面优于 FeatUp 并持平/超越重 6 倍的 LoftUp（4.3M）。\n> **信息覆盖度**：`Full PDF`（已核对 NeurIPS 2025 正文及附录 D–F，含 Eqs. 1–3、Tables 1–5 及 Tables 10–14；另注明仓库预训练权重清单与环境版本来自用户摘录并单独标注；开源代码：https://github.com/PaulCouairon/JAFAR ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 主流冻结视觉基础模型（DINOv2、CLIP、SigLIP、RADIO）输出步长通常为 $14\\times$ 或 $16\\times$。例如 DINOv2-S/14 在 $336\\times 336$ 输入下仅输出 $24\\times 24$ Patch 网格，细微裂纹和锐利边界极易在粗网格中被周围正常背景混合淹没。\n  - 双线性插值无法利用原图高频结构边缘；FeatUp 需要固定上采样倍率或较慢的逐图优化且在 Cityscapes/ADE20K 上甚至弱于双线性；LoftUp 依赖复杂的伪标签流程且参数量达 4.3M。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **无需学习 Value 投影的相似性重加权（$\\hat{F}_{HR}=A\\cdot F_{lr}$）**：输出特征是原始粗特征 $F_{lr}$ Token 的**凸组合（Convex Combination）**，严格保留了原 VFM 的语义度量空间，可直接即插即用接入下游检索或线性探针而零域偏移。\n  - **工业异常检测关键边界洞察**：凸组合特性意味着 JAFAR 非常擅长利用高分辨率原图边缘做**边界去混合（de-mixing boundary contamination）**，但**如果 $F_{lr}$ 中没有任何一个粗 Patch 携带异常响应，上采样器本身无法凭空“幻觉”出缺陷**。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n模块参数量仅 **0.7M**（约为 LoftUp 4.3M 的 1/6），前向链路：\n1. **轻量共享 CNN 图像编码器 + RoPE**：$I \\xrightarrow{E_\\theta} I_E \\in \\mathbb{R}^{d\\times H\\times W}$，引入旋转位置编码（RoPE）维持不同查询/键空间分辨率下的相对位置一致性。\n2. **Query 分支**：$I_E \\to I_Q \\to \\text{AdaptivePooling}(h_q\\times w_q) \\to Q$（可指定任意目标输出分辨率 $h_q\\times w_q$）。\n3. **SFT 调制 Key 分支（Eq. 2）**：$I_E \\to I_K \\to \\text{AdaptivePooling}(h_k\\times w_k) \\to \\tilde{K}$，再利用冻结低清特征 $F_{lr}$ 经线性映射生成的仿射参数 $(\\gamma_F, \\beta_F)$ 做空间特征变换调制：$K = \\gamma_F \\odot \\tilde{K} + \\beta_F$。\n4. **无 Value 交叉注意力聚合（Eq. 1）**：计算多头注意力权重 $A = \\mathrm{Softmax}(QK^\\top / \\sqrt{d})$（多头在 Softmax **之后**平均），直接输出 $\\hat{F}_{HR} = A \\cdot F_{lr}$。\n5. **分辨率无关自监督蒸馏目标（Eq. 3）**：无需高清 GT 特征，将低分辨率输入 $I_{\\text{low}}$ 送入冻结 VFM 后由 JAFAR 上采样至原生网格，监督目标为原图经冻结 VFM 的特征 $F_{\\text{target}} = \\mathrm{VFM}(I)$，损失为余弦与 L2 混合损失：$\\mathcal{L} = (1-\\cos(\\hat{F}_{\\text{pred}}, F_{\\text{target}})) + \\|\\hat{F}_{\\text{pred}} - F_{\\text{target}}\\|_2^2$（ImageNet 训练 100k steps，单张 A100 约 5 小时）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M018 | SFT-Modulated RoPE Value-Free Cross-Attention Upsampler（SFT 调制无 Value 交叉注意力特征上采样器） | `高分辨率原图 I + 冻结低清特征 F_lr (h_k×w_k×d) + 目标网格 (h_q×w_q)` -> `高分辨率对齐特征 F̂_HR (h_q×w_q×d)` | 用原图轻量 CNN 特征结合 **RoPE** 生成任意分辨率 Query，用 $F_{lr}$ 经 **SFT** 仿射调制低清 Key，再通过无 Value 投影的注意力矩阵凸组合 $A\\cdot F_{lr}$ 重建高清特征，严守原 VFM 度量空间。 | 高（仅 0.7M 参数，直接复用作者预训练权重即可零训练插拔） | 须按骨干对应权重加载；单 A100（bs=1, input 448）仅上采样前向：`56²` **4.0 ms / 0.6 GB**、`224²` **16.6 ms / 1.1 GB**、`448²` **94.0 ms / 7.7 GB**；**严禁在进入前先去除位置信息（依赖 RoPE）**。 |\n| M019 | Resolution-Agnostic Downsampled-Input Self-Supervision（分辨率无关下采样自监督蒸馏目标） | `成对图像 (I_low, I) + 冻结基础模型 VFM` -> `Cosine + L2 特征蒸馏损失` | 将降采样图像特征上采样回原图特征网格进行对齐监督，无需任何下游分割标注或昂贵高清伪标签，即可泛化至训练未见过的极端上采样倍率（如 `8²→896²`）。 | 高（训练式迁移至垂直工业骨干或特定域微调） | 若用公开权重可跳过训练；若针对特定工业域（如 EL 光伏）重新微调上采样器，需注意避免把高频正常噪声误当边界信号。 |\n\n> **工程环境与开源权重备注（用户摘录，非正文 PDF 核心表）**：作者仓库提供 `DINOv2-S/B` 与 `DINOv3-S/B/L` 对应预训练上采样器；环境为 Python 3.10、Torch 2.4.1、CUDA 11.8。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **Table 1（冻结 DINOv2-S/14 线性探针语义分割 mIoU）**：\n  - `VOC`：Bilinear `80.70` / FeatUp `81.08` / LoftUp `84.61` / **JAFAR `84.44`**；\n  - `Cityscapes`：Bilinear `59.37` / FeatUp `56.06` / LoftUp `61.18` / **JAFAR `61.47`**；\n  - `ADE20K`：Bilinear `41.61` / FeatUp `38.80` / LoftUp `44.13` / **JAFAR `44.89`**；\n  - `COCO`：Bilinear `61.46` / FeatUp `61.43` / LoftUp `65.98` / **JAFAR `66.20`**。\n  - 亦验证了 `DINOv2-B/14`、`DINOv2-S/14-reg`、`SigLIP2-B/16`、`CLIP-B/16`、`RADIOv2.5-B/16` 跨骨干通用性。\n- **下游密集任务（Tables 2–4）**：\n  - **深度估计（Table 2, DINOv2-S/14 $\\delta_1\\uparrow$）**：COCO `69.06 → 77.79`、VOC `67.62 → 75.93`、ADE20K `65.87 → 71.93`。\n  - **零样本开放词表分割（Table 3, CLIP-B/16）**：MaskCLIP+JAFAR Avg **`39.00`**（vs Bilinear `34.48`, FeatUp `34.71`, LoftUp `37.90`）。\n  - **nuScenes BeV 分割（Table 4 & Table 14, DINOv2-S/14）**：SimpleBeV `31.75 → 36.59`、PointBeV `34.89 → 37.20`、BeVFormer `33.72 → 36.54`，仅增加 **3%–10% GFLOPs**。\n- **关键消融发现（Table 5 & Tables 10–13）**：\n  - **架构消融（Table 5, VOC / Cityscapes / ADE20K / COCO）**：完整 `Cosine+L2 + SFT Key Mod + Cross-Attn` 达 **`83.55 / 60.86 / 43.91 / 65.56`**；去掉 SFT Key Mod 降至 `81.90 / 59.09`；仅用 L2 损失降至 `82.93 / 59.56`。\n  - **RoPE 消融（Table 11 — 极其关键）**：移除 RoPE 后高分辨率彻底崩塌——Cityscapes `448²` 从 **`60.86` 暴跌至 `36.09`**（**-24.77**），VOC `448²` 从 **`83.55` 暴跌至 `67.22`**（**-16.33**）。\n  - **极端倍率鲁棒性（Table 10）**：从 `8²` 上采样至 `896²` 仍稳定不崩溃。\n  - **效率与显存（Tables 12–13, 单 A100, bs=1, 输入 448, 0.7M 参数）**：\n    - 推理耗时：`56²` **4.0 ms**、`112²` **5.7 ms**、`224²` **16.6 ms**、`448²` **94.0 ms**（对比 `Large Image ×8` 的 `6.2 / 34.7 / 348 / 5,558 ms` 与 `Strided` 的 `11.4 / 136.0 / 2,482 / 48,090 ms`）；\n    - 前向显存：`56²` **0.6 GB**、`112²` **0.6 GB**、`224²` **1.1 GB**、`448²` **7.7 GB**（注意：仅上采样器自身前向开销，不含骨干与完整 AD 检索库）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **全局注意力复杂度随 Key 数量二次增长（Appendix F）**：每个 Query 均需对全部 Key 做注意力计算，当输入特征网格达到 `64×64` 或更高时显存与耗时急剧上升。（*潜在补强方向：光伏 AD 与 S3OD 候选纠错建议从 **`48² / 56²`** 起步，不要盲目拉高至 `224²/448²`。*）\n2. **凸组合上限——无法“无中生有”恢复完全丢失的微裂纹**：因 $\\hat{F}_{HR}=A\\cdot F_{lr}$，若原 `24×24` 特征中某个极细裂纹信号已被完全压平，JAFAR 只能锐化边界而无法创造新的缺陷特征；此外在视觉上变锐利并不自动等价于检测 AUROC 提升。（*潜在补强方向：实验必须对照“直接增大 DINOv2 输入分辨率”基线，并单独监测细裂纹 Recall 与正常误报。*）\n3. **上采样仍会残留少量伪影，且每个骨干需独立权重（NeurIPS Checklist）**：高倍率下若局部纹理强烈（如多晶硅晶粒），需警惕原图纹理边沿诱发伪异常边界。（*潜在补强方向：搭配 **P009** 软化区域约束或 **P006** `M013` 正常晶粒原型库交叉过滤。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P009（CorrCLIP）**：**绝佳互补！** CorrCLIP Table 4 明确暴露将掩膜下采样至粗网格会造成严重定量误差（`21²→84²` VOC21 从 `64.7 → 70.2`），但作者因朴素上采样耗时显存过重而止步于 `42²`——**JAFAR 正好以 0.7M 参数低成本填补这一高分辨率特征瓶颈**。\n  - 与 **P007（INSID3）**：严格注意串联顺序，JAFAR 强依赖 RoPE（Table 11），必须在原始特征上先做 JAFAR 上采样，再于跨图纹理分支按需施加 `M016` 去偏投影。\n- **与历史知识库的联想点**：\n  - 直接赋能 **P006（EASE）** `M013`（G2L 背景原型检索，及用户收藏的 `2026-12-26#idea-2 GrainEnv-AD`）：正常参考图与查询图经同一 `M018` 上采样流（如 `24²→48²`）后，显著降低细裂纹与正常晶粒边界的混叠。\n  - 赋能 **P004（UnionSeg）** `M010` & **P005（DSS）** `M012`（Day 2 `DiffDual-Select`）：为 S3OD 候选对称差集 $M_1\\triangle M_2$ 中的细长边界带提供亚 Patch 级高分辨率表征。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/PaulCouairon/JAFAR`；关联 FeatUp（ICLR 2024）、LoftUp（2025）、LiFT（2024）。\n"
    },
    {
      "id": "P009",
      "file": "knowledge-base/papers/P009_2026-12-27_corrclip.md",
      "dateAdded": "2026-12-27",
      "title": "CorrCLIP: Reconstructing Patch Correlations in CLIP for Open-Vocabulary Semantic Segmentation",
      "shortTitle": "CorrCLIP（重构 CLIP Patch 相关性以实现免训练开放词表分割）",
      "authors": "Dengke Zhang et al.",
      "venueYear": "ICCV 2025 Oral",
      "sourceUrl": "https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_CorrCLIP_Reconstructing_Patch_Correlations_in_CLIP_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.27/Zhang_CorrCLIP_Reconstructing_Patch_Correlations_in_CLIP_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.27/Zhang_CorrCLIP_Reconstructing_Patch_Correlations_in_CLIP_for_Open-Vocabulary_Semantic_Segmentation_ICCV_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Open-Vocabulary Segmentation",
        "Correlation Reconstruction",
        "Vision-Language Models"
      ],
      "tags": [
        "Training-Free",
        "CLIP",
        "SAM2",
        "DINO",
        "Scope Reconstruction"
      ],
      "tldr": "针对免训练开放词表分割（OVSS）中 CLIP 末尾自注意力跨语义区域胡乱交互、相关性图噪声大的瓶颈 → 提出 **Scope Reconstruction（SR 区域作用域限制）**、**Value Reconstruction（VR 用 DINO $Q_D+K_D$ 相似度重构注意力权重）**、**Feature Refinement（FR 空间/语义双分支精修）**与 **Map Correction（MC 区域众数投票修正）** → 在 8 个 OVSS 基准上 ViT-L/14 平均 mIoU 从此前最优 `45.2%`（SC-CLIP）大幅跃升至 **`53.6%`**（+8.4%），ViT-B/16 达 **`51.0%`**（+5.2%）。",
      "moduleIds": [
        "M011",
        "M013",
        "M017",
        "M018",
        "M020",
        "M021",
        "M022"
      ],
      "bodyMarkdown": "# P009 · CorrCLIP（重构 CLIP Patch 相关性以实现免训练开放词表分割）\n\n> **一句话定位（TL;DR）**：针对免训练开放词表分割（OVSS）中 CLIP 末尾自注意力跨语义区域胡乱交互、相关性图噪声大的瓶颈 → 提出 **Scope Reconstruction（SR 区域作用域限制）**、**Value Reconstruction（VR 用 DINO $Q_D+K_D$ 相似度重构注意力权重）**、**Feature Refinement（FR 空间/语义双分支精修）**与 **Map Correction（MC 区域众数投票修正）** → 在 8 个 OVSS 基准上 ViT-L/14 平均 mIoU 从此前最优 `45.2%`（SC-CLIP）大幅跃升至 **`53.6%`**（+8.4%），ViT-B/16 达 **`51.0%`**（+5.2%）。\n> **信息覆盖度**：`Full PDF`（已视觉核对 ICCV 2025 Oral 正文第 4–8 页，含 Eqs. 2–12、Fig. 3 及 Tables 1–8；另注明仓库环境与附录 RTX 4090 测速信息来自用户摘录并单独标注；开源代码：https://github.com/zdk258/CorrCLIP/tree/master/CorrCLIPv1 ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有免训练 OVSS 方法（MaskCLIP、SCLIP、ClearCLIP、ProxyCLIP、Trident 等）虽改进了 CLIP 最后一层的 self-self 注意力，但仍未显式限制**不同语义区域 Patch 之间的交互范围（inter-class correlations）**，导致对象边界混淆与跨类污染。\n  - 同时，CLIP 自身的 `Q-K` 相似度图极度不连贯（Table 5 中 `CLIP-B Q-K` 显著劣于 `DINO-B QK-QK` 甚至劣于均匀权重 `Unif`）。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **区域内约束贡献最大（Table 2）**：仅加 SR（把注意力严格锁死在同一区域内部）就使 VOC21 从 `53.6` 飙升至 **`68.1`**（`+14.5`），Cityscapes 从 `30.5` 升至 **`42.0`**（`+11.5`）。\n  - **低分辨率量化瓶颈（Table 4）**：将精细 SAM2 Mask 下采样到粗 Patch 网格会引入严重边界量化误差；增大特征网格（`21²→42²→63²→84²`）可单调提升 SR 精度，作者仅因朴素上采样耗时/显存过高而止步于 `42×42`。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n默认实现细节（Sec. 4.2）：SAM2 采用 MAE 预训练 `Hiera-L`（$32\\times 32$ 规则点提示，`pred_iou_thresh=0.7`, `stability_score_thresh=0.7`）；区域合并采用 **DBSCAN**（$\\epsilon=0.2, \\text{min\\_samples}=1$）；外部特征提取器为 **DINO ViT-B/8**；温度 $\\tau=0.25$；短边 336（VOC/Context/COCO）或 448（Cityscapes/ADE20K），滑窗 $336\\times 336$ 步长 $112\\times 112$。\n\n整体四大核心步骤（Eqs. 5–12）：\n1. **Scope Reconstruction（SR, Sec. 3.2, Eqs. 5–8）**：将非重叠 Mask $M=\\{m_1,\\dots,m_Z\\}$（未分割并集记为 $m_0$）下采样至特征网格，池化区域特征 $f_i = \\mathrm{Mean}(m_i \\odot F_S)$ 并经 DBSCAN 聚类合并得到 $\\hat{M}=\\{\\hat{m}_1,\\dots,\\hat{m}_z\\}$；构造二值交互矩阵 $E = \\sum_{i=1}^z \\hat{m}_i \\otimes \\hat{m}_i + (m_0\\otimes m_0)\\odot (S > \\mathrm{Mean}(S))$（Eq. 7），执行 `Masked Softmax(S/sqrt(d), E)`（Eq. 8）。\n2. **Value Reconstruction（VR, Sec. 3.3, Eqs. 9–10）**：用 DINO 最后一层的 $F_S = Q_D + K_D$ 构建归一化余弦相似度矩阵 $S = \\frac{(Q_D+K_D)(Q_D+K_D)^\\top}{\\|Q_D+K_D\\|^2}$（Eq. 9），替换原 CLIP 注意力权重并结合掩膜低温锐化：`Attn = Masked Softmax(S/τ, E)`（Eq. 10，$\\tau=0.25$）。\n3. **Feature Refinement（FR, Sec. 3.4, Eq. 11）**：双分支增强——空间分支引入浅层特征 $V_C'$（权重 $\\alpha=1$），语义分支在 ViT 开头重复 $z$ 个专属 Mask Class Tokens（`MCT`，权重 $\\beta=0.5$），分别只关注对应掩膜内部：$F_{img} = \\mathrm{Proj}(Attn V_C) + \\alpha\\cdot\\mathrm{Proj}(Attn V_C') + \\beta\\cdot MCT$。\n4. **Map Correction（MC, Sec. 3.5, Eq. 12）**：对每个已分割区域 $m_i (i>0)$ 将所有 Patch 预测重置为该区域内的**众数类别**：$pred[m_i] = \\mathrm{Mode}(pred[m_i])$。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M020 | Scope-Restricted Correlation Masking（区域作用域相关掩膜 SR） | `非重叠区域 Mask 集 M (含未分割区 m_0) + 相似度矩阵 S` -> `交互作用域 E 与 Masked Softmax 注意力` | 先聚类合并相似区域得 $\\hat{M}$，再通过外积构造块对角交互矩阵 $E$（未分割区仅保留高于均值相似度连接，Eqs. 7–8），严格切断跨区域错误注意；**Table 3 证实可即插即用提升 SCLIP/ProxyCLIP/SC-CLIP**。 | 高（可独立于 CLIP 迁移至任意特征平滑或局域聚合层） | **工业 AD 重要警示**：硬切断要求 Mask 精准贴合语义边界；在多晶硅晶粒上须改为**异常分门控的软作用域**，避免抹平跨晶界或晶粒内的微裂纹。 |\n| M021 | DINO Q+K Masked Correlation Reconstruction（DINO Q+K 低温掩膜相关性重构 VR） | `DINO 末层 (Q_D, K_D) + 作用域 E` -> `低温锐化相关性注意力 Attn` | 用 DINO 的 $F_S = Q_D + K_D$ 余弦相似度替代噪声严重的 CLIP 注意力，配合温度 $\\tau=0.25$ 放大高相似局部耦合（Eqs. 9–10）。 | 高（Table 5 证实 `DINO-S` 亦达近乎持平的 `74.3 / 43.9`） | 需额外加载 DINO ViT-S/8 或 B/8（若下游已使用 DINOv2 可直接复用其 Q/K）；在纯单一纹理图中可能强化正常晶粒局部均质性。 |\n| M022 | Mask-Guided Intra-Region Mode Purification（掩膜内众数投票修正 MC） | `粗预测图 pred + 区域 Mask M` -> `区域一致预测图` | 对每个区域 $m_i (i>0)$ 执行硬众数投票 $pred[m_i]=\\mathrm{Mode}(pred[m_i])$（Eq. 12），消除零碎噪点。 | 高（仅适合自然语义分割） | **工业缺陷检测高危警示**：极细裂纹在晶粒面积中占比极小，**硬众数投票会直接把裂纹抹除归零**！在光伏/工业 AD 中**必须禁用或改为异常峰值保留的软平滑**。 |\n\n> **工程环境与附录说明（用户摘录，非正文 PDF 核心表）**：Python 3.10、Torch 2.1.2、CUDA 12.1、MMCV/MMSeg；官方提供预生成 SAM2 Mask 与单卡评估脚本；附录在 RTX 4090 上测量各模块耗时。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **Table 1（8 个 OVSS 基准平均 mIoU）**：\n  - `ViT-B/16`：ClearCLIP `38.1` / ProxyCLIP `42.3` / SC-CLIP `43.9` / CASS `44.4` / Trident `45.8` → **`CorrCLIP 51.0 (+5.2)`**（VOC21 `74.8`, VOC20 `88.8`, PC60 `44.2`, PC59 `48.8`, Object `43.7`, Stuff `31.6`, ADE `26.9`, City `49.4`）。\n  - `ViT-L/14`：ProxyCLIP `43.0` / FreeDA `43.9` / SC-CLIP `45.2` → **`CorrCLIP 53.6 (+8.4)`**（VOC21 `76.7`, VOC20 `91.5`, PC60 `44.9`, PC59 `50.8`, Object `49.4`, Stuff `34.0`, ADE `30.7`, City `51.1`）。\n  - `ViT-H/14`：ProxyCLIP `44.4` / Trident `48.6` → **`CorrCLIP 52.3 (+3.7)`**（VOC21 `76.4`, VOC20 `91.8`, PC60 `42.5`, PC59 `47.9`, Object `48.4`, Stuff `32.7`, ADE `28.8`, City `49.9`）。\n- **Table 2（四组件递进消融，VOC21 / PC60 / Object / ADE / City）**：\n  - ClearCLIP 基线：`53.6 / 31.9 / 32.0 / 19.3 / 30.5`\n  - `+SR`：**`68.1 / 39.6 / 41.5 / 24.0 / 42.0`**（贡献绝对主力！）\n  - `+SR + VR`：`68.5 / 40.3 / 42.0 / 24.0 / 43.2`\n  - `+SR + VR + MC`：`72.5 / 42.0 / 43.7 / 25.3 / 48.3`\n  - `+SR + VR + MC + FR`：**`74.8 / 44.2 / 43.7 / 26.9 / 49.4`**\n- **Table 3（SR 作为通用插件注入他法）**：SCLIP `City +6.7 / VOC21 +6.9`、ProxyCLIP `VOC21 +5.7 / Object +4.2`、SC-CLIP 全基准 `+0.8~+1.4`。\n- **Table 4（Mask 尺寸/量化误差消融 — 跨论文强联动点）**：\n  - `No SR`：`53.6 / 31.9 / 32.0 / 19.3 / 30.5`\n  - `21×21`：`64.7 / 37.8 / 39.5 / 22.8 / 38.4`\n  - `42×42`：`68.1 / 39.6 / 41.5 / 24.0 / 42.0`\n  - `63×63`：`69.3 / 40.1 / 42.3 / 24.4 / 43.3`\n  - `84×84`：**`70.2 / 40.7 / 43.0 / 24.8 / 44.7`**\n- **Tables 5, 6, 8 其他关键发现**：\n  - Table 5：`CLIP-B Q-K` 最差（`69.5 / 45.1`），`DINO-S QK-QK`（`74.3 / 48.3`）几乎追平 `DINO-B QK-QK`（`74.2 / 49.1`）。\n  - Table 6：DBSCAN 合并掩膜提升所有数据集（City `49.1→49.4`, VOC21 `74.2→74.8`）。\n  - Table 8：FR 的语义分支（`MCT`）单用会损伤 Cityscapes（`48.3→47.6`），空间分支（$V_C'$）单用会损伤 Object（`43.7→42.6`），双分支协同才全面提升。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **受限于粗特征网格与重型 SAM2 管线**：Table 4 证明 Mask 分辨率越高 SR 越强，但朴素上采样耗时/显存过高被迫卡在 `42×42`；且完整管线依赖 `CLIP + SAM2 Hiera-L + DINO` 多模型串联。（*潜在补强方向：特征高清化交给 **P008（JAFAR）** `0.7M` 模块，区域提议在轻量/纹理场景下可改用 **P007** `M017` 无-SAM 凝聚聚类。*）\n2. **硬众数投票（`M022`）与硬区域隔离在微缺陷场景会引发严重漏检**：微裂纹常表现为正常大晶粒内部或晶界处的极细高对比度异常线，硬区域均值平滑或众数投票会将其完全淹没。（*潜在补强方向：在异常检测中禁用 `M022`，将 `M020` 改写为以原始异常分数为保护门控的软局部约束。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P008（JAFAR）**：完美针对 CorrCLIP Table 4 的分辨率量化瓶颈——先用 `M018` 低成本把 DINO 特征拉到 `48²/63²/84²`，再执行细粒度区域约束。\n  - 与 **P007（INSID3）**：`M017` 的原始特征层次凝聚聚类可作为无需 SAM2 的替代方案，生成 `M020` 所需的区域相互作用矩阵 $E$。\n- **与历史知识库的联想点**：\n  - 与 **P005（DSS）** `M011`（特征一致性迭代部件整合 PC）：二者均致力于降低碎片化特征噪音并提升区域内聚度；且 `M020` 可注入 **P006（EASE）** `M013`（G2L 背景原型库）构筑“晶粒区域内一致 + 晶粒库交叉核验”的双层防误报结构。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/zdk258/CorrCLIP/tree/master/CorrCLIPv1`；关联 ClearCLIP（ECCV 2024）、ProxyCLIP（ECCV 2024）、SCLIP（ECCV 2024）、SAM2（2024）。\n"
    },
    {
      "id": "P010",
      "file": "knowledge-base/papers/P010_2026-12-28_anomalyvfm.md",
      "dateAdded": "2026-12-28",
      "title": "AnomalyVFM – Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors",
      "shortTitle": "AnomalyVFM（将通用视觉基础模型转化为零样本异常检测器）",
      "authors": "Matic Fučka*, Vitjan Zavrtanik*, Danijel Skočaj",
      "venueYear": "CVPR 2026",
      "sourceUrl": "https://maticfuc.github.io/anomaly_vfm/static/pdfs/main.pdf",
      "pdfPath": "pdfs/2026.12.28/Fucka_AnomalyVFM_Transforming_Vision_Foundation_Models_CVPR_2026_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.28/Fucka_AnomalyVFM_Transforming_Vision_Foundation_Models_CVPR_2026_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Zero-Shot Anomaly Detection",
        "Synthetic Data",
        "Vision Foundation Models"
      ],
      "tags": [
        "FLUX",
        "LoRA",
        "Confidence-Weighted Loss",
        "DINOv2",
        "RADIO"
      ],
      "tldr": "针对纯视觉基础模型（DINOv2/DINOv3/RADIO）在零样本异常检测（ZSAD）中因辅助数据缺乏多样性、且只微调浅层输出头而落后于 CLIP/VLM 路线的痛点 → 提出**三阶段合成数据生成与 DINOv2 特征差分过滤** + **QV-Proj LoRA 内部适配与置信度加权像素损失**的通用框架 → 在 9 个工业基准上零样本平均 Image/Pixel AUROC 分别达 **`94.1% / 96.9%`**（RADIO），显著超越 Bayes-PFL（`90.8% / 96.0%`）；且 DINOv2 骨干从基线 `83.0% / 80.4%` 跃升至 **`90.2% / 93.4%`**。",
      "moduleIds": [
        "M006",
        "M013",
        "M018",
        "M023",
        "M024",
        "M025",
        "M029"
      ],
      "bodyMarkdown": "# P010 · AnomalyVFM（将通用视觉基础模型转化为零样本异常检测器）\n\n> **一句话定位（TL;DR）**：针对纯视觉基础模型（DINOv2/DINOv3/RADIO）在零样本异常检测（ZSAD）中因辅助数据缺乏多样性、且只微调浅层输出头而落后于 CLIP/VLM 路线的痛点 → 提出**三阶段合成数据生成与 DINOv2 特征差分过滤** + **QV-Proj LoRA 内部适配与置信度加权像素损失**的通用框架 → 在 9 个工业基准上零样本平均 Image/Pixel AUROC 分别达 **`94.1% / 96.9%`**（RADIO），显著超越 Bayes-PFL（`90.8% / 96.0%`）；且 DINOv2 骨干从基线 `83.0% / 80.4%` 跃升至 **`90.2% / 93.4%`**。\n> **信息覆盖度**：`Full PDF`（已核对含 7 页补充材料在内的共 19 页完整 PDF，含 Eqs. 1–4、Figs. 1–6、Tables 1–6 及 Supp Tables 1–6；注：PDF 首页水印为 `arXiv:2601.20524v1`，开源代码：https://github.com/MaticFuc/AnomalyVFM ，DINOv2 权重：https://huggingface.co/MaticFuc/anomalyvfm_dinov2 ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有 ZSAD 方法大多依赖 CLIP 等视觉-语言模型（VLM），借由高层文本概念弥补辅助训练数据（如 MVTec/VisA 互训）的缺陷类型局限。\n  - 纯视觉基础模型（VFM）虽然视觉表征极强，但此前工作往往存在两大制约：**（1）现有辅助异常数据集覆盖物体与缺陷多样性不足**；**（2）仅在冻结 VFM 顶部接小型 MLP 或线性头**，内部表征完全没有学会区分通用“正常 vs 异常”。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 借助现代流匹配/扩散生成模型（FLUX）构造零泄露的大规模合成数据集，并经特征差分过滤剔除提示失效的“假异常”样本（约 30% 丢弃率，Supp Fig. 3）；\n  - 通过内部 **LoRA** 适配演进 VFM 特征空间，并配合**自预测置信度加权损失**抑制合成掩膜边界噪声；Supp Table 1 进一步证明，这套多样化合成数据对 VLM 收益微弱甚至倒退（如 AdaCLIP I-AUC `-2.5`），说明**数据多样性不足主要是纯 VFM 的核心瓶颈**。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（**零样本迁移协议，并非纯无训练方法**）：\n1. **三阶段合成数据集生成（Sec. 3）**：\n   - *正常图*：用 GPT-4o 生成 100 `[Object]` × 50 `[Texture]` 词表（人工剔除测试集类别确保零泄露，Supp Sec. B），FLUX 生成 `1024²` 正常图 $I=G(p)$（Eq. 1）；\n   - *异常局部修复*：用预训练 IS-Net 提取前景 Mask $M_{fg}$，在前景内采样矩形框 $R$（宽/高 $w,h\\sim\\mathrm{U}(50,350)$，Eq. 2），免训练 **RePaint** 结合 204 种 `[Anomaly]` 描述生成 $I_a$；\n   - *特征差分过滤与 Mask 提取*：提取冻结 **DINOv2** 特征 $f, f_a$，计算逐点余弦距离图 $M_d$ 与最大值 $D=\\max(M_d)$；仅保留 $D>T$（$T=0.3$，拒绝率约 30%）的样本，并按 $M_d>T$ 二值化得掩膜 $M$。统计（Supp Table 2）：10,000 张图、4,596 种物体-背景组合，平均异常面积 `2.52%`（`0.28%–11.24%`，小于 MVTec 的 `4.39%`）。\n2. **参数高效适配与置信度感知解码器（Sec. 4, Fig. 4）**：\n   - 在每层 Transformer 注意力的 **Q、V 及 Output Projection** 注入 **LoRA（$r=64$）**；默认 RADIOv2.5 ViT-L/16（`768²`）总参数 `345.8M`，可训练 **`35.4M`**。\n   - 末层特征经 2 级上采样块（`Conv → GroupNorm → ReLU → Bilinear`）与最终卷积同时输出异常图 $M_o$ 和**像素置信度图 $c$**；`[CLS]` Token 经线性层输出图像级异常分 $A_o$。\n3. **置信度加权像素损失（Eqs. 3–4）**：\n   - $\\mathcal{L}_{\\text{base}} = \\mathcal{L}_1(M_o, M_{GT}) + \\beta\\mathcal{L}_{\\text{focal}}(M_o, M_{GT})$（$\\beta=5$）；\n   - $\\mathcal{L}_{\\text{seg}} = \\mathcal{L}_{\\text{base}}(M_o, M_{GT})\\cdot C - \\alpha\\log(C)$，其中 $C = 1 + \\exp(c)$，$\\alpha = 0.1$；总损失 $\\mathcal{L} = \\mathcal{L}_{\\text{seg}} + \\mathcal{L}_{\\text{img}}$（图像级 Focal 损失）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M023 | 3-Stage Synthetic Generator + DINOv2 Feature-Diff Filter（三阶段缺陷合成与特征差分质检过滤器） | `成对图 (I, I_a) + 冻结 DINOv2` -> `筛选后异常图与二值 Mask M` | 计算正常/异常成对图 DINOv2 余弦距离图 $M_d$，仅保留 $\\max(M_d)>T$（$T=0.3$）样本并以阈值提取 Mask，剔除约 30% 提示失效样本；**Table 5 证实移除过滤会导致 P-AUC 暴跌 14.6 点**。 | 高（过滤器可完全脱离 FLUX 独立接入任意缺陷合成管线） | 完整 FLUX 生成 10k 张原文约需 A100 一天；但**仅复用 DINOv2 特征差分过滤器开销极低**。 |\n| M024 | Attention QV-Proj LoRA + Confidence-Aware Anomaly Decoder（VFM 内部 LoRA 适配与置信度感知解码器） | `单张待测图 I` -> `异常图 M_o + 置信度图 c + 图像分 A_o` | 在 ViT 注意力 Q/V/Proj 注入 LoRA（$r=64$）演进内部表征，轻量两级解码器同时预测异常概率与逐像素置信度图 $c$，无需正常记忆库即可直接推理。 | 高（**可直接加载公开预训练权重做零样本推理，A100 仅 20.5 ms/图**） | 若从头训练 500 iter（bs=32, lr=$10^{-4}$）约需 A100 两小时（RADIOv2.5 345.8M/35.4M 可训）；跨到灰度 EL 域需验证校准与门控。 |\n| M025 | Self-Predicted Confidence-Weighted Pixel Loss（自预测置信度加权像素损失） | `(M_o, M_GT) + 解码器自预测置信度图 c` -> `标量分割损失 L_seg` | 按 $\\mathcal{L}_{\\text{base}}\\cdot(1+e^c) - \\alpha\\log(1+e^c)$（$\\alpha=0.1, \\beta=5$）动态降权模糊/噪声合成掩膜像素，防止模型过拟合伪标注边界。 | 高（可无缝嵌入任意轻量监督/半监督缺陷分割头） | 依赖解码器额外输出 1 通道置信度图 $c$；单模块贡献在 Table 5 为 I-AUC `+0.6` / P-AUC `+2.0` / P-F1 `+6.3`。 |\n\n> **工程环境与开源权重备注（用户摘录，非正文 PDF 核心表）**：Python 3.10，作者提供 TorchHub 单图推理接口与 DINOv2 等预训练权重；注意当前仓库配置与论文略有差异，复现与对比实验时务必记录精确 commit/版本。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **Table 1（9 个工业数据集平均：I-AUROC / I-F1 / P-AUROC / P-F1）**：\n  - `DINOv2`：Baseline `83.0 / 78.9 / 80.4 / 23.9` → +SD `86.4 / 79.3 / 93.2 / 41.2` → +FA `89.3 / 82.7 / 82.5 / 27.1` → **`+SD+FA 90.2 / 83.4 / 93.4 / 41.7`**。\n  - `DINOv3`：Baseline `85.3 / 80.1 / 88.0 / 32.5` → +SD `89.0 / 82.0 / 95.0 / 44.9` → +FA `90.5 / 83.9 / 90.2 / 39.3` → **`+SD+FA 91.5 / 84.7 / 95.3 / 44.6`**。\n  - `RADIO`：Baseline `89.1 / 83.9 / 84.9 / 30.8` → +SD `92.1 / 87.2 / 95.9 / 43.2` → +FA `93.0 / 88.9 / 95.2 / 42.8` → **`+SD+FA 94.1 / 87.6 / 96.9 / 44.3`**。\n- **Table 2（工业零样本对比 SOTA，RADIO 骨干）**：Avg I-AUROC **`94.1`**（较 Bayes-PFL `90.8` **+3.3**）、P-AUROC **`96.9`**（+0.9）；MVTec `94.9 / 92.7`、VisA `93.6 / 96.2`、RealIAD `88.0 / 96.4`、KSDD2 `97.1 (I-F1 79.2) / 99.3 (P-F1 55.9)`、**KSDD `92.5 (I-F1 69.7) / 99.0 (P-F1 10.1)`**。\n- **Table 3（医疗零样本泛化）**：Image Avg `94.0`、Pixel Avg **`90.0`**（超越甚至使用过医疗辅助数据的 AdaCLIP† `88.8`）。\n- **Table 4（Few-Shot，追加 50 iter 正常样本微调）**：MVTec 1/2/4-shot **`97.2 / 97.9 / 98.2`**（超越 INP-Former `96.1/97.0/97.6`）；VisA 1/2/4-shot `93.8 / 94.2 / 94.5`。\n- **Table 5 & Supp Table 3（关键消融）**：\n  - **贡献最大：`Dataset Filtering`（`M023`）**——移除后 I-AUC **`-3.8`**、P-AUC **`-14.6`**、P-F1 **`-18.7`**！\n  - **`Foreground Selection`**：移除后 I-AUC `-1.4`、P-AUC `-5.8`、P-F1 `-12.3`。\n  - **`Confidence Loss`（`M025`）**：移除后 I-AUC `-0.6`、P-AUC `-2.0`、P-F1 **`-6.3`**。\n  - 生成器替换鲁棒性：`FLUX → QWEN-Image`（`-0.1 / -0.5`）、`FLUX → WAN`（`-0.4 / -2.1`）。\n  - 适配器对比：`LoRA → AdaLN`（`-0.7 / -2.9`）、`LoRA → VPT`（`-1.0 / -0.5`）；`All Linear Layers` 略降（`-0.3 / -1.3`）。\n  - 规模选择（Supp Table 3）：`ViT-L → ViT-B`（`-1.8 / -1.2`）、`ViT-L → ViT-H`（`-0.6 / -0.8`）。\n- **Table 6（单图推理速度，A100）**：AnomalyVFM **`20.5 ms`**（远快于 AdaCLIP `82.4 ms` 与 Bayes-PFL `208.5 ms`）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **细微表面缺陷存在“高 AUROC 排序但低绝对 F1”预警**：Table 2 中 KSDD 的 P-AUROC 达 `99.0%` 但 **`P-F1-Max` 仅 `10.1%`**（且 KSDD2 `P-F1` 55.9% 亦低于 AdaCLIP 67.0%），说明通用异常图在极细裂纹/背景噪声处**阈值敏感、假阳性偏多**。（*潜在补强方向：必须与正常晶粒检索基线 `AnomalyDINO` / `M013` G2L 原型库做**独立开发集分位数校准与门控融合**，不可直接替代正常库。*）\n2. **通用生成模型在强域偏移灰度影像上易失真（Supp Sec. A）**：补充材料坦承 FLUX 等模型未能合成逼真的医疗图像；对灰度光伏电致发光（EL）晶粒图同理，全量 FLUX 重生成未必贴合真实多晶微裂纹。（*潜在补强方向：若要做域内裂纹合成，可迁移 **P011（TF-IDG）** 的背景纹理保真机制，或先用已有合成管线配 `M023` 过滤器验证。*）\n3. **缺少对“脏训练集 / 不确定标签”的样本级鲁棒机制**：`M025` 只处理合成掩膜内的像素模糊，不处理图像级误标或 ELPV `0.333 / 0.666` 不确定标注。（*潜在补强方向：叠加 **P012（CoMet）** `M029` 样本级置信降权。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P011（TF-IDG）**：TF-IDG 专注**保真度更高的单样本/少样本缺陷合成**，而 `M023` 特征差分过滤正好作为其**自动化质量门禁**；`M024` + `M025` 可直接消费 TF-IDG 生成的高质量缺陷对。\n  - 与 **P012（CoMet）**：形成**像素级置信度（`M025`）× 样本级置信度（`M029`）**双层抗噪互补。\n- **与历史知识库的联想点**：\n  - 与 **P002（LogSAD）** `M006`（正常验证集 Z-Score / 分位数校准）：直接用于融合“通用缺陷先验（`AnomalyVFM`）”与“正常样本检索（`AnomalyDINO`）”。\n  - 与 **P006（EASE）** `M013`（及用户已收藏的 `2026-12-26#idea-2 GrainEnv-AD`）：用正常晶粒原型库守门，缓解 AnomalyVFM 在 KSDD 类表面纹理上的假阳性问题。\n  - 与 **P008（JAFAR）** `M018`：若像素定位阶段细裂纹受粗网格限制，可比较 AnomalyVFM 自带解码器与 JAFAR 上采样检索的互补性。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/MaticFuc/AnomalyVFM` · `https://huggingface.co/MaticFuc/anomalyvfm_dinov2`；关联同组工作 TransFusion（ECCV 2025）、SALAD（ICCV 2025）、Bayes-PFL（CVPR 2025）。\n"
    },
    {
      "id": "P011",
      "file": "knowledge-base/papers/P011_2026-12-28_tf-idg.md",
      "dateAdded": "2026-12-28",
      "title": "Training-Free Industrial Defect Generation with Diffusion Models",
      "shortTitle": "TF-IDG（基于扩散模型的免训练工业缺陷生成）",
      "authors": "Ruyi Xu et al.",
      "venueYear": "ICCV 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/ICCV2025/papers/Xu_Training-Free_Industrial_Defect_Generation_with_Diffusion_Models_ICCV_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.28/Xu_Training-Free_Industrial_Defect_Generation_with_Diffusion_Models_ICCV_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.28/Xu_Training-Free_Industrial_Defect_Generation_with_Diffusion_Models_ICCV_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Defect Generation",
        "Diffusion Models",
        "Industrial Anomaly Detection"
      ],
      "tags": [
        "Training-Free",
        "AnyDoor",
        "Sinkhorn Optimal Transport",
        "Texture Preservation",
        "One-Shot"
      ],
      "tldr": "针对训练式缺陷生成（AnoDiff/DFMGAN）难以处理细长/微小/多发/复杂缺陷且在单样本下失真严重的痛点 → 基于 AnyDoor 构建免训练扩散生成管线，提出 **Sinkhorn 最优传输特征对齐（FA）**、**自适应未变化区域掩膜引导（AAM）**与**双源注意力 + 潜空间 AdaIN 纹理保真（TP）** → MVTec 分类准确率达 **`79.84%`**（AnoDiff `66.09%`），注入 UniAD 使 VisA I-AUROC 从 `88.8%` 升至 **`94.3%`**、GLASS 在 VisA 的 PRO 从 `92.2%` 升至 **`95.3%`**。",
      "moduleIds": [
        "M023",
        "M024",
        "M025",
        "M026",
        "M027",
        "M028",
        "M029"
      ],
      "bodyMarkdown": "# P011 · TF-IDG（基于扩散模型的免训练工业缺陷生成）\n\n> **一句话定位（TL;DR）**：针对训练式缺陷生成（AnoDiff/DFMGAN）难以处理细长/微小/多发/复杂缺陷且在单样本下失真严重的痛点 → 基于 AnyDoor 构建免训练扩散生成管线，提出 **Sinkhorn 最优传输特征对齐（FA）**、**自适应未变化区域掩膜引导（AAM）**与**双源注意力 + 潜空间 AdaIN 纹理保真（TP）** → MVTec 分类准确率达 **`79.84%`**（AnoDiff `66.09%`），注入 UniAD 使 VisA I-AUROC 从 `88.8%` 升至 **`94.3%`**、GLASS 在 VisA 的 PRO 从 `92.2%` 升至 **`95.3%`**。\n> **信息覆盖度**：`Full PDF`（已核对 ICCV 2025 正文 10 页，含 Eqs. 1–14、Figs. 1–5、Tables 1–6；另注明仓库环境依赖来自用户摘录并单独标注；开源代码：https://github.com/rubymiaomiao/TF-IDG ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 手工粘贴（Cut-Paste / Crop-Paste）缺少物理结构连贯性与上下文融合，产生明显合成痕迹。\n  - 训练式生成模型（DFMGAN、AnoDiff、AnoGen）需要微调 GAN/文本嵌入，在**仅 1 张真实缺陷样本（One-shot）**或细长、微小、多缺陷并存场景下容易出现掩膜错位或细节坍缩。\n  - 直接套用通用零样本编辑模型 AnyDoor 时，存在三大缺陷：工业特征检索有偏、微小缺陷在采样后期梯度提前衰减被忽略、缺陷边缘与正常背景色泽纹理割裂。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **区域均值余弦对齐会抹平局部结构**（如晶体管引脚模糊），改用 **Sinkhorn 最优传输距离**对齐参考缺陷与生成缺陷的特征集合，可在不要求形状完全相同的前提下保持细粒度结构分布一致。\n  - **生成缺陷与保留背景分阶段解耦**：前 3/5 去噪步专注缺陷特征对齐与微小区域补强（FA + AAM），后半段切换为正常背景风格注入（TP），避免二者梯度打架。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n基础框架：AnyDoor（Stable Diffusion v2.1 + ControlNet scale=1 + DINOv2 guidance scale=4.5），DDIM $T=50$；先裁剪放大局部缺陷区域生成后再无缝嵌回原图。通过 DDIM Inversion 构建记忆库缓存正常图潜变量 $\\mathbf{z}_t^n$、参考缺陷潜变量 $\\mathbf{z}_t^{\\text{ref}}$ 及正常背景自注意力 $(\\mathbf{k}_t^n, \\mathbf{v}_t^n)$。\n\n- **Feature Alignment（FA, Sec. 4.2, Eqs. 4–7）**：提取 UNet 中间特征集合 $\\mathbf{V}^{\\text{ref}}, \\mathbf{V}^{\\text{gen}}$（Eq. 5），以余弦代价矩阵 $\\mathbf{C}_{ij}=1-\\cos(\\mathbf{V}_i^{\\text{ref}}, \\mathbf{V}_j^{\\text{gen}})$（Eq. 6）计算熵正则 Sinkhorn 最优传输距离：$\\mathcal{L}_{FA} = \\min_{P\\in U(\\mathbf{V}^{\\text{ref}}, \\mathbf{V}^{\\text{gen}})}\\sum_{i,j} P_{ij}\\mathbf{C}_{ij} - \\frac{1}{\\lambda}h(P)$（Eq. 7）。\n- **Adaptive Anomaly Mask（AAM, Sec. 4.3, Eqs. 8–12）**：解码估计图 $\\mathbf{x}_t^{\\text{gen}}$（Eq. 8），算掩膜内像素差 $\\mathbf{D}_t^{\\text{map}} = (\\mathbf{m}^{\\text{gen}}\\odot(\\mathbf{x}^n - \\mathbf{x}_t^{\\text{gen}}))^2$（Eq. 9），将变化不足的遗漏子区域标记为 $(\\mathbf{m}_t^{\\text{aam}})_{i,j}=\\mathbb{I}((\\mathbf{D}_t^{\\text{map}})_{i,j}<\\tau)$（Eq. 10），再施以 Sinkhorn 约束 $\\mathcal{L}_{AAM}=d_C^\\lambda(\\mathbf{V}^{\\text{ref}}, \\mathbf{V}^{\\text{aam}})$（Eq. 11）。总梯度引导 $\\mathcal{L}_{FA}+\\mathcal{L}_{AAM}$ **仅在前 3/5 步** $t\\in [T,\\dots,T_n]$（$T_n=30, \\eta=4\\times 10^{-2}$，Eq. 12）施加。\n- **Texture Preservation（TP, Sec. 4.4, Eqs. 13–14）**：在后半去噪步 $t\\in[T_i,\\dots,0]$（$T_i=25$），将正常背景 $(\\mathbf{k}_t^n,\\mathbf{v}_t^n)$ 拼接进自注意力（Eq. 13），并在潜空间执行 Masked **AdaIN**：$\\mathbf{z}_t^{\\text{gen}}\\leftarrow \\mathrm{AdaIN}(\\mathbf{m}\\odot\\mathbf{z}_t^{\\text{gen}}, \\mathbf{m}\\odot\\mathbf{z}_t^n) + (1-\\mathbf{m})\\odot\\mathbf{z}_t^n$（Eq. 14）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M026 | Sinkhorn Optimal-Transport Defect Feature Alignment（Sinkhorn 最优传输缺陷特征对齐 FA） | `参考缺陷特征集 V^ref + 生成缺陷特征集 V^gen` -> `可微分布传输能量 L_FA` | 用熵正则 Sinkhorn 距离替代区域均值余弦相似度，允许不同形状掩膜间建立细粒度局部结构对应；**Table 6 单模块使分类 Acc 从 65.41% 飙升至 78.33%（+12.92）**。 | 中（可迁入任意基于特征集合匹配的合成优化或缺陷分类损失） | 计算复杂度随掩膜内 token 数二次增长；需配合特征裁剪放大处理微小缺陷。 |\n| M027 | Adaptive Anomaly Mask Unchanged-Region Guidance（自适应遗漏缺陷掩膜引导 AAM） | `正常图 x^n + 中间生成图 x_t^gen + 目标掩膜 m^gen` -> `遗漏子掩膜 m_t^aam 与 L_AAM` | 通过像素差分自动定位目标掩膜内“尚未产生明显变化”的小/窄漏生区，追加二次对齐梯度；**Table 6 令 P-AUC 从 98.2 升至 99.0**。 | 中（思路可迁移为合成管线/损失函数中的“弱响应子区域重加权”） | 仅在去噪前 3/5 步开启，避免后期引入伪影；须配合合理差分阈值 $\\tau$。 |\n| M028 | Dual-Source Self-Attention + Latent AdaIN Texture Preservation（双源注意力与潜空间 AdaIN 纹理保真 TP） | `生成潜变量/KV + 正常背景潜变量/KV + 掩膜 m` -> `色调纹理无缝融合潜变量` | 后期注入正常背景 $(\\mathbf{k}_t^n,\\mathbf{v}_t^n)$ 并用 Masked AdaIN 对齐颜色/纹理分布，防止缺陷呈“人工贴片”痕迹。 | 高（**AdaIN 与背景保护思想可零扩散成本迁入传统裂纹合成管线**） | 完整扩散版依赖 DDIM Inversion 记忆库缓存；非扩散场景下可退化为频域/局部均值方差纹理融合。 |\n\n> **工程环境备注（用户摘录，非正文 PDF 核心表）**：Python 3.8.5、Torch 2.0，需 AnyDoor 与 DINOv2-G/14 权重；生成阶段无需训练但下游检测器需训练；实际显存未核实，完整扩散管线不算轻量。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **Table 1（生成质量，Local IS↑ / IC-LPIPS↑）**：MVTec **`3.32 / 0.32`**（AnoDiff `2.77/0.32`、Crop-Paste `2.73/0.14`）；VisA **`3.90 / 0.30`**（AnoGen `3.28/0.30`）。\n- **Table 2（ResNet-34 缺陷分类，MVTec 平均准确率）**：Few-shot **`79.84%`**（超越 AnoDiff `66.09%`、DIAG `52.78%`、Crop-Paste `40.55%`）；One-shot `Ours†` **`71.92%`**。\n- **Table 3（U-Net 训练于 1,000 张生成图）**：\n  - MVTec：I-AUC **`99.6`** / P-AUC **`99.1`** / P-AP **`84.1`** / PRO **`95.8`**（One-shot `Ours†`：`98.2 / 97.4 / 75.1 / 91.4`）；\n  - VisA：I-AUC **`97.4`** / P-AUC **`97.6`** / P-AP **`59.4`** / PRO **`91.6`**（One-shot `Ours†`：`93.7 / 97.1 / 44.3 / 90.6`，大幅领先 AnyDoor `91.5 / 95.4 / 36.5 / 88.5`）。\n- **Table 4（可见缺陷数量消融，MVTec `Ours`）**：1-shot（I-AUC `98.2` / P-AP `75.1` / Acc `71.9`）→ 3-shot（`98.4 / 81.5 / 76.2`）→ 5-shot（**`99.3 / 82.6 / 78.7`**），验证单样本存在向参考缺陷偏移的分布局限。\n- **Table 5（注入下游检测器收益）**：\n  - `UniAD`：MVTec I-AUC `96.5 → 98.9`（PRO `90.7 → 91.5`）；VisA I-AUC `88.8 → 94.3`（PRO `85.5 → 86.9`）。\n  - `GLASS`：MVTec PRO `96.8 → 97.2`；VisA I-AUC `98.8 → 99.5`、PRO `92.2 → 95.3`。\n- **Table 6（组件消融：L-IS / Acc / P-AUC）**：\n  - AnyDoor 基线：`3.10 / 65.41 / 94.7`\n  - `+Sinkhorn L_FA`（`M026`）：`3.27 / 78.33 / 98.2`（**最大单项增益**）\n  - `+L_AAM`（`M027`）：`3.30 / 79.15 / 99.0`\n  - `+TP`（`M028`）：**`3.32 / 79.84 / 99.1`**\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **完整扩散方案重且存在单样本偏移（Table 4）**：需同时加载 SD v2.1、ControlNet 与 DINOv2-G/14 并运行 DDIM Inversion + 梯度引导，算力门槛高；且 1-shot 明显弱于 5-shot。（*潜在补强方向：第一轮不引入完整扩散模型，先将 **`M028` 的背景纹理保真思想**轻量化迁入已有裂纹合成流程，并用 **P010 `M023`** 做自动化特征差分筛选。*）\n2. **缺少生成样本自动化质检机制**：TF-IDG 未内置“失败生成图自动拒收”过滤门，若直接喂给轻量监督头可能引入伪标签噪声。（*潜在补强方向：串联 **P010 `M023`** 过滤失败合成样本 + **P012 `M029`** 对残留低质样本软降权。*）\n3. **测试泄露红线**：工业评估中参考真实缺陷图必须严格限定来自训练/开发组件，绝不能用测试组件图像生成新样本。\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P010（AnomalyVFM）**：互补的“合成侧（`TF-IDG`）→ 质检与学习侧（`M023` + `M024`/`M025`）”。\n  - 与 **P012（CoMet）**：若合成缺陷仍混有少量低逼真/人工痕迹样本，`M029` IQR 置信降权可降低它们对下游检测头的误导。\n- **与历史知识库的联想点**：\n  - 与 **P001（Dinomaly）**：TF-IDG Table 5 已验证高质量合成异常特征能大幅提升统一重建模型 UniAD（VisA `+5.5`）；同理未来若做硬负样本增强可严控测试集隔离后辅助训练。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/rubymiaomiao/TF-IDG`；关联 AnyDoor（CVPR 2024）、GLASS（ECCV 2024）、UniAD（NeurIPS 2022）、AnomalyDiffusion（AAAI 2024）。\n"
    },
    {
      "id": "P012",
      "file": "knowledge-base/papers/P012_2026-12-28_comet.md",
      "dateAdded": "2026-12-28",
      "title": "Towards Real Unsupervised Anomaly Detection Via Confident Meta-Learning",
      "shortTitle": "CoMet（面向真实无监督异常检测的置信元学习）",
      "authors": "Muhammad Aqeel, Shakiba Sharifi, Marco Cristani, Francesco Setti",
      "venueYear": "ICCV 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/ICCV2025/papers/Aqeel_Towards_Real_Unsupervised_Anomaly_Detection_Via_Confident_Meta-Learning_ICCV_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.28/Aqeel_Towards_Real_Unsupervised_Anomaly_Detection_Via_Confident_Meta-Learning_ICCV_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.28/Aqeel_Towards_Real_Unsupervised_Anomaly_Detection_Via_Confident_Meta-Learning_ICCV_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Noisy-Label AD",
        "Meta-Learning",
        "Confident Learning"
      ],
      "tags": [
        "CoMet",
        "Soft Confident Learning",
        "MAML",
        "IQR Weighting",
        "Uncurated Training"
      ],
      "tldr": "针对所谓“无监督 AD”实际要求人工剔除全部异常（本质是半监督）、一旦训练集混入少量缺陷或边界样本就会高估正常协方差并导致漏检的痛点 → 提出模型无关的 **Soft Confident Learning（IQR 饱和反比软降权）** + **基于训练/验证损失协方差行列式的自适应正则 MAML** → 在 KSDD2 表面缺陷上 DifferNet 从 `91.5%` 升至 **`94.9%`**、VIADUCT 上 SimpleNet 从 `87.1%` 升至 **`90.3%`**，且训练集污染达 `10%` 时 AUROC 仍极稳定。",
      "moduleIds": [
        "M001",
        "M003",
        "M006",
        "M013",
        "M025",
        "M029",
        "M030"
      ],
      "bodyMarkdown": "# P012 · CoMet（面向真实无监督异常检测的置信元学习）\n\n> **一句话定位（TL;DR）**：针对所谓“无监督 AD”实际要求人工剔除全部异常（本质是半监督）、一旦训练集混入少量缺陷或边界样本就会高估正常协方差并导致漏检的痛点 → 提出模型无关的 **Soft Confident Learning（IQR 饱和反比软降权）** + **基于训练/验证损失协方差行列式的自适应正则 MAML** → 在 KSDD2 表面缺陷上 DifferNet 从 `91.5%` 升至 **`94.9%`**、VIADUCT 上 SimpleNet 从 `87.1%` 升至 **`90.3%`**，且训练集污染达 `10%` 时 AUROC 仍极稳定。\n> **信息覆盖度**：`Full PDF`（已核对 ICCV 2025 正文 10 页，含 Eqs. 1–16、Figs. 1–5、Tables 1–5；另注明仓库环境依赖来自用户摘录并单独标注；开源代码：https://github.com/aqeeelmirza/CoMet ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 传统 UAD 假设训练集 100% 为干净正常样本；一旦漏网混入少量真实缺陷或靠近边界的噪声样本，模型会过度扩大正常分布的协方差（Fig. 1），把测试期真缺陷错误吞入正常域造成漏检（False Negatives）。\n  - 仅依赖单阶段自信度加权容易在训练集和验证集重合时产生自证实过拟合与训练震荡。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 真正的工业无监督学习应允许训练集“不纯净”（混有少量异常或不确定标注样本），通过**每轮动态压低高异常分样本的梯度权重**来逼近干净边界；\n  - 将训练集拆分为互斥元任务，利用**训练/验证损失协方差矩阵 $\\Sigma$ 的行列式 $\\det(\\Sigma)$** 度量模型泛化不确定性并动态调节 L2 正则强度，稳住重加权优化。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n**模型无关（Model-Agnostic）包装框架**（原文接入 DifferNet/NF 与 SimpleNet 验证；RTX 4090、`256²`、180 epochs、bs=192、lr=$2\\times 10^{-4}$）：\n1. **数据不确定性 · Soft Confident Learning（Sec. 3.2.1, Eqs. 1–3）**：\n   - 基于当前异常分 $a_\\theta(x_i)$ 与四分位距（IQR）异常值阈值 $t = Q_3 + \\kappa(Q_3 - Q_1)$（Eq. 2），赋予饱和反比权重：\n     $w_i = \\min(1, t / a_\\theta(x_i))$（Eq. 1）；\n   - 加权数据损失：$\\mathcal{L}_{\\text{data}}(\\theta) = \\sum_{i=1}^N w_i \\cdot \\mathcal{L}_{AD}(x_i|\\theta)$（Eq. 3）。\n2. **模型不确定性 · 损失协方差自适应正则（Sec. 3.2.2, Eqs. 4–6）**：\n   - 构造训练/验证损失 $2\\times 2$ 协方差矩阵 $\\Sigma$（Eq. 4），动态权重衰减 $\\lambda(\\Sigma) = \\lambda_0\\cdot(1 + \\gamma\\cdot\\det(\\Sigma))$（Eq. 5）；\n   - 联合目标：$\\mathcal{L}_{SCL}(\\theta) = \\sum_{i=1}^N w_i \\cdot \\mathcal{L}_{AD}(x_i|\\theta) + \\lambda(\\Sigma)\\|\\theta\\|_2^2$（Eq. 6）。\n3. **MAML 双层优化（Sec. 3.3, Eqs. 7–9）**：\n   - 随机划分为 $n$ 个互斥任务，每次取 $T_i$ 训练、$-T_i$ 验证；内环 $\\theta' = \\theta - \\alpha\\nabla_\\theta\\mathcal{L}_{\\text{train}}(\\theta)$（$\\alpha=10^{-4}$，Eq. 7），外环 $\\theta\\leftarrow\\theta - \\beta\\nabla_\\theta\\mathcal{L}_{\\text{meta}}(\\theta')$（$\\beta=2\\times 10^{-4}$，Eq. 8–9）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M029 | IQR-Saturated Soft Confident Learning Weighting（IQR 饱和反比样本软降权） | `每样本异常分 a_θ(x_i) + 批/轮样本损失` -> `权重 w_i ∈ (0,1] 与加权损失 L_data` | 用 IQR 阈值 $t=Q_3+\\kappa(Q_3-Q_1)$ 计算 $w_i=\\min(1, t/a_\\theta(x_i))$，零硬剔除开销地压低可疑/边界/不确定标注样本的梯度影响。 | 高（**可直接用于处理 ELPV `0.333/0.666` 不确定标注或脏正常库**） | 极低额外计算；**关键风险**：在罕见正常多晶晶粒上可能误压低真实正常样本权重（需设下界 $w_{\\min}$ 防精准率滑坡，见 Table 4）。 |\n| M030 | Loss-Covariance Adaptive Regularization + MAML Outer Loop（损失协方差自适应正则与元学习稳定器） | `互斥子任务损失向量 (L_train, L_val)` -> `自适应 L2 系数 λ(Σ) 与外环更新` | 以 $\\det(\\Sigma)$ 衡量训练-验证波动，波动越大自动加强 L2 正则防止对软权重过拟合；**Table 5 中移除 ML 导致 CoMet-NF 掉点 2.4 个点**。 | 中（MAML 双层开销高于常规 SGD，轻量版可仅保留定期验证集 $\\lambda(\\Sigma)$ 正则） | 完整版需划分 $n$ 个互斥任务并做二阶/双层更新，训练时长显著高于单环。 |\n\n> **工程环境备注（用户摘录，非正文 PDF 核心表）**：Python 3.8、Torch 1.12.1，提供完整训练脚本；原文 RTX 4090 训练 180 epochs。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **Table 1（MVTec-AD, I-AUROC / P-AUROC）**：DifferNet `94.9 / 96.0` → **`CoMet-NF 99.2 / 98.1`**（**+4.3**）；SimpleNet `99.6 / 98.1` → **`CoMet-SN 99.7 / 98.3`**。\n- **Table 2（VIADUCT 49 类 × 5 视角）**：DifferNet `76.2 / 80.9` → **`CoMet-NF 83.5 / 81.5`**（**+7.3**）；SimpleNet `87.1 / 92.5` → **`CoMet-SN 90.3 / 97.0`**（I-AUC `+3.2` / P-AUC `+4.5`）。\n- **Table 3（KSDD2 工业表面缺陷）**：DifferNet `91.5 / 92.1` → **`CoMet-NF 94.9 / 93.4`**（超越抗噪专门方法 MLD-IR `94.3 / 92.6`）；SimpleNet `91.7 / 93.0` → **`CoMet-SN 92.2 / 93.4`**。\n- **Table 4（极其关键的 Precision–Recall 权衡）**：\n  - MVTec `DifferNet → CoMet-NF`：Precision `95.6 → 92.5`，**Recall `76.4 → 93.4`**，F1 `84.9 → 92.9`；\n  - VIADUCT `DifferNet → CoMet-NF`：P `79.1 → 77.1`，**R `70.3 → 90.8`**，F1 `74.4 → 83.4`；\n  - KSDD2 `DifferNet → CoMet-NF`：P `90.9 → 87.4`，**R `87.5 → 94.3`**，F1 `89.2 → 90.7`；\n  - KSDD2 `SimpleNet → CoMet-SN`：P `96.2 → 96.0`，R `70.0 → 70.3`，F1 `81.0 → 81.2`。\n- **Table 5（组件消融，MVTec I-AUROC，CoMet-NF / CoMet-SN）**：\n  - 基线（无 SCL 无 ML）：`94.9 / 99.4`\n  - 仅 SCL（**w/o ML**）：`96.8 / 99.4`（NF 掉点 `2.4`，证实元学习防止自证实过拟合！）\n  - **w/o SCL on Data & Model**：`97.2 / 99.5`\n  - **w/o SCL on Data**：`97.9 / 99.5`\n  - **Full CoMet**：**`99.2 / 99.7`**\n- **Fig. 5（0%→10% 异常污染鲁棒性）**：在 MVTec-AD 与 KSDD2 上污染升至 10% 时 AUROC 退化极小，全面优于 IRP 与 MLD-IR。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **显著抬高召回率的同时会小幅牺牲精确率（Table 4）**：论文机制刻意压低靠近边界的样本权重，在多晶硅（Poly）这种**正常晶粒本身分布极宽**的数据上，若不加权重下界（$w_{\\min}$），容易把罕见正常晶粒一并压低，反而导致正常区域误报（FP）小幅上升。（*潜在补强方向：引入权重下界 $w_i = \\max(w_{\\min}, \\min(1, t/a_i))$ 并搭配 **P006 `M013`** 晶粒原型库验证。*）\n2. **仅适用于梯度训练式模型，对纯零样本检索基线不直接生效**：MAML 双层优化也有额外训练开销。（*潜在补强方向：在训练式 `P001`（Dinomaly）或轻量监督头分支中启用 `M029` + 简化版 `M030`；针对 ELPV `0.333/0.666` 不确定标注直接映射为软标签权重。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P010（AnomalyVFM）**：互补形成**图像/样本级置信降权（`M029`）× 像素级置信降权（`M025`）**的双层抗噪训练机制。\n  - 与 **P011（TF-IDG）**：对合成数据集中残留的少量低质/失真样本执行软权重衰减，避免极端伪影主导梯度。\n- **与历史知识库的联想点**：\n  - 与 **P001（Dinomaly）**（`M001`–`M003`）：Dinomaly 假设训练库完全干净；直接注入 `M029` + 轻量化 `M030` 可将 Dinomaly 升级为适应未清洗产线正常库的稳健重建版本（`CoMet-Dinomaly`）。\n  - 与 **P002（LogSAD）** `M006`（正常验证集 Z-Score 校准）：在多晶硅正常库存在轻微污染时，需先核查验证集本身干净度再估计 $(\\mu, \\sigma)$。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/aqeeelmirza/CoMet`；关联 MLD-IR（ECCV 2025）、IRP（VISIGRAPP 2025）、SimpleNet（CVPR 2023）、DifferNet（WACV 2021）。\n"
    },
    {
      "id": "P013",
      "file": "knowledge-base/papers/P013_2026-12-29_rareclip.md",
      "dateAdded": "2026-12-29",
      "title": "RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection",
      "shortTitle": "RareCLIP（稀有度感知的在线零样本工业异常检测）",
      "authors": "Jianfang He et al.",
      "venueYear": "ICCV 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/ICCV2025/papers/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.29/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.29/He_RareCLIP_Rarity-aware_Online_Zero-shot_Industrial_Anomaly_Detection_ICCV_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Vision-Language Models",
        "Online Learning"
      ],
      "tags": [
        "Online Zero-Shot",
        "Rarity Estimation",
        "Sequential Coreset Sampling",
        "Loose Similarity",
        "CLIP"
      ],
      "tldr": "针对离线零样本逐图孤立推理忽视异常稀疏性、批处理零样本（MuSc）耗时显存爆炸的痛点 → 提出在线零样本双分支框架（CLIP 文本先验 TPB + 顺序核心集双记忆库 IPRB 与宽松相似度 LS 稀有度建模） → 单张 RTX 3090 仅 4352 MB / 59.4 ms/图，MVTec-AD 在线零样本达 98.2%/97.7%、VisA 达 94.4%/98.8%（I/P-AUROC），显著超越 batch 版 MuSc。",
      "moduleIds": [
        "M006",
        "M007",
        "M013",
        "M031",
        "M032",
        "M035",
        "M036"
      ],
      "bodyMarkdown": "# P013 · RareCLIP（稀有度感知的在线零样本工业异常检测）\n\n> **一句话定位（TL;DR）**：针对离线零样本逐图孤立推理忽视异常稀疏性、批处理零样本（MuSc）耗时显存爆炸的痛点 → 提出在线零样本双分支框架（CLIP 文本先验 TPB + 顺序核心集双记忆库 IPRB 与宽松相似度 LS 稀有度建模） → 单张 RTX 3090 仅 4352 MB / 59.4 ms/图，MVTec-AD 在线零样本达 98.2%/97.7%、VisA 达 94.4%/98.8%（I/P-AUROC），显著超越 batch 版 MuSc。\n> **信息覆盖度**：`Full PDF`（已核对 ICCV 2025 正文 10 页及 Eqs. 1–22、Tables 1–6、Figs. 1–4；开源代码：https://github.com/hjf02/RareCLIP ；注：环境版本与适配权重说明单独归入“用户/仓库工程备注”）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 传统离线/香草零样本异常检测（WinCLIP、AnomalyCLIP、AdaCLIP 等）孤立处理每张测试图，忽略了工业场景中**异常相对于正常模式的高度稀疏性（rarity）**与产线图像流的时间连续性。\n  - 批处理零样本（如 MuSc、ACR）虽利用了跨图对比，但需要同时持有整批测试图做两两比较，随图像数增长显存与延迟迅速失控（Table 4 中 `MuSc*` 在 $N_{I,\\max}=1000$ 时达 19,857 MB / 4,054.7 ms/图）。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **patch-image similarity（块-图相似度）**：一个正常 Patch 不必只与某一张历史图的某个 Patch 接近，而应与**足够比例（超过 Top-$X\\%$）的独立历史图像**存在高相似度；异常 Patch 则既稀有又多变。\n  - 通过维护固定容量的去冗余特征库 $\\mathcal{M}_{\\mathcal{F}}$ 与相似度历史库 $\\mathcal{M}_{\\mathcal{S}}$，无需留存全部历史原图特征即可在 $O(1)$ 级稳定显存与延迟下完成在线稀有度估计。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体架构（OpenCLIP ViT-L-14-336，输入 $518\\times 518$）：\n1. **Text Prompt Branch（TPB，Sec. 3.1，Eqs. 1–4）**：提取 ViT `[12, 16, 20, 24]` 层特征，经轻量可学习线性投影对齐固定正负文本提示得到 $\\mathcal{A}_{\\text{text}}$ 与 $c_{\\text{text}}$；为缓解部件缺失时背景被误判为正常，在线维护累计均值 $\\bar{\\mathcal{A}}_{\\text{text}}$ 并做 $\\hat{\\mathcal{A}}_{\\text{text}} = \\max(\\mathcal{A}_{\\text{text}}, \\bar{\\mathcal{A}}_{\\text{text}})$（Eq. 3）；训练损失为 Focal + Dice + MSE 对齐（Eq. 4）。\n2. **Patch-level Rarity Branch（Sec. 3.2，Eqs. 5–18）**：提取 ViT `[6, 12, 18, 24]` 层并做 $1\\times 1$ 与 $3\\times 3$ 邻域平均池化。包含直接版 DPRB（`RareCLIP-d`，保存最近 $N_{I,\\max}=200$ 张图经 SCS 采样后的特征）与核心间接版 IPRB（`RareCLIP`，维护双记忆库 $\\mathcal{M}_{\\mathcal{F}}\\in\\mathbb{R}^{N_F\\times C}$、`N_F=4107` 与 $\\mathcal{M}_{\\mathcal{S}}\\in\\mathbb{R}^{N_F\\times N_I}$，$K=3$ 近邻聚合，配合 LS 补偿）。\n3. **Image-level Rarity Branch & Re-scoring（Sec. 3.3，Eqs. 19–22）**：基于 $\\bar{\\mathcal{A}}_{\\text{text}}$ 高分前一半 Patch 的均值作为 $F^{laif}$ 计算图级稀有度 $c_{\\text{rare}}$ 修正像素图，最终按与最相似 $B$ 张历史图的 softmax 加权做图像级重打分。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M031 | Cross-Image Top-X% Support Rarity Scorer（跨图独立支持度 Top-X% 稀有度评分） | `查询 Patch 特征 f_test + 逐图分桶的参考特征集 {F_i}` -> `稀有度异常分 Rarity(s_m) ∈ [0,1]` | 对每张独立参考图取最大余弦相似度得向量 $s_m\\in\\mathbb{R}^{N_I}$，取 Top-$X\\%$（默认 30%）均值并取反 $1-\\mathrm{mean}(\\bar{s}_m)$（Eqs. 5–7），区分“多图共支持的正常模式”与“偶发撞库”。 | 高（纯矩阵运算，**可直接接入现有 DINOv2 缓存**） | 隐含正常分布在该模式上占比超过 $X\\%$；多晶硅极端罕见正常晶粒批次若用全局 $X\\%$ 易误伤，宜先按风格分桶或降低 $X\\%$。 |\n| M032 | Sequential Coreset Sampling Dual-Bank + Loose Similarity（SCS 顺序核心集双库与宽松相似度 LS） | `流式 Patch 特征 F_test + 双记忆库 (M_F, M_S)` -> `更新后定长双库 + 校准相似度` | 按前序最大余弦 $s_i=\\max_{j<i}\\langle F_i,F_j\\rangle$ 剔除冗余后入特征（Eqs. 8–11），最大限度保持早期槽位稳定；再以 Top-$Y\\%$（默认 1%）分位值缩放截断 $\\mathrm{LS}(s)=\\min(s/s_{[p_Y]},1)$（Eqs. 17–18）补偿余弦连乘衰减误差。 | 高（适合长序列/大参考库降显存） | RTX 3090 实测 $N_{I,\\max}=1000$ 仅 4520 MB / 61.2 ms；若 $Y\\%$ 过大（>2%）会把弱异常拉成正常导致 I-AUC 下滑。 |\n\n> **用户/仓库工程备注（非 PDF 正文）**：作者开源仓库 `https://github.com/hjf02/RareCLIP` 提供跨数据集适配权重；用户摘录环境为 Python 3.10、Torch 1.13.1 + CUDA 11.6，改路径运行 `test.sh` 即可推理，2080 Ti/T4 预计可跑但速度未实测。注意：**原文主表是在线零样本协议，不可与固定正常参考库的指标直接画等号**。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：MVTec-AD（15 类，10 物体 + 5 纹理）与 VisA（12 类）；在线模式以官方测试集初始序列加 5 个随机打乱种子（0–4）均值报告，单张 RTX 3090 测试。\n- **核心结论（Table 1 & Table 2）**：\n  - **Table 1 在线零样本**：\n    - MVTec-AD：`RareCLIP` I-AUC **98.2±0.2%** / I-F1-max **97.6±0.1%** / I-AP **99.3±0.1%** / P-AUC **97.7±0.2%** / P-F1-max **64.1±0.7%** / P-AP **66.1±1.0%** / PRO **93.5±0.1%**（`RareCLIP-d` 为 97.9/97.8，离线 `RareCLIP` 仅 91.5/91.5，batch 版 `MuSc` 为 97.7/97.1）。\n    - VisA：`RareCLIP` I-AUC **94.4±0.3%** / I-F1-max **90.8±0.4%** / I-AP **95.3±0.2%** / P-AUC **98.8±0.0%** / P-F1-max **50.9±0.3%** / P-AP **47.5±0.3%** / PRO **93.5±0.1%**（`RareCLIP-d` 为 93.5/98.9，离线 `RareCLIP` 仅 86.1/95.7，batch 版 `MuSc` 为 92.6/98.7）。\n  - **Table 2 少样本对比（4-shot）**：MVTec-AD 离线 `97.7 / 98.1`、在线 `98.7 / 98.2`；VisA 离线 `94.6 / 98.8`、在线 `95.5 / 98.8`（I/P-AUC），逼近 full-shot 方法（PatchCore 99.1/98.1, 94.8/98.5）。\n- **关键消融发现（Tables 3–6 & Fig. 4）**：\n  - **采样策略（Table 3）**：SCS 全面碾压 RS（MVTec `88.13/93.21`）、KCS（`88.05/93.10`, 4280.8 ms）、GCS（`97.18/93.17`, 2197.6 ms），SCS 达 **98.19/97.70**（MVTec）与 **94.40/98.80**（VisA），仅 **4352 MB / 59.4 ms**。\n  - **历史窗口 $N_{I,\\max}$ 扩展性（Table 4）**：从 50→200→1000 张时，`RareCLIP` 仅 `4298→4352→4520 MB`、`59.0→59.4→61.2 ms`；同条件下 `RareCLIP-d` 飙升至 `19586 MB / 310.8 ms`，`MuSc*` 飙升至 `19857 MB / 4054.7 ms`。\n  - **Loose Similarity $Y\\%$（Table 5）**：不加 LS 时为 MVTec `97.00/96.75`、VisA `93.24/98.32`；$Y=1\\%$ 提升至 **`98.19/97.70`**（+1.19/+0.95）与 **`94.40/98.80`**（+1.16/+0.48）；当 $Y$ 增至 5% 时 I-AUC 回落（MVTec `98.00`、VisA `93.92`）。\n  - **稀有度阈值 $X\\%$（Table 6）**：$X=5\\%$（`97.24/96.68`）易受单次偶发匹配干扰；$X=30\\%$ 最优（`98.19/97.70`、`94.40/98.80`）；$X=60\\%$（`97.26/97.76`、`93.62/98.71`）过度严苛反而降低图像级区分度。\n  - **历史累积曲线（Fig. 4，注：正文 p.7 笔误引用为 Fig. 3）**：随着历史图 $N$ 增加性能单调上升，约 $N=24$ 张后趋于平稳。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **全局固定 $X\\%$ 对多模态正常分布（如罕见晶粒方向/批次）存在误伤**：如果某种正常晶粒纹理仅在 10% 的硅片批次中出现，全局 $X=30\\%$ 会将其当成“稀有异常”。（*潜在补强方向：先经 **P006 `M013`** G2L 或 **P014 `M035`** 语义对齐检索筛选同风格正常子库，再在子库内计算 `M031` 支持度。*）\n2. **依赖 CLIP 文本先验且在线流受顺序影响**：TPB 对缺少自然语义词表的灰度 EL 缺陷（微裂纹/断栅/虚焊）区分力受限，同时在线模式混入高比例重复缺陷会导致“异常高频化”而失效。（*潜在补强方向：在有正常库场景直接剥离 TPB，仅迁移 `M031`/`M032` 到冻结 DINOv2 特征缓存，并与 **P015 `M036`** 单图正常原型互补。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P015（INP-Former）**：极具张力的双向互补——`P013` 提供**跨图片**统计支持度（可兜底 `P015` 面对大面积/重复裂纹把异常吸入 INP 的死穴），`P015` 提供**单图内部**对齐参照（可补救 `P013` 面对罕见晶粒批次时外部支持不足的误报）。\n  - 与 **P014（ADPretrain）**：`P014` 升级特征空间的类间/异常分离度，`P013 M031` 升级下游检索打分规则（从单近邻 max-NN 升维为跨多图独立支持度），两者处于管线上下游。\n- **与历史知识库的联想点**：\n  - **P006（EASE `M013` G2L）**：为 `M031` 提供风格一致的正常子库（对应用户已收藏的 `GrainEnv-AD` 主线），避免跨批次稀缺晶粒被误杀。\n  - **P002（LogSAD `M006`）**：对“最近邻距离 + 跨图稀有度 + 图内原型偏差”做正常验证集 Z-Score 校准对齐。\n  - **P003（ZeroCo `M007`）**：在多图支持计数前可叠加 Pre-Softmax 双向互惠核验，减少“伪近邻凑数”。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/hjf02/RareCLIP`；关联前作 MuSc（ICLR 2024）、PatchCore（CVPR 2022）、O-InReach（ECCV 2024）。\n"
    },
    {
      "id": "P014",
      "file": "knowledge-base/papers/P014_2026-12-29_adpretrain.md",
      "dateAdded": "2026-12-29",
      "title": "ADPretrain: Advancing Industrial Anomaly Detection via Anomaly Representation Pretraining",
      "shortTitle": "ADPretrain（面向工业异常检测的专用异常表征预训练）",
      "authors": "Xincheng Yao et al.",
      "venueYear": "NeurIPS 2025",
      "sourceUrl": "https://proceedings.neurips.cc/paper_files/paper/2025/hash/b251e7ae1513f065a462612d54c9824b-Abstract-Conference.html",
      "pdfPath": "pdfs/2026.12.29/Yao_ADPretrain_Advancing_Industrial_Anomaly_Detection_via_Anomaly_Representation_Pretraining_NeurIPS_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.29/Yao_ADPretrain_Advancing_Industrial_Anomaly_Detection_via_Anomaly_Representation_Pretraining_NeurIPS_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Representation Learning",
        "Contrastive Pretraining"
      ],
      "tags": [
        "Residual Features",
        "Angle-Norm Contrastive",
        "LKV-Attention",
        "FeatureNorm",
        "DINOv2"
      ],
      "tldr": "针对 ImageNet 预训练表征缺少“正常/异常”概念且与工业图像存在域偏移的瓶颈 → 在大规模工业数据集 RealIAD 上冻结主干提取类无关**残差特征**，并用中心平移角度对比 + 单边伪胡伯范数对比损失预训练单层 **LKV-Attn 特征投影器** → 直接替换原特征即令 DINOv2-B + PatchCore 在 VisA 跃升 +10.1% I-AUROC / +11.4% PRO，无参 `FeatureNorm` 在 MVTec-AD 达 98.2%/92.8%。",
      "moduleIds": [
        "M006",
        "M013",
        "M016",
        "M018",
        "M024",
        "M031",
        "M033",
        "M034",
        "M035"
      ],
      "bodyMarkdown": "# P014 · ADPretrain（面向工业异常检测的专用异常表征预训练）\n\n> **一句话定位（TL;DR）**：针对 ImageNet 预训练表征缺少“正常/异常”概念且与工业图像存在域偏移的瓶颈 → 在大规模工业数据集 RealIAD 上冻结主干提取类无关**残差特征**，并用中心平移角度对比 + 单边伪胡伯范数对比损失预训练单层 **LKV-Attn 特征投影器** → 直接替换原特征即令 DINOv2-B + PatchCore 在 VisA 跃升 +10.1% I-AUROC / +11.4% PRO，无参 `FeatureNorm` 在 MVTec-AD 达 98.2%/92.8%。\n> **信息覆盖度**：`Full PDF`（已核对 NeurIPS 2025 正文+清单+附录 29 页及 Eqs. 1–9、Tables 1–13、Figs. 1–5；开源代码：https://github.com/xcyao00/ADPretrain ；注：公开投影器文件大小与本地环境说明单独归入“用户/仓库工程备注”）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 主流嵌入类异常检测方法普遍依赖 ImageNet 预训练特征，但自然图像预训练目标（分类/实例对比/MIM）中不存在“正常 vs 异常”判别先验，且自然域与工业域间存在显著分布偏移。\n  - 若直接在下游小数据集上端到端微调主干，极易引发灾难性表征崩塌（catastrophic collapse），且微调权重无法跨数据集泛化。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 在大规模真实工业异常数据集 **RealIAD**（151,050 图：99,721 正常 + 51,329 异常）上，**冻结主干**只训练轻量投影器，并输入跨类别更不变的**残差特征** $r_{h,w}^l = x_{h,w}^l - x_n^*$（Sec. 3.1，源自 ResAD），能有效桥接预训练与未见下游类别。\n  - 两个向量的差异完全由**夹角（Angle）**与**范数（Norm）**决定，因此同时最大化正负夹角与范数间隔（配合正常中心平移与单边饱和停止推离）即可塑造线性可分的通用异常表征。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（DINOv2-B 取中间层 `[3, 6, 9, 12]`，输入 $224\\times 224$）：\n1. **残差特征构建（Sec. 3.1）**：每个位置特征 $x_{h,w}^l$ 从 $K$ 张正常参考图特征库 $\\mathcal{R}_l$（训练随机取 $K\\in\\{1,4,8\\}$、测试取 $K=8$）检索最近邻并相减得到 $r_{h,w}^l = x_{h,w}^l - x_n^*$。\n2. **Feature Projector（Sec. 3.3, LKV-Attn）**：每层独立挂 1 层（$L=1$）Transformer 风格投影器，将 self-attention 替换为**可学习 Key/Value 交叉注意力**（$N_r=2048$ 个可学习参考向量作为 $K,V$，输入特征作 $Q$），残差连接改为**减法操作**以消除正常模式。\n3. **双目标对比损失（Sec. 3.2, Eqs. 2–7）**：\n   - $\\mathcal{L}_{\\text{angle}}$（Eq. 2）：先减去正常特征均值中心 $c$ 得 $\\bar{x}_i = x_i - c$，再在仅异类负样本上做 InfoNCE（$\\tau=0.15$，仅原始视角作 anchor，防止增广图与异常误对比）。\n   - $\\mathcal{L}_{\\text{norm}}$（Eqs. 3–6）：用伪胡伯距离 $n_i = \\sqrt{\\|x_i\\|_2^2 + 1}-1$，将正常收进半径 $r=0.4$ 超球，将异常推出 $r'=r+\\Delta r=1.15$（当 $n_j>r'$ 时梯度归零防过拟合）；总损失 $\\mathcal{L}_{\\text{angle}}$ 权重 $\\lambda=1$（Eq. 7）。\n4. **语义对齐参考匹配（Appendix C, Eqs. 8–9）**：仅用于下游推理，用轻量 ResNet-18 第一层特征划分 $S\\times S$ 网格建 $N_c$ 聚类中心码本，按块间最大 KL 散度均值检索 Top-$K$ 空间对齐参考图（$S=5, N_c=5, K=8$，约 0.1 GFLOPs）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M033 | Residual-Feature Learnable KV-Subtraction Projector（残差特征可学习 KV 减法注意力投影器） | `多层残差特征 r^l (N×C)` -> `高判别异常表征 z^l (N×C)` | 以 $N_r=2048$ 个可学习参考向量作为 Key/Value，输入作 Query 做单层交叉注意力后执行**减法残差**以自适应剥离正常残差分布。 | 高（直接挂接对应骨干中间层，无须改下游检测器） | Table 7：`224²` 下 DINOv2-B 版 **21.3M 参数 / 137.7G FLOPs**；公开权重绑死 DINOv2-B，不可直接用于 S/14 缓存。 |\n| M034 | Center-Shifted Angle + One-Sided Pseudo-Huber Norm Contrastive Pretraining（中心平移角度与单边范数对比目标） | `带正常/异常掩膜的多层特征` -> `角度+范数联合对比损失 / 无参 FeatureNorm 分数` | 减去正常中心 $c$ 算余弦对比并配合伪胡伯超球单边收缩/推出（$r=0.4, \\Delta r=0.75$），使下游直接取 $\\|x_i\\|_2$（`FeatureNorm`）即可零建模打分。 | 中（预训练需大量掩膜异常数据，公开权重可直接推理） | 严禁解冻主干（Table 2(a) 解冻即崩塌）；可与 **P010** 合成/开发集掩膜微调思想结合，但需严格控制真实缺陷不泄漏至测试集。 |\n| M035 | Grid-Codebook KL Semantic-Aligned Reference Matcher（网格码本 KL 语义对齐参考检索） | `待测图 I + 正常参考库 {I_i}` -> `Top-K 对齐参考图索引` | 轻量 ResNet-18 一层特征分 $5\\times 5$ 网格聚 5 类得直方图，用块内最大 KL 散度均值检索最相似正常参考图（Eqs. 8–9）。 | 高（纯预处理/检索，~0.1 GFLOPs，可跨骨干复用） | 正常样本直方图可离线缓存；在非对齐、形态变化大的工业图上可有效缓解 8-shot 随机参考失效问题。 |\n\n> **用户/仓库工程备注（非 PDF 正文）**：开源仓库 `https://github.com/xcyao00/ADPretrain`，HuggingFace 提供 DINOv2-B 角度投影器公开权重（用户摘录约 83.5 MB）。运行环境参考 Torch 1.13.1+cu117，原实验为 RTX 4090 24GB，单图 `224px`、batch=1 下推荐 3090，峰值显存/耗时待实测；需独立验证是否比原生 DINOv2-B 更易分辨 EL 缺陷。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：MVTec-AD、VisA、BTAD、MVTec3D、MPDD 五大基准，固定默认下游超参直接替换特征，报告 `I-AUROC / PRO`（默认种子 42，输入 $224\\times 224$，8-shot 参考）。\n- **核心结论（Table 1, DINOv2-Base）**：\n  - **PatchCore / PatchCore†**：MVTec `95.5/82.7 → 99.0/87.4`（+3.5/+4.7）、VisA `82.8/69.9 → 92.9/81.3`（**+10.1/+11.4**）、BTAD `90.2/61.7 → 94.3/62.2`、MVTec3D `72.9/78.9 → 82.8/87.5`、MPDD `89.4/72.2 → 92.4/88.7`。\n  - **UniAD / UniAD†**：MVTec `71.1/81.5 → 97.1/91.2`（+26.0/+9.7）、VisA `90.6/84.4 → 94.4/87.3`、MVTec3D `66.6/78.3 → 85.3/91.8`。\n  - **FeatureNorm / FeatureNorm†**（直接用 L2 范数作异常分）：MVTec `48.4/28.9 → 98.2/92.8`、VisA `52.2/30.1 → 94.8/87.2`、BTAD `54.9/15.3 → 95.1/71.7`、MPDD `44.0/36.3 → 93.6/93.1`。\n  - **关键负结果边界（PaDiM†）**：**并非所有检测器与数据集都受益**——DINOv2-B + PaDiM 在 BTAD I-AUROC **`96.6 → 95.2`（-1.4）**、MVTec3D **`82.1 → 81.5`（-0.6）**（DINOv2-L 下 MVTec 亦微跌 `-0.1`，PatchCore 在 MPDD 跌 `-2.9`）。\n- **关键消融发现（Tables 2–6 & 8–13）**：\n  - **冻结主干与双损失互补（Table 2(a), ImageBind on VisA）**：Non-residual 无损 `92.6/86.3 | 91.6/81.3 | 49.2/44.5` → Residual + Angle&Norm + 冻结主干达 **`95.4/88.7 | 94.6/87.0 | 94.2/89.0`**；若解冻主干（ExpID 2.8），PatchCore 暴跌至 **`78.4/32.1`**，FeatureNorm 崩塌至 `51.9/20.7`。\n  - **投影器架构（Table 2(b)）**：LKV-Attn（`95.5/88.8 | 94.7/87.6 | 94.5/89.3`）全面超越 Linear、MLP、Self-Attn、Cross-Attn 与 Self+Cross Attn。\n  - **少样本与抗噪鲁棒性（Table 3）**：仅用 10% 正常数据时，PaDiM 在 MPDD 暴涨 `+28.3/+19.2`；混入 10% 异常噪声（SoftPatch overlap 设定）时，增益幅度甚至大于干净设定。\n  - **4-shot 对比（Table 5, ImageBind）**：无参 `FeatureNorm‡` 在 VisA 达 **`94.5 / 98.1 / 89.3`**（I-AUC/P-AUC/PRO），超越 KAG-Prompt（`93.3 / 97.7 / 87.6`）与 ResAD（`90.8 / 97.5 / -`）。\n  - **预训练规模（Table 6）**：RealIAD 预训练全面优于 MVTecAD 预训练，排除简单“数据泄漏红利”质疑（Appendix B.2）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **输入参考敏感且固定 8-shot 随机参考难覆盖高变异正常纹理**：Appendix C 指出若参考集未能覆盖当前图的正常模式，残差减法反而保留正常晶粒噪声。（*潜在补强方向：启用 `M035` 网格码本 KL 语义对齐检索，或接入 **P006 `M013`** G2L 风格子库筛选对齐参考。*）\n2. **仅适用于嵌入类方法且骨干版本绑定**：无法直接加载至现有 DINOv2-S/14 特征缓存，须切换到 DINOv2-B/14（`224px`）重提特征；此外 224² 分辨率下极细裂纹可能受粗网格限制，且 PaDiM 局部高维协方差估计在部分数据集出现负增益。（*潜在补强方向：与 **P008 `M018`** JAFAR 对照或搭配 **P013 `M031`** 跨图稀有度替代高斯协方差建模。*）\n3. **投影器未在主干编码期看到正常参考（Sec. B.5 作者自陈）**：编码本身仍无参考上下文对比。（*潜在补强方向：后续可探索多参考上下文交互或与 **P015** INP-Guided 解码互补。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P013（RareCLIP）**：ADPretrain 优化特征度量空间，RareCLIP 的 `M031` 优化跨图支持度打分，在统一 DINOv2-B/14 骨干下可无缝串联（`FeatureNorm` + `M031`）。\n  - 与 **P015（INP-Former）**：两者分别走“外部参考残差投影”和“单图内在原型重构”两条路径，`M035` 的轻量 KL 对齐参考思维可辅助参考选样，但因层位和分辨率（224 vs 392）不同，不建议盲目叠加双训练头。\n- **与历史知识库的联想点**：\n  - **P006（EASE `M013`）**：与 `M035` 都是“轻量先检索风格对齐参考子库”，可对比 ResNet-18 网格 KL vs DINOv2 全局 G2L 在多晶硅片上的匹配质量。\n  - **P002（LogSAD `M006`）**：用于校准对齐 `FeatureNorm` 与常规 Patch 检索距离。\n  - 主动规避已被用户拒绝的 `P007 (M016)` 与 `P010 (M024)`。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/xcyao00/ADPretrain`；关联前作 ResAD（NeurIPS 2024）、SoftPatch（NeurIPS 2022）、RealIAD（CVPR 2024）。\n"
    },
    {
      "id": "P015",
      "file": "knowledge-base/papers/P015_2026-12-29_inp-former.md",
      "dateAdded": "2026-12-29",
      "title": "Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection",
      "shortTitle": "INP-Former（从单张图像内部提取内在正常原型的通用异常检测）",
      "authors": "Wei Luo et al.",
      "venueYear": "CVPR 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/CVPR2025/papers/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.29/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.29/Luo_Exploring_Intrinsic_Normal_Prototypes_within_a_Single_Image_for_Universal_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Universal AD",
        "Self-Supervised ViT"
      ],
      "tags": [
        "Intrinsic Normal Prototypes",
        "Feature Reconstruction",
        "Soft Mining Loss",
        "DINOv2-R",
        "Few-Shot AD"
      ],
      "tldr": "针对外部训练集原型与待测图间存在“正常性错位（misaligned normality）”的本质痛点 → 提出从待测图**自身**动态提取 $M=6$ 个内在正常原型（INP）并引导去残差 ReLU 解码器仅重建正常特征（配合 $\\mathcal{L}_c$ 与 $\\mathcal{L}_{sm}$） → 多类设置 MVTec/VisA/Real-IAD 达 99.7/98.9/90.5% I-AUROC，4-shot VisA 超 PromptAD +7.3%，且解码注意力计算量骤降约 130×。",
      "moduleIds": [
        "M002",
        "M003",
        "M014",
        "M029",
        "M035",
        "M036",
        "M037",
        "M038"
      ],
      "bodyMarkdown": "# P015 · INP-Former（从单张图像内部提取内在正常原型的通用异常检测）\n\n> **一句话定位（TL;DR）**：针对外部训练集原型与待测图间存在“正常性错位（misaligned normality）”的本质痛点 → 提出从待测图**自身**动态提取 $M=6$ 个内在正常原型（INP）并引导去残差 ReLU 解码器仅重建正常特征（配合 $\\mathcal{L}_c$ 与 $\\mathcal{L}_{sm}$） → 多类设置 MVTec/VisA/Real-IAD 达 99.7/98.9/90.5% I-AUROC，4-shot VisA 超 PromptAD +7.3%，且解码注意力计算量骤降约 130×。\n> **信息覆盖度**：`Full PDF`（已核对 CVPR 2025 正文 10 页及 Eqs. 1–4、Tables 1–5、Figs. 1–8；开源代码：https://github.com/luow23/INP-Former ；注：附录 S8 零样本数值、参数量/FLOPs 与代码评估修正归入“用户/仓库工程备注”）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有无监督异常检测普遍把待测图与**外部训练集**提取的正常原型/分布对比。在少样本下类内形态差异导致原型严重错位（Fig. 1a）；在多类设置下不同类的正常原型可能恰好长得像另一类的异常（Fig. 1b），造成误报或漏检。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 大多数工业异常仅占局部区域，即使在缺陷图中，绝大部分区域仍是正常纹理，且与异常共享**完全相同的成像条件、晶粒尺度与几何上下文**。因此，直接从单张待测图内部提取简洁的 **Intrinsic Normal Prototypes（INPs）**，比外部训练集原型天然更对齐。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（默认冻结 DINOv2-R ViT-Base/14，输入 $448^2$ 中心裁剪至 $392^2$）：\n1. **INP Extractor（Sec. 3.2, Eqs. 1–2）**：将多层编码特征求和得 $\\mathbf{F}_{\\mathcal{Q}}\\in\\mathbb{R}^{N\\times C}$，用 $M=6$ 个可学习 Token $\\mathbf{T}$ 作 Query、$\\mathbf{F}_{\\mathcal{Q}}$ 作 Key/Value 执行交叉注意力与 FFN，聚合出 6 个 INPs $\\mathbf{P}$。辅以 **INP Coherence Loss** $\\mathcal{L}_c = \\frac{1}{N}\\sum_{i=1}^N \\min_m \\mathcal{S}(\\mathbf{F}_{\\mathcal{Q}}(i), p_m)$ 约束每个正常特征贴近最近原型，防止原型捕获稀疏异常。\n2. **Bottleneck（MLP）**：融合多层编码特征。\n3. **INP-Guided Decoder（Sec. 3.3, Eq. 3）**：8 层解码器，**仅用提取出的 $\\mathbf{P}$ 作为 Key/Value**（输出必然是正常原型的线性组合，根治恒等映射），注意力改用 ReLU 激活抑制弱相关噪声，并**刻意移除第一条残差连接**避免异常特征直通后续层。复杂度由 $O(N^2C)/O(N^2)$ 降至 $O(NMC)/O(NM)$。\n4. **Soft Mining Loss（Sec. 3.4, Eq. 4）**：依据各区域余弦误差与批均值的比值 $w^l(h,w)=[M^l(h,w)/u(M^l)]^\\gamma$（$\\gamma=3.0$）连续调整梯度权重；总损失 $\\mathcal{L}_{\\text{total}} = \\mathcal{L}_{sm} + \\lambda \\mathcal{L}_c$（$\\lambda=0.2$），StableAdamW（`lr=1e-3, wd=1e-4`）训练 200 epochs。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M036 | Single-Image INP Extractor & Coherence Loss（单图内在正常原型提取器与一致性约束） | `多层 Patch 特征 F_Q (N×C)` -> `M 个内在原型 P (M×C) + 一致性距离图 d_i` | 用少量可学习 Query（$M=6$）经交叉注意力聚合当前图主流正常纹理，并由最近原型余弦均值 $\\mathcal{L}_c$ 约束不吸入离群异常（Eqs. 1–2）；免训练版可直接用低异常分区域聚类提取。 | 高（核心“图内参照”思想可直接免训练迁移至现有特征缓存） | 隐含“异常为局部少数、主背景正常”假设；遇大面积缺陷或与背景同分布的逻辑错位易将异常吸入原型。 |\n| M037 | Residual-Free ReLU INP-Guided Decoder（去残差 ReLU 原型引导线性复杂度解码器） | `上层特征 f_D^{l-1} (N×C) + 原型 P (M×C)` -> `重建特征 f_D^l (N×C)` | 将 $K,V$ 锁死在 $M=6$ 个正常原型上并去掉首条残差直连 + 启用 ReLU 注意力（Eq. 3），根除恒等映射并压缩注意力代价。 | 高（可直接替代 **P001 `M002`** 失焦线性解码器） | Table 1：`Al=Q K^T` MACs 降 **130.7×**（943.5M→7.22M），K/V/A 显存降 **~128×**（2.30/2.30/2.34→0.018 MB）。 |\n| M038 | Relative-Error Soft Mining Loss（相对重建误差连续软挖掘损失） | `编码/解码特征 (f_Q^l, f_D^l)` -> `温度幂次重加权余弦损失 L_sm` | 以 $w^l=[M^l/u(M^l)]^\\gamma$（$\\gamma=3.0$）连续放大批内难重建正常区域的梯度（Eq. 4），收窄正常与异常误差分布重叠（Fig. 5）。 | 高（纯损失函数替换，可升级 **P001 `M003`** 硬阈值 0.1× 缩放） | 需搭配抑制恒等映射的瓶颈/解码器，否则易加速记忆异常噪声。 |\n\n> **用户/仓库工程备注（非 PDF 正文）**：开源仓库 `https://github.com/luow23/INP-Former` 提供多类、1/2/4-shot 权重及零样本脚本（可直接用 VisA 权重测 MVTec 免重训）。用户摘录 Base 共 139.8M 参数（FP32 权重约 0.56GB，非峰值显存）、98 GFLOPs，原实验 4090 24GB，环境 Python 3.8 / Torch 2.0+cu118；**作者后续修正了 GT mask 评估 bug，当前代码 AP/F1 可能略低于原表**。此外用户指出**附录 S8 零样本 MVTec 仅 80.8% / 88.0%（I/P-AUROC），严禁与多类设置 99.7% / 98.5% 混淆**。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：MVTec-AD、VisA、Real-IAD，指标 Image-level（I-AUROC/I-AP/I-F1）与 Pixel-level（P-AUROC/P-AP/P-F1/AUPRO）。\n- **核心结论（Tables 2–4）**：\n  - **Table 2 多类统一检测**（全面优于 **P001** Dinomaly）：\n    - MVTec-AD：`99.7 / 99.9 / 99.2`（Image），`98.5 / 71.0 / 69.7 / 94.9`（Pixel）。\n    - VisA：`98.9 / 99.0 / 96.6`（Image），`98.9 / 51.2 / 54.7 / 94.4`（Pixel；注：正文 p.5 文字记 P-AUROC 为 98.8，Table 2 印刷为 98.9）。\n    - Real-IAD：`90.5 / 88.1 / 81.5`（Image），`99.0 / 47.5 / 50.3 / 95.0`（Pixel，较第二名 I-level 提升 +1.2/+1.3/+1.3，P-AP +4.7）。\n  - **Table 3 少样本（4-shot）**：MVTec `97.6/98.6/97.0` | `97.0/65.9/65.6/92.9`；VisA **`96.4/96.0/93.0`** | `97.7/49.3/54.3/93.1`（I-AUROC 超 PromptAD +7.3）；Real-IAD `76.7/72.3/71.7` | `97.3/32.2/36.7/89.0`。\n  - **Table 4 单类检测**：MVTec `99.7/70.2/95.4`、VisA `98.5/49.2/93.8`、Real-IAD `92.1/48.1/95.6`（I-AUROC / P-AP / AUPRO）。\n  - **Sec. 4.4.2 跨数据集零样本探索**：Real-IAD 训练后直接测未见类，MVTec / VisA P-AUROC 分别达 **88.0% / 88.7%**（仅用距离图即可超 WinCLIP）。\n- **关键消融发现（Table 5 & Table 1 & Fig. 6）**：\n  - **总体消融（Table 5, MVTec / VisA）**：\n    - 基线（类 RD4AD）：MVTec P `97.19/61.73/62.94/92.73`，VisA P `97.50/47.24/51.90/82.85`；\n    - 仅加 **INP 模块**（Extractor+Decoder，**最大跃升**）：MVTec P `98.32/69.82/69.38/94.69`（P-AP **+8.09**），VisA P `98.41/50.34/54.23/93.63`（AUPRO **+10.78**）；\n    - 再加 $\\mathcal{L}_c$：MVTec `98.39/70.01/69.53/95.10`，VisA `98.46/51.09/54.46/93.71`；\n    - 再加 $\\mathcal{L}_{sm}$：MVTec **`98.48/71.02/69.65/94.87`**（I-AUROC 99.67），VisA **`98.90/51.22/54.74/94.36`**（I-AUROC 98.90）。\n  - **原型数 $M$（Fig. 6）**：$M>4$ 后趋于稳定，$M$ 过大（如 12–200）时异常 token 混入原型反而导致性能轻微下降，因此取 $M=6$。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **大面积缺陷/重复缺陷或与背景分布相似的逻辑异常易漏检（Sec. 5 原文自陈）**：例如 MVTec Transistor 错位异常与背景高度相似，导致 INP Extractor 错误将其吸纳为正常原型。**原文作者明确指出未来工作应“将单图 INP 与外部预存原型结合”**——直接为今日 **Idea 1** 提供理论背书。\n2. **完整训练成本高且需区分多类 vs 零样本协议**：在 EL 上从头训 200 epochs 不划算；单图直接跨数据集零样本推理精度远低于多类满训，应先用公开权重做轻量探针再决策。\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P013（RareCLIP）**：天作之合的“单图内生原型（INP）× 跨图外部支持度（Rarity）”双参照——恰是 `P015` Sec. 5 作者钦定的未来方向！\n  - 与 **P014（ADPretrain）**：`M035` 的语义对齐外部参考可帮助核验 INP 是否混入了异常。\n- **与历史知识库的联想点**：\n  - 直接演进自 **P001（Dinomaly）**：`M037`（去残差 ReLU 原型解码器）可低成本替代 `M002`（失焦线性注意力），`M038`（连续软挖掘）可升级 `M003`（硬阈值 0.1× 缩放）。\n  - 可结合 **P012（CoMet `M029`）**：对 ELPV `0.333/0.666` 不确定标注加带下界的 IQR 软降权。\n  - 与 **P006（EASE `M014` SR）**：同样是利用单图内部结构做对比校准，但 `M036` 以低分锚定/多原型表达异质正常晶粒，优于 `M014` 在纯正常单峰图上的硬前背景二分假设。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/luow23/INP-Former`；关联前作 Dinomaly（CVPR 2025）、Zero-shot Texture AD（WACV 2023）。\n"
    },
    {
      "id": "P016",
      "file": "knowledge-base/papers/P016_2026-12-30_dictas.md",
      "dateAdded": "2026-12-30",
      "title": "DictAS: A Framework for Class-Generalizable Few-Shot Anomaly Segmentation via Dictionary Lookup",
      "shortTitle": "DictAS（基于稀疏字典查询的跨类别少样本异常分割）",
      "authors": "Zhen Qu et al.",
      "venueYear": "ICCV 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/ICCV2025/papers/Qu_DictAS_A_Framework_for_Class-Generalizable_Few-Shot_Anomaly_Segmentation_via_Dictionary_ICCV_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.30/Qu_DictAS_A_Framework_for_Class-Generalizable_Few-Shot_Anomaly_Segmentation_via_Dictionary_ICCV_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.30/Qu_DictAS_A_Framework_for_Class-Generalizable_Few-Shot_Anomaly_Segmentation_via_Dictionary_ICCV_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Few-Shot Anomaly Segmentation",
        "Vision-Language Models"
      ],
      "tags": [
        "Dictionary Lookup",
        "Sparsemax",
        "Self-Supervised Learning",
        "CLIP",
        "Few-Shot AD"
      ],
      "tldr": "针对跨类别少样本异常分割（FSAS）过度依赖已见真实异常先验、且最近邻/稠密线性重建易受噪声与过重建干扰的痛点 → 将 FSAS 重构为自监督“字典查询”任务，结合 `Q/K/V` 生成器、概率单纯形稀疏查询模块（SPM / Sparsemax）及防过重建正则（`L_CQC` + `L_TAC`） → 4-shot MVTec-AD 达 `98.6/95.1/66.8%`（P-AUROC/PRO/AP），VisA 达 `98.8/91.9/41.8%`，且单张 RTX 3090 实测仅 `3.4 GB / 73.5 ms`。",
      "moduleIds": [
        "M011",
        "M013",
        "M018",
        "M031",
        "M036",
        "M037",
        "M038",
        "M039",
        "M040",
        "M041"
      ],
      "bodyMarkdown": "# P016 · DictAS（基于稀疏字典查询的跨类别少样本异常分割）\n\n> **一句话定位（TL;DR）**：针对跨类别少样本异常分割（FSAS）过度依赖已见真实异常先验、且最近邻/稠密线性重建易受噪声与过重建干扰的痛点 → 将 FSAS 重构为自监督“字典查询”任务，结合 `Q/K/V` 生成器、概率单纯形稀疏查询模块（SPM / Sparsemax）及防过重建正则（`L_CQC` + `L_TAC`） → 4-shot MVTec-AD 达 `98.6/95.1/66.8%`（P-AUROC/PRO/AP），VisA 达 `98.8/91.9/41.8%`，且单张 RTX 3090 实测仅 `3.4 GB / 73.5 ms`。\n> **信息覆盖度**：`Full PDF`（已核对 ICCV 2025 正文 10 页及 Eqs. 1–11、Algorithm 1、Tables 1–5、Figs. 1–5；开源代码：https://github.com/xiaozhen228/DictAS ；注：环境版本与单图测试脚本备注单独归入“用户/仓库工程备注”）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 类别相关（class-dependent）FSAS 方法（如 PromptAD）需针对每个未见类别单独微调，产线换线扩展性受限。\n  - 既有跨类别通用（class-generalizable）FSAS 方法（如 WinCLIP、APRIL-GAN）高度依赖辅助训练集中已见真实异常的“经验知识”，难以泛化到全新异常形态；FastRecon 类线性回归特征重建则容易**过重建（over-reconstruction）**异常区域。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 人类检验员只需几张正常参考图即可发现新类别缺陷，本质是执行一次**字典查询（dictionary lookup）**：如果某个待测局部区域无法从正常字典中被少数相关条目稀疏组合解释，它就是异常。\n  - 在无任何像素级异常标注下，仅利用原始正常图（旋转/遮挡增广作参考，$k=1$）+ DRÆM 合成异常作查询，即可通过自监督学习迁移通用字典查询能力。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（默认 CLIP `ViT-L-14-336`，输入 $336\\times 336$，抽取 `[6, 12, 18, 24]` 层 Patch 特征）：\n1. **Dictionary Construction（Sec. 3.2，Eqs. 1–4）**：`AttnBlock`（多头自注意力 + 双层 MLP）构成 $g_Q, g_K, g_V$ 将查询与正常参考特征分别映射为 $\\mathbf{F}_Q^l, \\mathbf{F}_K^l, \\mathbf{F}_V^l$；其中 $g_V$ 额外保留残差直连 $\\mathbf{F}_n^l + \\mathrm{AttnBlock\\_V}(\\mathbf{F}_n^l)$ 以保护细粒度正常纹理细节。\n2. **Dictionary Lookup & SPM（Sec. 3.3，Eqs. 5–6，Algorithm 1）**：计算 Query-Key 相似度 $\\mathbf{z}=\\mathbf{x}_Q^l \\mathbf{F}_K^{l\\top}$，经 **Sparse Probability Module（SPM，即 Sparsemax 欧氏投影）** 在概率单纯形上稀疏化求解 $\\hat{\\mathbf{w}}_u=\\max(z_u-\\tau,0)$（动态阈值 $\\tau=\\tau_{t^*}$），加权融合得重建特征 $\\mathbf{x}_r^l=\\hat{\\mathbf{w}}\\mathbf{F}_V^l$。\n3. **Query Discrimination Regularization（Sec. 3.4，Eqs. 7–10）**：\n   - $\\mathcal{L}_q = \\sum_l \\mathbb{E}_{\\mathcal{N}}[d]$（正常区域余弦重建距离最小化）；\n   - $\\mathcal{L}_{CQC} = \\sum_l \\max(0, \\mathbb{E}_{\\mathcal{N}}[d] - \\mathbb{E}_{\\mathcal{A}}[d])$（对比查询约束：拉大异常重建距离与正常重建距离的间隔）；\n   - $\\mathcal{L}_{TAC}$：利用 WinCLIP 双类文本提示将重建后的全局表征对齐到正常文本空间，防止异常被“偷梁换柱”重构为正常。\n   - 总损失 $\\mathcal{L}=\\mathcal{L}_q + \\lambda_1\\mathcal{L}_{CQC} + \\lambda_2\\mathcal{L}_{TAC}$（默认 $\\lambda_1=\\lambda_2=0.1$）。\n4. **推理期（Eq. 11）**：直接用 $k\\ge 1$ 张真实正常图构建字典，跨 $L$ 层平均余弦距离并上采样输出像素异常图 $\\mathbf{M}$。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M039 | Sparse Probability Simplex Dictionary Lookup（概率单纯形稀疏字典查询 SPM / Sparsemax） | `查询特征 x_q + 正常字典特征 (F_K, F_V)` -> `稀疏权重 ŵ、活跃支持数 t*、重建特征 x_r` | 按 Algorithm 1 对相似度向量求解单纯形投影 $\\hat{w}_u=\\max(z_u-\\tau,0)$，自适应将无关背景置零并允许少数相关正常 Patch 凸组合重建当前 Patch。 | 高（零额外参数，**可直接接入冻结 DINOv2-S/14 特征缓存**） | 无需训练即可作免训练稀疏检索器替代 1-NN；高参考量下须注意 `z` 的尺度缩放（温度 $\\tau_s$）以防过度稠密或退化为 1-NN。 |\n| M040 | Self-Supervised Q/K/V Dictionary Generators + CQC/TAC Regularization（自监督字典生成器与防过重建正则） | `正常参考图 + 合成异常查询图` -> `自适应 (F_Q, F_K, F_V) 与防过重建约束损失` | `g_Q/g_K/g_V`（Value 带残差）配合 $\\mathcal{L}_{CQC}$ 拉大异常/正常重建间距及 $\\mathcal{L}_{TAC}$ 全局正常文本对齐，阻止强重建能力“吞掉”异常。 | 中（`L_CQC` 可独立拔出用于任意重建/原型检测头的轻量化防过重建约束；完整版需 30 epochs 训练） | 完整版在 RTX 3090 训练 30 epochs（`bs=24`, Adam `lr=1e-4`）；无 CLIP 场景可剥离 `L_TAC` 仅保留 `L_CQC`。 |\n\n> **用户/仓库工程备注（非 PDF 正文）**：开源代码 `https://github.com/xiaozhen228/DictAS`，作者仓库环境 Python 3.10、Torch 2.1.1、CUDA 11.8；支持直接加载公开 VisA 权重用 `test_single_image.py` 跑自带 `cable` 示例（1 测试图 + 4 正常参考，无需下载数据集或 DTD）。**注意**：脚本会清空输出目录，务必指定全新输出路径；2080 Ti 与目标 EL 数据上的实际显存/耗时未实测。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：5 个工业基准（MVTecAD、VisA、MVTec3D-RGB、MPDD、BTAD）+ 2 个医学基准（RESC、BrasTS）；辅助训练使用 VisA 正常图（测 VisA 时切至 MVTecAD 正常图），固定同一组 $k$-shot 参考重复 5 次，指标为像素级 `AUROC / PRO / AP`。\n- **核心结论（Table 1, 4-shot, `ViT-L-14-336 @ 336²`）**：\n  - MVTecAD：**`98.6 / 95.1 / 66.8%`**（较次优 PromptAD AP `+9.3`）；VisA：**`98.8 / 91.9 / 41.8%`**；MVTec3D：`98.4 / 94.9 / 44.2%`；MPDD：`98.4 / 95.8 / 42.9%`；BTAD：`98.0 / 83.3 / 66.8%`。\n  - 工业 5 集均值：**`98.4 / 92.2 / 52.5%`**（超越次优 `PromptAD` `+1.3 / +2.6 / +5.5`）；医学 2 集均值：**`97.4 / 83.4 / 67.1%`**（RESC `97.5/89.7/74.9`，BrasTS `97.3/77.2/59.3`）。\n- **效率对比（Table 2, MVTecAD 4-shot, RTX 3090）**：\n  - `DictAS`：**`3.4 GB / 73.5 ms / AP 66.8±0.4%`**；对比 PromptAD `2.1 GB / 81.3 ms / 57.5±0.6`、FastRecon+ `3.4 GB / 150.5 ms / 53.9±0.6`、APRIL-GAN `3.8 GB / 227.6 ms / 46.6±0.5`、WinCLIP `15.8 GB / 8227.5 ms / 39.2±1.1`。\n  - *注：用户导读提示尚未下载权重实测，但 PDF 原文 Table 2 已报告 RTX 3090 4-shot 实测 `3.4 GB / 73.5 ms`；实际多图/更高分辨率显存仍需复现时复核。*\n- **关键消融发现（Tables 3–5 & Fig. 5）**：\n  - **组件消融（Table 3, MVTecAD 4-shot）**：`w/o Query Generator` AP 跌至 `63.5`（-3.3，**单项最大跌幅**）、`w/o Key Generator` `63.8`、`w/o Value Generator` `64.2`；损失消融 `w/o L_CQC` `64.6`（-2.2）、`w/o L_TAC` `65.0`（-1.8）、同时去掉两者跌至 `63.7`（-3.1）。*（核对勘误：原文 p.8 正文将 $\\mathcal{L}_{TAC}$ 与 $\\mathcal{L}_{CQC}$ 的 AP 增量 2.2% vs 1.8% 写反，以 Table 3 数据为准。）*\n  - **查询策略随 shot 数变化（Table 4, MVTecAD Pixel AP）**：\n    - `Maximum Lookup`（1-NN）：1/2/4/8/16-shot 为 `52.2 / 56.5 / 59.1 / 59.7 / 60.6`\n    - `Dense Lookup`（Softmax）：`60.2 / 62.9 / 63.7 / 63.6 / 63.8`\n    - **`Sparse Lookup`（SPM）**：**`61.1 / 63.9 / 66.8 / 67.0 / 68.5`**（随参考数增加优势持续扩大，16-shot 较 Dense 高 `+4.7`、较 Max 高 `+7.9`）。\n  - **骨干与分辨率（Table 5）**：`ViT-B-16-224@336²` 仅 `43.3 ms` 即达 `98.1/93.3/64.8`；`ViT-L-14-336@518²` 升至 `98.7/95.6/68.7`，但耗时升至 `235.6 ms`（3.2×）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **高自由度字典仍可能把部分细小/低对比缺陷线性组合“解释掉”**：尽管有 `L_CQC` 与 `L_TAC` 约束，论文主要在 4–16 shot MVTec/VisA 评测；在多晶硅（Poly）等高度多样纹理的大参考库下，稀疏组合仍存在漏检微裂纹的风险。（*潜在补强方向：引入 **P018** 启发的多子集重采样残差波动评估不确定性，并结合 **P013 `M031`** 跨图独立支持度核验。*）\n2. **默认 `336²` 输入对极细微缺陷与跨类别未知正常变体有分辨率瓶颈，且未显式输出查询不确定性**：`SPM` 实际上天然副产出“活跃参考数 $t^*$”与权重熵，但原文丢弃了这些诊断信号。（*潜在补强方向：将 `t*` 与子集方差用于触发 **P008 `M018`** 局部高清放大或主动补拍。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P018（Bayes-PFL）**：同出 CASIA 陶显/曲镇团队；`P016` 提供**正常参考侧的稀疏组合重建**，`P018` 提供**多假设分布采样思想**——免训练迁移到 DINOv2 缓存即构成子集重采样稀疏重建。\n  - 与 **P017（FAPrompt）**：`P016` 的 `L_TAC` 仍用粗粒度手工 WinCLIP 模板，可用 `P017` 的 `M041` 细粒度复合异常提示替代粗提示以强化防过重建判别力。\n- **与历史知识库的联想点**：\n  - **P015（INP-Former `M036`/`M037`/`M038`，用户当前 `running` 主线 `2026-12-29#idea-3`）**：`M039`（外部字典 SPM）与 `M040`（`L_CQC`）恰好补救 `P015` Sec. 5 自陈的“大面积/重复异常被吸入单图 INP”的致命局限！\n  - **P013（RareCLIP `M031`）**：`M039` 决定“少数正常 Patch 如何共同解释”，`M031` 核验这些解释源是否分布在足够多的独立正常图中，形成防偶然撞库闭环。\n  - **P006（EASE `M013`）** & **P005（DSS `M011`）**：可将 `M039` 反转用于无训练背景可解释性分割（伪装/显著目标发现）。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/xiaozhen228/DictAS`；关联前作 FastRecon（ICCV 2023）、Sparsemax（ICML 2016）。\n"
    },
    {
      "id": "P017",
      "file": "knowledge-base/papers/P017_2026-12-30_faprompt.md",
      "dateAdded": "2026-12-30",
      "title": "Fine-grained Abnormality Prompt Learning for Zero-shot Anomaly Detection",
      "shortTitle": "FAPrompt（细粒度异常提示学习的零样本异常检测）",
      "authors": "Jiawen Zhu et al.",
      "venueYear": "ICCV 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/ICCV2025/papers/Zhu_Fine-grained_Abnormality_Prompt_Learning_for_Zero-shot_Anomaly_Detection_ICCV_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.30/Zhu_Fine-grained_Abnormality_Prompt_Learning_for_Zero-shot_Anomaly_Detection_ICCV_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.30/Zhu_Fine-grained_Abnormality_Prompt_Learning_for_Zero-shot_Anomaly_Detection_ICCV_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Zero-Shot Anomaly Detection",
        "Vision-Language Models"
      ],
      "tags": [
        "Prompt Learning",
        "Fine-grained Abnormality",
        "ELPV",
        "CLIP",
        "Orthogonal Constraint"
      ],
      "tldr": "针对既有零样本 CLIP 方法只学习粗粒度笼统异常语义（如 damaged / defective）、且忽略测试图自身异常线索的瓶颈 → 提出正常锚定的复合异常提示学习（CAP + 正交约束 $\\mathcal{L}_{oc}$）与样本级数据依赖异常先验（DAP + 正常置零损失 $\\mathcal{L}_{prior}$） → 在 19 个工业/医学数据集大幅领先，其中 **ELPV 零样本达 `83.7 / 92.1%`（I-AUROC / AP）**，超越 AnomalyCLIP 与 FiLO。",
      "moduleIds": [
        "M006",
        "M016",
        "M024",
        "M031",
        "M040",
        "M041",
        "M042",
        "M043",
        "M044"
      ],
      "bodyMarkdown": "# P017 · FAPrompt（细粒度异常提示学习的零样本异常检测）\n\n> **一句话定位（TL;DR）**：针对既有零样本 CLIP 方法只学习粗粒度笼统异常语义（如 damaged / defective）、且忽略测试图自身异常线索的瓶颈 → 提出正常锚定的复合异常提示学习（CAP + 正交约束 $\\mathcal{L}_{oc}$）与样本级数据依赖异常先验（DAP + 正常置零损失 $\\mathcal{L}_{prior}$） → 在 19 个工业/医学数据集大幅领先，其中 **ELPV 零样本达 `83.7 / 92.1%`（I-AUROC / AP）**，超越 AnomalyCLIP 与 FiLO。\n> **信息覆盖度**：`Full PDF`（已核对 ICCV 2025 正文 11 页及 Eqs. 1–11、Tables 1–5、Figs. 1–3；开源代码：https://github.com/mala-lab/FAPrompt ；注：原文将输入尺寸与训练超参放在 Appendix B，相关环境版本与 `518×518` 备注单独归入“用户/仓库工程备注”）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 手工提示（WinCLIP）或单一可学习异常提示（AnomalyCLIP）把所有缺陷压缩进同一个粗粒度概念（如 “defective”），忽略异常本质上是**依附于同一正常语义的多样化细微偏离**，导致跨数据集迁移时表达同质化。\n  - CoCoOp 类图像级条件提示会带来两大副作用：① 只引入类别级粗语义；② 对**正常测试图**同样注入图像特征噪声，反而破坏异常提示的判别力。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 在共享的一条正常可学习提示 $\\mathcal{P}^n$ 基础上叠加 $K$ 组正交的细粒度异常偏移 token，既保证所有异常概念“语义依附于正常”，又迫使其各自覆盖互补的缺陷模式。\n  - 只从每张图像最可疑的 **Top-$M$ 异常 Patch** 中提取样本级异常先验 $\\Omega_x$，并通过 $\\mathcal{L}_{prior}$ 强制正常图像输出零向量，即可在不污染正常样本的前提下动态适配目标域。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（冻结 CLIP 视觉/文本主干，仅优化文本编码器附加 token、CAP 提示与轻量异常先验网络 $\\psi$）：\n1. **CAP（Sec. 3.3，Eqs. 1–2）**：\n   - $\\mathcal{P}^n = [V_1]\\dots[V_E][\\text{object}]$；\n   - $\\mathcal{P}^{a_i} = [V_1]\\dots[V_E][A_1^i]\\dots[A_{E'}^i][\\text{object}],\\ i=1\\dots K$（Fig. 3 显示 $K=10$ 最优）。\n   - 正交约束 $\\mathcal{L}_{oc}=\\sum_{i\\neq j}|\\cos(f_t(\\mathcal{P}^{a_i}), f_t(\\mathcal{P}^{a_j}))|$；最终异常原型取**简单均值** $\\mathbf{F}_a = \\frac{1}{|\\mathcal{P}^a|}\\sum f_t(\\mathcal{P}^{a_i})$（Table 5 验证简单均值优于 Best-matched 和 Weighted Prompts）。\n2. **DAP（Sec. 3.4，Eqs. 3–5）**：\n   - 先用 $\\mathbf{F}_n, \\mathbf{F}_a$ 计算 Patch 异常分 $\\mathbf{S}_x^a(i,j)$（Eq. 3），挑选 Top-$M$ 最可疑 Patch 嵌入 $\\mathbf{p}_x$（Fig. 3 显示 $M=10$ 最优）；\n   - 经异常先验网络 $\\Omega_x=\\psi(\\mathbf{p}_x)$ 逐元素加到所有异常 token 上：$\\hat{\\mathcal{P}}^{a_i}=[V_1]\\dots[V_E][A_1^i\\oplus\\Omega_x]\\dots[A_{E'}^i\\oplus\\Omega_x][\\text{object}]$（Eq. 4）；\n   - **关键防噪声约束**：$\\mathcal{L}_{prior}=\\sum_{y_x=0}\\sum_{\\omega\\in\\Omega_x}\\omega^2$（Eq. 5），逼迫正常样本的异常先验归零。\n3. **训练与推理（Sec. 3.5，Eqs. 6–11）**：像素级采用 Focal + Dice（同时监督先验前/后两套图，Eq. 7），图像级取 $s(x)=\\frac{1}{2}(s_a(x)+s_a'(x))$ 配合 Focal loss（Eqs. 8–10）；推理平均 4 张图 $\\mathcal{M}_{x'}=\\frac{1}{4}(\\mathcal{M}^a + (1-\\mathcal{M}^n) + \\hat{\\mathcal{M}}^a + (1-\\hat{\\mathcal{M}}^n))$（Eq. 11）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M041 | Compound Orthogonal Abnormality Prompt Bank（正常锚定复合正交异常提示库 CAP） | `共享正常 token V + K=10 组异常偏移 token A^i` -> `原型化细粒度异常嵌入 F_a 与 L_oc` | 将异常表达为“共享正常基底 + 正交细粒度偏离”，配合绝对余弦正交损失与平均原型化，消除单一粗提示的同质化瓶颈。 | 高（可直接替换任意 CLIP-ZSAD 方法的静态/单一提示头） | 需辅助数据集监督微调提示；Table 3 显示单加 CAP 在工业 Pixel PRO 会微跌（`84.8→83.9`），须与 `M042` 联用。 |\n| M042 | Null-Regularized Top-M Patch Abnormality Prior（正常置零正则的 Top-M 块异常先验 DAP） | `待测图 Top-M 最可疑 Patch p_x` -> `样本级异常偏移 Ω_x + L_prior` | 仅从 Top-$M$ 高分局部块经轻量 $\\psi$ 映射样本先验注入异常提示，并用 $\\mathcal{L}_{prior}$ 将正常样本先验压至零向量防噪声。 | 高（“正常样本条件偏移归零”是极佳的通用防误报正则思想，可迁移到动态条件提示/适配器） | 依赖训练阶段拥有图像级正常/异常标签以施加 `L_prior`；若测试域存在极小异常可能未被 Top-$M$ 初始图命中。 |\n\n> **用户/仓库工程备注（非 PDF 正文）**：官方代码 `https://github.com/mala-lab/FAPrompt` 提供 `test.sh` 与权重目录；用户摘录环境为单张 RTX 3090、Torch 2.4.1、torchvision 0.19.1、输入 `518×518`（建议新建 Python 3.10 环境，注意 `SciPy 1.7.3` 与 NumPy 兼容性）。**协议警告**：ELPV `83.7/92.1%` 为 MVTec 预训练后跨数据集零样本结果，不可与使用 Poly 正常参考库的 `AnomalyDINO 94.05%` 直接对比数值。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：19 个公开工业（9 个，含 **ELPV** 光伏数据集）与医学（10 个）数据集；默认在 MVTecAD 辅助训练后零样本直测其余数据集（测 MVTecAD 时改用 VisA 训练）。\n- **核心结论（Table 1 Image-level ZSAD: AUROC, AP）**：\n  - **ELPV（光伏 EL 实测）**：**`(83.7, 92.1)`**（较 AnomalyCLIP `(81.5, 91.3)` `+2.2/+0.8`，较 FiLO `(82.2, 91.2)` `+1.5/+0.9`，较 WinCLIP `(74.0, 86.0)` `+9.7/+6.1`）。\n  - 其他工业代表：MVTecAD `(91.9, 95.7)`、VisA `(84.6, 86.8)`、BTAD `(92.2, 92.5)`、DAGM `(98.8, 95.3)`、DTD-Synthetic `(96.2, 98.1)`、SDD `(98.4, 95.6)`、MPDD `(80.1, 83.9)`、AITEX `(74.1, 55.5)`（AITEX 略低于 FiLO `(78.2, 59.9)`）。\n  - 医学代表：BrainMRI `(95.8, 96.2)`、HeadCT `(94.0, 92.4)`、LAG `(76.6, 86.1)`、Br35H `(97.6, 97.1)`。\n- **像素级结果（Table 2, AUROC, PRO）**：MVTecAD `(90.6, 83.3)`、VisA `(95.9, 87.7)`、BTAD `(95.6, 75.1)`、DAGM `(98.2, 95.0)`、SDD `(98.3, 94.1)`、MPDD `(96.5, 87.9)`、ISIC `(91.1, 81.6)`、TN3K `(84.7, 54.6)`。\n- **关键消融发现（Tables 3–5 & Fig. 3）**：\n  - **模块消融（Table 3, 18 数据集均值）**：\n    - Baseline (AnomalyCLIP)：工业 I `(85.0, 83.6)` / P `(94.4, 84.8)`，医学 I `(87.7, 90.6)` / P `(83.2, 62.9)`。\n    - `+CAP`：工业 I 跃升至 `(88.1, 87.0)`（**+3.1/+3.4**），但工业 P-PRO 微跌 `84.8→83.9`；去掉 $\\mathcal{L}_{oc}$ 全面回落（工业 I `87.2/86.3`）。\n    - `+DAP`：工业 P 升至 `(94.8, 84.9)`，医学 P `(84.6, 64.8)`；去掉 $\\mathcal{L}_{prior}$ 工业 P-PRO 暴跌 **`-1.2`（`84.9→83.7`）**，证实过滤正常噪声先验至关重要。\n    - 完整 `FAPrompt`：工业 **`(88.5, 87.5) / (95.0, 85.6)`**，医学 **`(91.0, 93.0) / (85.7, 66.2)`**。\n  - **先验来源对比（Table 4）**：用全图 token `I` 的 CoCoOp 惨跌至 `(73.1, 70.1) / (85.5, 80.9)`，改用 Top-$M$ 异常块先验 `P` 才能释放全潜力。\n  - **提示聚合对比（Table 5）**：`Best-matched`（`85.1, 84.9`）与 `Weighted Prompts`（`87.7, 86.7`）均不如简单平均原型（`88.5, 87.5`），因零样本下动态权重学习易过拟合辅助集。\n  - **超参（Fig. 3）**：$K=10$ 与 $M=10$ 处达到图像/像素双峰值。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **点估计式提示缺乏分布正则与不确定性刻画**：尽管 $K=10$ 组提示覆盖多种细微异常，每组仍是确定性向量，缺少跨类别概率分布约束与采样波动信息；且文本侧平均后才与视觉对齐，缺少像 `P018` RCA 那样的跨模态精化。（*潜在补强方向：直接与 **P018（`M043` ISD-IAD Flow + `M044` RCA）** 深度融合。*）\n2. **纯零样本缺乏目标域正常参照**：对多晶硅（Poly）等特定工艺纹理，MVTec 迁移的文本先验难以分辨合法晶粒与微小暗斑（ELPV 零样本 `83.7%` 距专用正常库基线仍有明显差距）。（*潜在补强方向：不单独替代正常库检测，而是将公开权重推理分作为弱辅助先验，或仅迁移 `M041` 增强 **P016 `L_TAC`** 的文本空间表达。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P018（Bayes-PFL）**：同为 `CLIP ViT-L-14-336 @ 518px` 零样本框架！`P017` 解决了**异常提示细粒度分解与正常置零先验**，`P018` 解决了**提示空间概率流正则与 RCA 跨模态精化**，二者接口高度对齐。\n  - 与 **P016（DictAS）**：`P017` 的 `M041` 复合细粒度异常提示可直接升级 `P016` `M040` 中简陋的 WinCLIP 手工提示 `L_TAC`。\n- **与历史知识库的联想点**：\n  - **P002（LogSAD `M006`）**：若在 ELPV 上测试 `FAPrompt` 公开权重与现有正常库基线的互补性，需用验证集 Z-Score 对齐量纲。\n  - **P013（RareCLIP `M031`）**：可探索用 `M041` 细粒度异常提示替代 `RareCLIP` 文本分支（TPB）的静态提示。\n  - 主动规避已被用户拒绝的 `P010 (M024)`（AnomalyVFM 路线）与 `P007 (M016)`。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/mala-lab/FAPrompt`；关联前作 AnomalyCLIP（ICLR 2024）、InCTRL（CVPR 2024）、FiLO（ACM MM 2024）。\n"
    },
    {
      "id": "P018",
      "file": "knowledge-base/papers/P018_2026-12-30_bayes-pfl.md",
      "dateAdded": "2026-12-30",
      "title": "Bayesian Prompt Flow Learning for Zero-Shot Anomaly Detection",
      "shortTitle": "Bayes-PFL（用于零样本异常检测的贝叶斯提示流学习）",
      "authors": "Zhen Qu et al.",
      "venueYear": "CVPR 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/CVPR2025/papers/Qu_Bayesian_Prompt_Flow_Learning_for_Zero-Shot_Anomaly_Detection_CVPR_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.30/Qu_Bayesian_Prompt_Flow_Learning_for_Zero-Shot_Anomaly_Detection_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.30/Qu_Bayesian_Prompt_Flow_Learning_for_Zero-Shot_Anomaly_Detection_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Zero-Shot Anomaly Detection",
        "Bayesian Deep Learning"
      ],
      "tags": [
        "Normalizing Flow",
        "Prompt Learning",
        "Cross-Modal Attention",
        "CLIP",
        "Uncertainty"
      ],
      "tldr": "针对零样本 CLIP 提示学习单一形式难以覆盖复杂异常语义、且无约束提示空间易过拟合辅助类别的痛点 → 从贝叶斯视角用平面归一化流（Planar Flow）分别为上下文与状态词学习 **ISD（图相关）/ IAD（图无关）概率分布**并蒙特卡洛采样，配合残差跨模态注意力（RCA）对齐细粒度 Patch → 在 15 个工业/医学集刷新 ZSAD SOTA，MVTec 像素 AP 达 `48.3%`（较 AnomalyCLIP `+13.8`），且训练全程单调不退化。",
      "moduleIds": [
        "M006",
        "M007",
        "M016",
        "M024",
        "M039",
        "M041",
        "M042",
        "M043",
        "M044"
      ],
      "bodyMarkdown": "# P018 · Bayes-PFL（用于零样本异常检测的贝叶斯提示流学习）\n\n> **一句话定位（TL;DR）**：针对零样本 CLIP 提示学习单一形式难以覆盖复杂异常语义、且无约束提示空间易过拟合辅助类别的痛点 → 从贝叶斯视角用平面归一化流（Planar Flow）分别为上下文与状态词学习 **ISD（图相关）/ IAD（图无关）概率分布**并蒙特卡洛采样，配合残差跨模态注意力（RCA）对齐细粒度 Patch → 在 15 个工业/医学集刷新 ZSAD SOTA，MVTec 像素 AP 达 `48.3%`（较 AnomalyCLIP `+13.8`），且训练全程单调不退化。\n> **信息覆盖度**：`Full PDF`（已核对 CVPR 2025 正文 11 页及 Eqs. 1–14、Tables 1–4、Figs. 1–6；开源代码：https://github.com/xiaozhen228/Bayes-PFL ；注：环境版本与权重文件名备注单独归入“用户/仓库工程备注”）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 手工提示集成（WinCLIP / APRIL-GAN）依赖专家经验且词表覆盖有限。\n  - 确定性可学习提示（AnomalyCLIP / AdaCLIP）存在两大缺陷：① 单一形式难表达多变异常语义；② 提示空间缺乏分布正则，随训练轮次增加容易过拟合辅助类别并在未见类上掉点（Fig. 4 中 `AnomalyCLIP+` 与 `APRIL-GAN+` 达峰后均明显下滑）。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 提示词天然分为**上下文（context，依赖当前图像背景/域风格）**与**状态词（state，跨类别共享的正常/异常本质语义）**——因此应分别用动态的 **ISD（Image-Specific Distribution）** 与静态的 **IAD（Image-Agnostic Distribution）** 建模其概率分布，而非一视同仁。\n  - 用 **Image Ensemble**（先逐个采样对齐产图，再平均异常图，Table 4）比先平均文本嵌入更能保留多假设的完整缺陷覆盖。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（OpenAI CLIP `ViT-L-14-336`，输入 $518\\times 518$，抽取 `[6, 12, 18, 24]` 层特征）：\n1. **Two-class Prompt Banks（Sec. 3.2，Eqs. 1–2, 13）**：正负提示库各含 $B=3$ 组可学习向量，每组 $P=5$ 个上下文 token 与 $Q=5$ 个状态 token，以正交损失 $\\mathcal{L}_{ort}$ 保障库内多样性。\n2. **Prompt Distributionalization（Sec. 3.3，Eqs. 3–9）**：变分推断 + $K=10$ 层可逆平面归一化流 $h_k(\\Phi)=\\Phi+\\mathbf{u}_k\\tanh(\\mathbf{w}_k^\\top\\Phi+b_k)$（Eq. 6），在 ELBO 损失 $\\mathcal{L}_p$（Eq. 7，标准正态先验正则 + 分类 CE + 分割 Focal/Dice）下逼近复杂后验：\n   - **ISD**：以全局图像特征 $\\mathbf{x}=\\mathbf{x}_{cls}+\\mathbf{x}_{patch}$ 条件化初始高斯 $q_0$，产出动态上下文采样 $\\boldsymbol{\\varphi}_r^e$；\n   - **IAD**：以两个可学习自由向量 $\\mathbf{x}_f^n, \\mathbf{x}_f^a$ 条件化（共享流权重），产出静态状态采样 $\\boldsymbol{\\varphi}_r^n, \\boldsymbol{\\varphi}_r^a$。\n   - 蒙特卡洛采样 $R$ 次（训练 $R=1$、推理 $R=10$）逐元素加到 Prompt Bank 得 $B\\times R$ 组丰富提示（Eqs. 8–9）。\n3. **RCA 残差跨模态注意力（Sec. 3.4，Eq. 10）**：$\\mathbf{F}_{b,r}^t=\\mathbf{Z}_{b,r}^t+\\mathrm{softmax}(\\mathbf{Q}_{b,r}(\\mathbf{F}^I)^\\top/\\sqrt{C})\\mathbf{F}^I$，让动态采样的文本嵌入先从细粒度图像 Patch 吸收上下文并保留残差通道保护零样本泛化与梯度回传。\n4. **融合与打分（Sec. 3.5，Eqs. 11–12）**：跨 $L$ 层与 $B\\times R$ 组对齐图取平均得 $\\mathbf{M}$；图像分 $s=s_{\\text{text}}+\\max(\\mathbf{M})$。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M043 | ISD-IAD Planar Normalizing Flow Prompt Sampler（图相关/无关解耦平面流提示采样器） | `全局图特征 x + 自由状态向量 (x_f^n, x_f^a)` -> `R 组多样化提示嵌入与 ELBO 正则 L_p` | 用 10 层轻量可逆平面流将上下文（动态 ISD）与状态（静态 IAD）分离正则化并做 MC 采样，有效防辅助类过拟合且可提供多假设输出。 | 高（概率流分布化思想也可迁移到非提示的原型/子集采样） | 推理 $R=10$ 时 RTX 3090 实测 `388.5 ms/图`（较 $R=1$ `132.2 ms` 增约 2.9×）；**注：原文未验证采样方差可直接预测误判，用作不确定性属于待验证假设**。 |\n| M044 | Residual Cross-Modal Attention (RCA) Text-to-Patch Refiner（残差跨模态注意力对齐模块） | `动态文本嵌入 Z^t (2×C) + Patch 特征 F^I (HW×C)` -> `精化后文本嵌入 F^t (2×C)` | 以动态文本为 Query、细粒度 Patch 为 Key/Value 做单次残差交叉注意力，桥接动态采样嵌入与局部视觉特征。 | 高（极轻量单层交叉注意力，可无缝插入任意双塔 VLM 异常检测器） | Table 2 移除后 P-AUROC 跌 `2.1`、P-AP 跌 `2.2`；仅增加极小矩阵运算开销。 |\n\n> **用户/仓库工程备注（非 PDF 正文）**：开源代码 `https://github.com/xiaozhen228/Bayes-PFL` 提供 `train_visa.pth`、`train_mvtec.pth` 与 `test.sh`；用户摘录环境 Python 3.9、Torch 1.13.1、CUDA 11.7，单张 RTX 3090 运行（原文报告时间未报告峰值显存）。**重要提醒**：“用不同提示/采样的分数波动衡量不确定性”是后续研究假设，PDF 原文仅展示了多采样**均值集成**提升精度与稳定性，**并未直接证明波动一定预测误判**。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：7 个工业数据集 + 8 个医学数据集，VisA 辅助训练后直测其余 14 个（测 VisA 时用 MVTec-AD 训练），20 epochs、Adam `lr=1e-4`、`bs=32`、5 个随机种子均值，单张 RTX 3090。\n- **核心结论（Table 1, `ViT-L-14-336 @ 518²`, Image AUROC/F1/AP | Pixel AUROC/PRO/AP）**：\n  - MVTec-AD：**`(92.3, 93.1, 96.7) | (91.8, 87.4, 48.3)`**（像素 AP 较 AnomalyCLIP `34.5` 暴涨 **`+13.8`**）；\n  - VisA：`(87.0, 84.1, 89.2) | (95.6, 88.9, 29.8)`；\n  - KSDD2：`(97.3, 92.3, 97.9) | (99.6, 97.6, 73.7)`；RSDD：`(94.1, 89.6, 92.3) | (99.6, 98.0, 39.1)`；DAGM：`(97.7, 95.7, 97.0) | (99.3, 98.0, 43.1)`；BTAD：`(93.2, 91.9, 96.5) | (93.9, 76.6, 47.1)`；DTD-Synthetic：`(95.1, 95.1, 98.4) | (97.8, 94.3, 69.9)`。\n  - 医学迁移突出：ISIC `(92.2, 87.6, 84.6)`（较次优 `+3.8 / +9.5 / +10.2`）。\n- **关键消融发现（Tables 2–4 & Figs. 4–5）**：\n  - **组件消融（Table 2, MVTec-AD）**：`w/o ISD` I-AUROC **`-3.2`**（`92.3→89.1`）/ P-AUROC `-3.5`（**单项最大跌幅**），`w/o IAD` `-2.0 / -2.3`，`w/o ISD,IAD` `-3.7 / -4.7`，`w/o RCA` `-0.5 / -2.1`（P-AP `-2.2`），`w/o L_ort` `-1.1 / -1.6`；图像分类双分支 `s_text`/`s_img` 与 `x_cls`/`x_patch` 缺一均掉点。\n  - **ISD-IAD 解耦验证（Fig. 5）**：在全部 6 个工业集上，`ISD-IAD` 相对 `ISD-ISD` 与 `IAD-IAD` 均保持全面正增益（I-AP/P-AP 最高 `+1.9%`）。\n  - **训练稳定性（Fig. 4）**：随 epoch 1→20，`Bayes-PFL` P-AP 单调稳步爬升至 `48.3%`，而 `AnomalyCLIP+`（峰值 `44.6%`）与 `APRIL-GAN+`（峰值 `41.9%`）均出现先升后降的过拟合退化。\n  - **采样次数 $R$ 与耗时权衡（Table 3, RTX 3090, 50 图均值）**：`R=1`（`89.5±1.1 | 45.4±0.6 | 132.2 ms`）→ `R=5`（`91.1±0.8 | 254.2 ms`）→ **`R=10`（`92.7±0.4 | 48.3±0.4 | 388.5 ms`）** → `R=20`（`92.9±0.2 | 48.9±0.1 | 726.1 ms`）。\n  - **集成模式（Table 4）**：Image Ensemble `92.3/96.7 | 91.8/48.3`（`443.4 ms`）优于 Text Ensemble `92.0/96.3 | 91.1/47.6`（`436.6 ms`）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **未利用测试图自身的异常局部先验，且状态提示仍为粗粒度**：`IAD` 仅条件化于与图无关的自由向量 $\\mathbf{x}_f^a$，未像 `P017` 那样结合待测图 Top-$M$ 最可疑 Patch 提取动态细粒度异常先验。（*潜在补强方向：与 **P017（`M041` CAP + `M042` DAP）** 深度融合。*）\n2. **仅输出均值异常图，丢弃了 $R$ 次采样的方差/分布信息，且推理耗时偏高（388.5–443.4 ms/图）**：`R=10` 次采样的分图分布天然蕴含认识不确定性信号，但原文未做误差校准或主动决策验证。（*潜在补强方向：利用采样离散度触发 **MVTec AD 2** 离线补拍或级联高精度分支，避免每张图都跑满高代价流程。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P017（FAPrompt）**：同构 `CLIP ViT-L-14-336 @ 518px`，可把 `P017` 的正常锚定复合提示 `M041` 作为 Bayes-PFL 提示库骨架，把 `L_prior` 净化后的 `Ω_x` 注入异常状态流。\n  - 与 **P016（DictAS）**：将 Bayes-PFL 的“多假设分布采样”思想迁移至冻结 DINOv2 特征空间的**多子集稀疏字典重建**（零训练），并验证采样波动能否预测误判。\n- **与历史知识库的联想点**：\n  - **P003（ZeroCo `M007`）** & **P002（LogSAD `M006`）**：在主动多光照补拍（MVTec AD 2）场景中，可用 `M043` 采样离散度 + `M039` 活跃支持熵触发补拍，再用 `M007` Pre-Softmax 跨光照互惠检验区分真实缺陷与镜面高光。\n  - 主动规避已被用户拒绝的 `P007 (M016)` 与 `P010 (M024)`。\n- **值得关注的相关工作 / 代码仓库**：官方代码 `https://github.com/xiaozhen228/Bayes-PFL`；关联前作 VCP-CLIP（ECCV 2024）、AnomalyCLIP（ICLR 2024）、Planar Normalizing Flows（ICML 2015）。\n"
    },
    {
      "id": "P019",
      "file": "knowledge-base/papers/P019_2026-12-31_hetmm.md",
      "dateAdded": "2026-12-31",
      "title": "Hard-normal Example-aware Template Mutual Matching for Industrial Anomaly Detection",
      "shortTitle": "HETMM（困难正常样本感知的模板双向互匹配）",
      "authors": "Zixuan Chen et al.",
      "venueYear": "IJCV 2024 (arXiv:2303.16191v5)",
      "sourceUrl": "https://arxiv.org/abs/2303.16191",
      "pdfPath": "pdfs/2026.12.31/Chen_HETMM_Hard-normal_Example-aware_Template_Mutual_Matching_IJCV_2024_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.31/Chen_HETMM_Hard-normal_Example-aware_Template_Mutual_Matching_IJCV_2024_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Industrial Inspection",
        "Logical Anomaly Detection"
      ],
      "tags": [
        "Hard-Normal Examples",
        "Mutual Matching",
        "Template Compression",
        "OPTICS",
        "Training-Free"
      ],
      "tldr": "针对模板匹配决策边界被海量“简单正常样本”主导、导致位于分布边缘的“困难正常样本”频繁误报且缺失关键部件的逻辑异常易漏检的痛点 → 提出免训练且可热更新的 **ATMM（局部 Patch 搜索空间内的双向像素原型互匹配）** 与 **PTS（OPTICS 聚类中心 + 最远困难正常原型压缩）** → MVTec AD 全量达 `99.8 / 99.0 / 96.4%`（I-AUC / P-AUC / PRO），PTS 压缩至 60 张后仍达 `99.5 / 98.7 / 95.8%` 且推理提速超 5× 至 **`26.1 FPS`**。",
      "moduleIds": [
        "M016",
        "M018",
        "M024",
        "M029",
        "M039",
        "M045",
        "M046",
        "M047",
        "M048"
      ],
      "bodyMarkdown": "# P019 · HETMM（困难正常样本感知的模板双向互匹配）\n\n> **一句话定位（TL;DR）**：针对模板匹配决策边界被海量“简单正常样本”主导、导致位于分布边缘的“困难正常样本”频繁误报且缺失关键部件的逻辑异常易漏检的痛点 → 提出免训练且可热更新的 **ATMM（局部 Patch 搜索空间内的双向像素原型互匹配）** 与 **PTS（OPTICS 聚类中心 + 最远困难正常原型压缩）** → MVTec AD 全量达 `99.8 / 99.0 / 96.4%`（I-AUC / P-AUC / PRO），PTS 压缩至 60 张后仍达 `99.5 / 98.7 / 95.8%` 且推理提速超 5× 至 **`26.1 FPS`**。\n> **信息覆盖度**：`Full PDF`（已核对 arXiv:2303.16191v5 正文 23 页及 Algorithm 1、Eqs. 1–12、Tables 1–14、Figs. 1–11；联网核实官方仓库：https://github.com/NarcissusEx/HETMM ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 工业正常样本可分为密集分布的**简单正常（easy-normal）**与稀疏散落在边界的**困难正常（hard-normal）**；传统 K-Means / 随机采样 / PatchCore 均被简单正常主导，把困难正常误判为异常。\n  - 像素级一对一模板匹配受轻微仿射偏移影响大；Patch 级整体匹配虽抗偏移，但异常细节易被领域内大量简单正常特征稀释。\n  - 单向匹配（查询 → 模板）无法发现“关键部件缺失”等逻辑异常。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 在**局部 $n\\times m$ Patch 搜索窗**内执行**逐像素原型互匹配（Q→T 前向检测非法结构，T→Q 反向检测缺失部件）**，兼顾抗仿射偏移、保留微细异常响应和逻辑异常检出。\n  - 压缩模板库不仅要保留密度中心（easy-normal），还必须显式保留**最远边界原型（hard-normal）**以维持原决策边界。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（默认冻结 `WResNet101`，输入 $256\\times 256$，抽取层次 `1+2+3` 并分别配搜索窗 `9×9, 7×7, 5×5`；Quadro 8000 RTX，无需训练/无数据增广）：\n1. **ATMM（Sec. 3.2，Eqs. 3–6）**：\n   - **Forward ATM（Eq. 4）**：查询点 $(x,y)$ 在模板邻域 $\\mathcal{P}_{x,y}^{\\mathcal{T}^{(j)}}$ 内搜索最近余弦原型，检出结构异常与轻微仿射偏移；\n   - **Backward ATM（Eq. 5）**：模板位置 $(x,y)$ 的原型反向在查询邻域 $\\mathcal{P}_{x,y}^{\\mathcal{Q}^{(j)}}$ 内搜索最近点，检出缺失关键部件的逻辑异常；\n   - 加权融合 $S^{(j)}=\\alpha\\overrightarrow{S}^{(j)}+(1-\\alpha)\\overleftarrow{S}^{(j)}$（Eq. 6），多层上采样求和后高斯模糊（$\\sigma=6.8$）取全局最大值作图像分（Eqs. 10–11）。\n2. **PTS（Sec. 3.3，Algorithm 1，Eqs. 7–9）**：\n   - **Step I（Easy-normal）**：逐像素坐标对 $N$ 张正常模板运行 **OPTICS** 密度聚类，取各高密度簇的余弦中心 $t_i$（Eq. 7；若无簇则取全局中心 Eq. 8）；\n   - **Step II（Hard-normal）**：循环贪心挑选到当前小库**余弦距离总和最大**的样本 $t_h$（Eq. 9），直到达到预算 $K$（默认 60 sheets）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M045 | Affine-Invariant Bidirectional Template Mutual Matching（仿射不变双向模板互匹配 ATMM） | `多层查询特征 Q^(j) + 模板库 T^(j) + 邻域窗 n×m` -> `前向/反向及融合异常图 S^(j)` | 在局部 Patch 窗内做 `Q→T`（结构/仿射）与 `T→Q`（缺件/逻辑）逐点双向最小余弦距离融合（Eqs. 4–6）。 | 高（免训练、支持新正常样本直接热更新入库） | **Table 12 关键边界**：CNN/Swin 表现极佳，但原生 **ViT 特征下 PRO 骤降**（`88.7%` vs `WResNet101 96.4%`），迁移 ViT 须配高清上采样或稀疏匹配。 |\n| M046 | OPTICS + Farthest Hard-Normal Prototype Compression（OPTICS 密度中心 + 困难正常边界压缩 PTS） | `逐位置原始正常模板集 T^(j)* + 预算 K` -> `K 张紧致代表模板 T^(j)K` | 先用 OPTICS 保留高密度简单正常中心，再用最大总余弦距离贪心补齐边界困难正常原型（Eqs. 7–9），压缩库体积仍保决策边界。 | 高（离线一次压缩，推理零额外参数且提速 5.5×） | **强假设模板库 100% 干净**：若混入异常污染，Step II 的“最远贪心”会精准选中噪声缺陷污染记忆库！须与 **P020 `M047`** / **P012 `M029`** 抗噪前置联用。 |\n\n> **工程/来源备注**：官方代码 `https://github.com/NarcissusEx/HETMM`（联网核实）；原文硬件为 Quadro 8000 RTX，`60 sheets` 推理 `26.1 FPS`（全量 `4.7 FPS`）。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **MVTec AD（Tables 2–4 & 14，I-AUC / P-AUC / PRO）**：\n  - `HETMM (ALL)`：**`99.8 / 99.0 / 96.4%`**（`4.7 FPS`）；\n  - `HETMM (60 sheets, PTS)`：**`99.5 / 98.7 / 95.8%`**（**`26.1 FPS`**）；`10 sheets` 仍达 `97.1 / 98.2 / 94.8%`（`31.7 FPS`）。\n- **其他 5 个基准（Tables 5–9）**：\n  - VisA：`98.1 / 99.1%`（I/P-AUC）；MTD：`99.5%`（I-AUC，抗光照变化）；mSTC 视频：`93.2%`（P-AUC）；\n  - **MVTec SL**：结构 **`99.8%`** / 逻辑 **`99.8%`**（Avg **`99.8%`**，全面领先）；\n  - **MVTec LOCO**：结构 `92.9%` / 逻辑 `83.2%`（Avg **`88.1%`**，仅次于训练型 EffiAD `90.0%`，超 PatchCore `80.3%` 达 `+7.8`）。\n- **关键消融发现（Tables 10–13）**：\n  - **双向互补（Table 11, MVTec LOCO）**：`F-ATM` 擅长结构（`93.4 / 78.8`）、`B-ATM` 擅长逻辑（`81.8 / 84.0`），融合 `ATMM` 达 **`92.9 / 83.2`（Avg `88.1`）**。\n  - **压缩策略（Table 10, 60 sheets）**：`IR` `98.3/97.9/93.9`、`PC_K` `98.7/98.0/94.7`、`PC_O` `98.9/98.1/94.5`、`PTS_K` `99.3/98.7/95.7`、**`PTS_O` `99.5/98.7/95.8`**（证实困难正常边界原型不可或缺）。\n  - **骨干敏感性（Table 12）**：`ResNet18` 仅轻量级即达 `99.3/97.9/95.1`，`WResNet101` 达 **`99.8/99.0/96.4`**；但 **`ViT-B/16`（`97.0/97.3/88.7`）与 `ViT-L/16`（`96.9/96.6/89.0`）PRO 明显滑坡**。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **PTS 极度惧怕脏模板库（与 P020 直面冲突）**：只要正常库中混入少量缺陷，PTS 的最远点贪心会优先把缺陷纳入记忆库致严重漏检。（*潜在补强方向：前置接入 **P020 `M047`/`M048`** 区分长尾正常与头类噪声，或结合 **P012 `M029`** IQR 软置信度净化。*）\n2. **原生 ViT 特征上 PRO 偏低且假定样本空间大致对齐**：`256²` 下 ViT 粗网格导致低 FPR 定位边界模糊。（*潜在补强方向：引入 **P008 `M018`** JAFAR 0.7M 高清上采样器修复 ViT 空间锐度，并以 **P016 `M039`** 稀疏组合增强纹理泛化。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P020（TailedCore）**：绝佳的“脏库抗噪保护 + 类内困难正常压缩”互补——`P020` 先把混合库安全拆分为“干净头类 + 长尾类”，`P019 M046` 再对干净分区做边界保持压缩与热更新。\n  - 与 **P021（ReMP-AD）**：两者都在做检索匹配抗干扰；`P019` 聚焦**空间局部窗双向互匹配**，`P021` 聚焦**参考图像级 `[CLS]` 置信平衡（CTB）**。\n- **与历史知识库的联想点**：\n  - **P008（JAFAR `M018`）** + **P016（DictAS `M039`）**：修复 `P019` Table 12 的 ViT PRO 短板，构建纯免训练结构+逻辑统一检测器。\n  - **P012（CoMet `M029`）**：为 PTS 压缩提供软置信度预过滤。\n  - 主动规避已被用户拒绝的 `P007 (M016)` 与 `P010 (M024)`。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/NarcissusEx/HETMM`；关联 PNI（ICCV 2023）、PatchCore（CVPR 2022）、OPTICS（SIGMOD 1999）。\n"
    },
    {
      "id": "P020",
      "file": "knowledge-base/papers/P020_2026-12-31_tailedcore.md",
      "dateAdded": "2026-12-31",
      "title": "TailedCore: Few-Shot Sampling for Unsupervised Long-Tail Noisy Anomaly Detection",
      "shortTitle": "TailedCore（面向无监督长尾噪声异常检测的少样本保护采样）",
      "authors": "Yoon Gyo Jung et al.",
      "venueYear": "CVPR 2025",
      "sourceUrl": "https://github.com/jungyg/TailedCore",
      "pdfPath": "pdfs/2026.12.31/Jung_TailedCore_Few-Shot_Sampling_for_Unsupervised_Long-Tail_Noisy_Anomaly_Detection_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.31/Jung_TailedCore_Few-Shot_Sampling_for_Unsupervised_Long-Tail_Noisy_Anomaly_Detection_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Noisy-Label AD",
        "Long-Tail Learning"
      ],
      "tags": [
        "Tail-vs-Noise Dilemma",
        "Coreset Sampling",
        "Outlier Detection",
        "Memory Bank",
        "CVPR 2025"
      ],
      "tldr": "针对真实工业训练集同时存在“类别长尾不均衡 + 像素级异常污染”且类别标签未知时，抗噪方法误删长尾类、贪心采样误留缺陷噪声的 **“尾部-噪声困境（tail-versus-noise dilemma）”** → 提出用全局嵌入反射对称性估计样本类规模的 **TailSampler**，单独无损收集长尾样本并合入去噪后的头部核心集 → 在 10% 噪声污染 + Pareto/`K=4`/`K=1` 长尾 MVTecAD 上 I-AUC 达 **`96.12 / 95.71 / 94.43%`**，较 SoftPatch 暴涨 **`+8.41 ~ +19.03`**。",
      "moduleIds": [
        "M016",
        "M024",
        "M029",
        "M030",
        "M031",
        "M045",
        "M046",
        "M047",
        "M048",
        "M049"
      ],
      "bodyMarkdown": "# P020 · TailedCore（面向无监督长尾噪声异常检测的少样本保护采样）\n\n> **一句话定位（TL;DR）**：针对真实工业训练集同时存在“类别长尾不均衡 + 像素级异常污染”且类别标签未知时，抗噪方法误删长尾类、贪心采样误留缺陷噪声的 **“尾部-噪声困境（tail-versus-noise dilemma）”** → 提出用全局嵌入反射对称性估计样本类规模的 **TailSampler**，单独无损收集长尾样本并合入去噪后的头部核心集 → 在 10% 噪声污染 + Pareto/`K=4`/`K=1` 长尾 MVTecAD 上 I-AUC 达 **`96.12 / 95.71 / 94.43%`**，较 SoftPatch 暴涨 **`+8.41 ~ +19.03`**。\n> **信息覆盖度**：`Full PDF`（已核对 CVPR 2025 正文 10 页及 Eqs. 1–12、Tables 1–6、Figs. 1–5；开源代码：https://github.com/jungyg/TailedCore ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有“噪声异常检测”（如 SoftPatch、InReaCh）按统计出现频率剔除离群 Patch，但**长尾类（few-shot）Patch 在频率上与异常噪声完全等价**，导致降噪时把整个长尾正常类删空（Fig. 2 left）。\n  - 反之，贪心核心集采样（PatchCore）优先保留最与众不同的特征，虽然保住了长尾类，却同样把头部类里的缺陷噪声大量采入记忆库（Fig. 2 right），导致头类严重漏检。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **解耦全局类属性与局部像素缺陷**：使用对局部像素缺陷不敏感的**全局平均池化嵌入（GAP embedding $e_i$）**区分“整类罕见”与“局部瑕疵”；只要把长尾类样本单独无损提取出来，就能与经降噪的头部类记忆库安全并集（Eq. 5）。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（默认提取 `WideResNet-50` 全局平均池化向量 $e_i$ 做类规模预测，Patch 特征建库）：\n1. **TailSampler · 自适应角度与类规模预测器（Sec. 5.1.1，Eqs. 6–7）**：\n   - 计算 $e_i$ 到全集的最大夹角 $m_i=\\max_{e\\in Z}\\measuredangle(e_i,e)$，取半角区域 $H_i=\\{e:\\measuredangle(e_i,e)\\le m_i/2\\}$ 的 $p=85\\%$ 分位作为自适应邻域半径 $\\alpha_i$（Eq. 6）；\n   - 取**邻域内所有邻居的邻域大小的众数（mode）**作为鲁棒类规模估计 $\\kappa_i = \\mathrm{mode}_{e\\in N_{\\alpha_i}(e_i)}(|N_{\\alpha(e)}(e)|)$（Eq. 7）。\n2. **Elbow 长尾截断（Sec. 5.1.2，Eqs. 8–11）**：\n   - 将 $\\kappa_{(i)}$ 升序排列后递推估计各类大小 $\\eta_y$（Eq. 8），用肘部法（最大正交距离 Eqs. 9–10）自动锁定长尾最大规模 $K_{\\max}$，收集全部 $\\kappa_i\\le K_{\\max}$ 的 Patch 形成 $\\mathcal{S}_{tail}(P)$（Eq. 11）。\n3. **TailedCore 双路径记忆库（Sec. 5.2，Eq. 5）**：\n   - $M_{\\text{TailedCore}} = \\mathcal{S}_{core}(\\mathcal{S}_{clean}(P)) \\cup \\mathcal{S}_{core}(\\mathcal{S}_{tail}(P))$，其中 $\\mathcal{S}_{clean}$ 复用 SoftPatch LOF（剔除前 15% 离群 Patch）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M047 | Reflective-Symmetry Class Cardinality Predictor & Elbow Tail Sampler（反射对称类规模预测与肘部长尾采样器 TailSampler） | `无标签训练图全局嵌入 {e_i}` -> `每样本估计类规模 κ_i 与长尾样本集 S_tail` | 半角 $p=85\\%$ 自适应半径 + 邻域的邻域众数估计 $\\kappa_i$（Eqs. 6–7），经 Elbow 截断无监督挑出罕见正常类/批次样本。 | 高（零训练、纯几何计算；**可直接迁移至多晶罕见晶粒批次识别或参数化抗噪训练加权**） | 强依赖全局嵌入对类/风格的可分性（Sec. 7）；极端伪装缺陷若主导全局向量仍可能被误当长尾样本。 |\n| M048 | Noise-Denoised Head + Protected Tail Dual-Path Coreset Bank（去噪头类 + 保护尾类双路径记忆库） | `全量 Patch 特征 P + 长尾子集 S_tail` -> `抗噪且均衡记忆库 M_TailedCore` | 对高频头类执行 LOF 离群清洗，同时绕过清洗保护 `S_tail` 独立核心集并取并集（Eq. 5），破解“降噪即杀尾”悖论。 | 高（可作为任意记忆库/压缩器前置净化层，例如衔接 **P019 `M046`** PTS） | 假设罕见长尾类本身以正常样本为主；噪声率极高时仍可能有少量头类重度缺陷混入 `S_tail`。 |\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **长尾噪声设定（Sec. 6.1）**：在 MVTecAD 与 VisA 上构造 `Pareto (shape=0.6)`、`step (K=4)`、`step (K=1)` 三类长尾分布，并按 SoftPatch overlap 协议混入 **10% 异常污染**（5 种子均值）。\n- **主结果（Tables 1–4，Pareto / `K=4` / `K=1` 总体 `all`）**：\n  - **MVTecAD I-AUC**：**`96.12 / 95.71 / 94.43%`**（SoftPatch `87.71 / 79.64 / 75.40`，PatchCore `89.18 / 83.83 / 80.01`，AnomalyCLIP `91.48`）；\n  - **MVTecAD P-AUC**：**`95.29 / 94.74 / 93.99%`**；\n  - **VisA I-AUC**：**`90.85 / 89.64 / 87.61%`**（SoftPatch `86.56 / 74.81 / 69.92`）；\n  - **VisA P-AUC**：**`97.48 / 96.89 / 96.65%`**。\n- **关键消融发现（Tables 5–6 & Figs. 4–5）**：\n  - **TailSampler 对比 9 种经典聚类/离群检测器（Table 5, 60 种子）**：联合误采率（漏尾+误含异常）仅 **`5.10±5.07%`**（漏尾 **`0.12±0.65%`**）、AUROC **`99.78±0.30%`**、类规模误差 **`0.19±0.05`**（全面碾压 Isolation Forest `18.15%`、KDE `29.81%`、DBSCAN `35.36%`、LOF `89.58%`）。\n  - **内部消融（Table 5）**：`p=85%` 最优（`p=100%` 误采升至 `8.48%`、`p=50%` `7.37%`）；众数投票 `mode` 优于 `top-1`（`14.47%`）与 `average`（`6.48%`）。\n  - **FSA 保护消融（Table 6, MVTecAD）**：移除 FSA 后，`step K=4` 尾类 I-AUC 从 `93.54%` 暴跌至 **`60.01%`**（P-AUC `94.19→68.99%`）；但同时可见轻微的头类权衡（`97.60→95.78%`），源于少数严重异常被弱嵌入误入尾类。\n  - **噪声比例鲁棒性（Fig. 4）**：噪声从 `0% → 40%` 全区间持续领跑 PatchCore 与 SoftPatch。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **受限于全局编码器的类别/缺陷解耦能力（Sec. 7）**：若某大面积缺陷改变整图全局外观，导致全局嵌入远离同类正常图，TailSampler 可能误将其当成 1-shot 长尾样本保入库中。（*潜在补强方向：结合 **P021 `M049` CTB** 与 **P012 `M029`** 对 `S_tail` 做二次置信审核，或仅将 $\\kappa_i$ 作为软保护下界而非硬豁免。*）\n2. **仅验证了非参数记忆库，未迁移至参数化抗噪训练**：如 **P012（CoMet）** 的 IQR 软降权同样会误杀罕见正常批次。（*潜在补强方向：把 `M047` 的 $\\kappa_i$ 注入 `P012 M029`，实现**分桶 IQR 阈值 + 尾类权重下界**。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P019（HETMM）**：**P020** 解决**跨类长尾与脏库清洗**，**P019** 解决**类内困难正常压缩（`M046`）与逻辑异常互匹配（`M045`）**，组合形成完整工业抗噪+长尾+热更新记忆库。\n  - 与 **P021（ReMP-AD）**：在构建好 `TailedCore` 记忆库后，测试期可用 `M049` 替代简单 1-NN 距离打分。\n- **与历史知识库的联想点**：\n  - **P012（CoMet `M029`/`M030`）**：将非参数类规模估计 $\\kappa_i$ 反哺参数化置信元学习，根治“降噪即杀尾/杀罕见正常晶粒”。\n  - **P013（RareCLIP `M031`）**：`P013` 此前在笔记中警告“全局固定 Top-X% 支持度会误伤罕见正常晶粒批次”，`M047` 恰好给出无监督识别罕见正常批次的数学工具！\n  - 主动规避已被用户拒绝的 `P007 (M016)` 与 `P010 (M024)`。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/jungyg/TailedCore`；关联 SoftPatch（NeurIPS 2022）、InReaCh（ICCV 2023）。\n"
    },
    {
      "id": "P021",
      "file": "knowledge-base/papers/P021_2026-12-31_remp-ad.md",
      "dateAdded": "2026-12-31",
      "title": "ReMP-AD: Retrieval-enhanced Multi-modal Prompt Fusion for Few-Shot Industrial Visual Anomaly Detection",
      "shortTitle": "ReMP-AD（检索增强的多模态提示融合少样本异常检测）",
      "authors": "Hongchi Ma et al.",
      "venueYear": "ICCV 2025",
      "sourceUrl": "https://openaccess.thecvf.com/content/ICCV2025/papers/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf",
      "pdfPath": "pdfs/2026.12.31/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2026.12.31/Ma_ReMP-AD_Retrieval-enhanced_Multi-modal_Prompt_Fusion_for_Few-Shot_Industrial_Visual_Anomaly_ICCV_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Anomaly Detection",
        "Few-Shot Anomaly Detection",
        "Vision-Language Models"
      ],
      "tags": [
        "Prototype Retrieval",
        "Class Token Balancing",
        "Visual Prompt Gating",
        "CLIP",
        "ICCV 2025"
      ],
      "tldr": "针对少样本异常检测将所有正常参考图“等权对待”、忽略类内背景/光照/摆放差异，且仅在图像级粗糙融合视觉与语言先验的痛点 → 提出免训练 **ICTR（`[CLS]` 置信平衡 CTB + 全局原型检索 GPR）** 与轻量 **VLPF（图内视觉显著先验加权门控编码器 + 连通区域池化）** → 4-shot MVTec-AD 达 `96.8 / 96.6 / 61.1%`、VisA 达 `94.1 / 97.8 / 48.2%`（I-AUC / P-AUC / P-F1），PCB-Bank 4-shot P-F1 超 APRIL-GAN `+12.0`。",
      "moduleIds": [
        "M006",
        "M016",
        "M024",
        "M031",
        "M036",
        "M038",
        "M039",
        "M041",
        "M045",
        "M049",
        "M050"
      ],
      "bodyMarkdown": "# P021 · ReMP-AD（检索增强的多模态提示融合少样本异常检测）\n\n> **一句话定位（TL;DR）**：针对少样本异常检测将所有正常参考图“等权对待”、忽略类内背景/光照/摆放差异，且仅在图像级粗糙融合视觉与语言先验的痛点 → 提出免训练 **ICTR（`[CLS]` 置信平衡 CTB + 全局原型检索 GPR）** 与轻量 **VLPF（图内视觉显著先验加权门控编码器 + 连通区域池化）** → 4-shot MVTec-AD 达 `96.8 / 96.6 / 61.1%`、VisA 达 `94.1 / 97.8 / 48.2%`（I-AUC / P-AUC / P-F1），PCB-Bank 4-shot P-F1 超 APRIL-GAN `+12.0`。\n> **信息覆盖度**：`Full PDF`（已核对 ICCV 2025 正文 10 页及 Algorithm 1、Eqs. 1–16、Tables 1–6、Figs. 1–4；官方仓库：https://github.com/cshcma/ReMP-AD.git ）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有少样本记忆库方法（WinCLIP+ / APRIL-GAN）无差别合并所有 $K$ 张参考图像；当参考图中某几张与待测图在姿态、光照或背景噪声上差异很大时，会显著污染最近邻匹配并产生弥散热力图（Fig. 1）。\n  - 既有 VLM 异常检测方法主要将视觉先验与语言先验停留在图像级或最终图级相加，缺少中间层视觉注意力聚焦与从 Patch 到连通区域的语境拓展。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **参考图应按相关性与代表性差异化赋权**：既看参考图与待测图的 `[CLS]` 相似度 $W_{cls}^i$，也减去参考图之间的最小相似度偏置 $W_{ref}^i$ 以抑制离群/噪声参考。\n  - **视觉显著性先验可直接软门控 ViT 中间特征**：图内孤立（与 Top-$m_k$ 邻居平均相似度低）的 Patch 更可能为异常，用温和权重（`1.2 / 0.8`）放大可疑区特征即可提升局部表征锐度。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（CLIP `ViT-L-14-336 @ 518×518`，层 `[6, 12, 18, 24]`，单张 **RTX 4060 Ti**，仅训练轻量 MLP，Adam `lr=1e-3`, `bs=8`, 3 epochs MVTec / 15 epochs VisA）：\n1. **ICTR = CTB + GPR（Sec. 3.3，Algorithm 1，Eqs. 2–6，完全免训练）**：\n   - **CTB**：计算待测图与各参考图 `[CLS]` 相似度 $W_{cls}^i=\\langle F_{cls}, B_{cls}^i\\rangle$ 及各参考图对其他参考的最小余弦 $W_{ref}^i$，得图像级权重 $\\hat{W}_{cls}^i=\\|1+W_{cls}^i-W_{ref}^i\\|_2^2$；\n   - **GPR**：结合 Patch 相似度矩阵 $W_{patch}$ 与 $\\hat{W}_{cls}$ 得层级权重 $W_{pro}$，经硬阈值 $\\lambda$ 过滤稀疏化（`0.64` MVTec / `0.72` VisA，Eq. 4）后加权融合出原型 $F_{pro}$（Eq. 5），输出**双残差打分** $M_{mem}^i = (1-\\langle F_{patch}^i, F_{pro}^i\\rangle) + (1-\\max_j\\langle F_{patch}^i, B_{patch}^j\\rangle)$（Eq. 6）。\n2. **VLPF（Sec. 3.4，Eqs. 7–14）**：\n   - 免训练计算图内 **VPK 显著性分** $S_{vpk}^i = 1 - \\frac{1}{m_k}\\sum\\mathrm{Top}_{m_k}\\langle F_{patch}^i, F_{patch}^j\\rangle$（$m_k=100$，Eq. 7），阈值 $m_\\lambda=0.5$ 生成软权重掩膜（$w_1=1.2, w_2=0.8$）逐元素乘入编码器 `[12, 18, 24]` 层；\n   - 取视觉与语言二值掩膜交集 $M_{vlpf}=M_{vpk}\\cap M_{lpk}$ 做连通域池化，以 $m_\\alpha=0.2$ 混回 Patch 特征产图。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M049 | Class-Token Balanced Global Prototype Retrieval（类 Token 置信平衡全局原型检索 ICTR = CTB + GPR） | `查询 ([CLS], Patch) + 参考库 ([CLS], Patch)` -> `平衡权重 Ŵ_cls、原型 F_pro 与双残差异常分` | 以 $\\|1+W_{cls}^i-W_{ref}^i\\|_2^2$ 给对齐参考图加权（免训练），再以阈值 $\\lambda$ 稀疏融合原型并结合 1-NN 双残差打分（Eq. 6）。 | 高（**完全免训练、可直接接入现有 DINOv2-S/14 `[CLS]`+Patch 缓存**） | 硬阈值 $\\lambda$ 跨数据集敏感（`0.64` vs `0.72`），**建议替换为 P016 `M039` 零阈值 Sparsemax 自适应稀疏权重**。 |\n| M050 | Intra-Image VPK Feature-Gated Encoder + Connected-Region Pooling（图内视觉先验软门控与连通域池化 VLPF） | `图内 Patch 特征 F_patch + 中间层激活` -> `重加权编码特征与区域精化特征 F'_region` | 用 Top-$m_k$ 自相似补值定位可疑区并以 `1.2/0.8` 温和门控 ViT 中间层（免训练 `VLPF*`），再与文本掩膜交集连通域池化。 | 高（Table 3 证实仅加免训练 `VLPF*` 即可插拔提升 MuSc P-F1 `+0.8%`） | **反相妙用**：在 `P015` 单图原型提取中可将 `VPK` 取反用于**屏蔽高可疑异常 Patch 防止污染正常 INP 原型**。 |\n\n> **协议备注（PDF Sec. 4.1.1）**：遵循 APRIL-GAN 设定，在 VisA 测试集上训练 MLP 以评估 MVTec-AD，并在 MVTec-AD 测试集上训练 MLP 以评估 VisA / PCB-Bank（实验设备为单张 **RTX 4060 Ti**，对单卡极其友好）。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **Table 1（1/2/4-shot 主结果，I-AUC / I-F1 / P-AUC / P-F1 / PRO）**：\n  - MVTec-AD 4-shot：**`96.8±0.2 / 95.5±0.1 / 96.6±0.1 / 61.1±0.6 / 92.8±0.2`**；\n  - VisA 4-shot：**`94.1±0.2 / 89.7±0.6 / 97.8±0.0 / 48.2±1.0 / 92.9±0.1`**（I-AUC 超 PromptAD `+5.0`）；\n- **Table 2（PCB-Bank 真实电路板 4-shot）**：I `86.9 / 84.1` | P **`95.4 / 38.8 / 85.4`**（P-F1 超 APRIL-GAN `26.8` 达 **`+12.0`**）。\n- **即插即用验证（Tables 3 & 6）**：\n  - **接入 MuSc（Table 3）**：仅加免训练 `VLPF*` 即令 MVTec P-F1 `62.2→63.0`（`+0.8`）；`LP + VLPF` 令 MVTec `62.2→63.4`、VisA **`49.0→52.7`**（`+3.7`）。\n  - **接入 PromptAD（Table 6）**：`+ICTR` 在 MVTec / VisA 的 1/2/4-shot 全面提升 P-F1 与 I-AUC（如 MVTec 4-shot P-F1 `55.9→56.6`、VisA 4-shot `36.5→37.4`）。\n- **关键消融发现（Tables 4–5 & Fig. 4）**：\n  - **VisA 4-shot 消融（Table 4，P-AUC / P-F1 / I-AUC / I-F1）**：Base `96.4/39.7/91.5/87.4` → `+GPR` **`97.1/45.4/94.0/89.3`**（P-F1 `+5.7`）→ `+CTB` **`97.6/46.9/94.0/89.5`**（P-F1 `+1.5`）→ `+VLPF` **`97.8/48.0/94.1/89.9`**（P-F1 `+1.1`）。\n  - **CTB 随 shot 数收益（Table 5）**：在 2/4/8/16-shot 全面稳定增益（1-shot 下 I-AUC 轻微波动 `91.2→90.9`，但 P-AUC/P-F1/I-F1 均涨）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **GPR 硬阈值 $\\lambda$ 对数据集敏感（VisA `0.72` vs MVTec `0.64`）**：固定余弦截断在不同域/不同正常晶粒分布下需要手工重调，否则易把不相关背景混入原型或截空权重。（*潜在补强方向：直接用 **P016 `M039`** 无阈值 Sparsemax 单纯形投影替代 Eq. (4) 硬截断！*）\n2. **VPK 视觉显著性假设大面积缺陷仍相对孤立**：当重复纹理或大面积暗斑互相相似时，Top-$m_k$ 自相似补值可能失效；且 MLP 仍依赖简单手工双文本提示。（*潜在补强方向：与 **P015** `INP-Former` 原型提取互补，或接入 **P017 `M041`** 细粒度复合提示。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P019（HETMM）**：`P021 M049` 在**参考图级别**动态降权不相关模板，`P019 M045` 在**空间局部邻域**执行双向互匹配。\n  - 与 **P020（TailedCore）**：`M049` 可直接替换 `TailedCore` 推理期的简单 1-NN 打分。\n- **与历史知识库的联想点**：\n  - **P016（DictAS `M039`）**：无缝替换 `M049` 的硬阈值 $\\lambda$，形成 `CTB` 加权的自适应 Sparsemax 稀疏检索（极度契合用户已有 DINOv2-S/14 缓存！）。\n  - **P015（INP-Former `M036`–`M038`，用户 `running` 主线 `2026-12-29#idea-3`）**：将 `M050` 的 `VPK` 显著性先验**反相**用作单图原型提取的抗污染门控，从源头阻止明显异常 Patch 被吸入 INP。\n  - **P013（RareCLIP `M031`）** & **P002（LogSAD `M006`）**：为双残差分数叠加跨图共支持度与正常验证集 Z-Score 校准。\n  - 主动规避已被用户拒绝的 `P007 (M016)` 与 `P010 (M024)`。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/cshcma/ReMP-AD.git`；关联 APRIL-GAN（2023）、PromptAD（CVPR 2024）、MuSc（ICLR 2024）。\n"
    },
    {
      "id": "P022",
      "file": "knowledge-base/papers/P022_2027-01-01_marco.md",
      "dateAdded": "2027-01-01",
      "title": "MARCO: Navigating the Unseen Space of Semantic Correspondence",
      "shortTitle": "MARCO（探索未见语义对应空间的统一高效模型）",
      "authors": "Claudia Cuttano, Gabriele Trivigno, Carlo Masone, Stefan Roth",
      "venueYear": "CVPR 2026 Oral (arXiv:2604.18267v1)",
      "sourceUrl": "https://visinf.github.io/MARCO",
      "pdfPath": "pdfs/2027.01.01/Cuttano_MARCO_Navigating_the_Unseen_Space_of_Semantic_Correspondence_CVPR_2026_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2027.01.01/Cuttano_MARCO_Navigating_the_Unseen_Space_of_Semantic_Correspondence_CVPR_2026_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Semantic Correspondence",
        "Dense Matching",
        "Self-Distillation"
      ],
      "tags": [
        "DINOv2",
        "AdaptFormer",
        "Coarse-to-Fine RBF",
        "Delaunay Flow Anchoring",
        "Zero-Shot Generalization"
      ],
      "tldr": "针对现有语义对应方法依赖 `950M` 级 DINOv2+Diffusion 双编码器且在稀疏关键点监督下严重过拟合、难以泛化到未见关键点与新类别的痛点 → 提出单骨干 `DINOv2 ViT-L/14`（`323M`）配合轻量 AdaptFormer、`×4` 亚 Patch 上采样头、**由粗到细余弦退火高斯 RBF 分布损失**与 **MNN+Delaunay 仿射流锚定稠密自蒸馏** → 全面刷新 SPair-71k / AP-10K / PF-PASCAL（SPair-71k `PCK@0.01` 达 `27.0`，`@0.10` 达 `87.2`），并在 SPair-U（`67.5`）与新建 MP-100 未见类基准上大幅领先，同时参数量缩小 **3×**、推理提速约 **10×**（`8.30 FPS`）。",
      "moduleIds": [
        "M007",
        "M018",
        "M035",
        "M039",
        "M045",
        "M046",
        "M047",
        "M051",
        "M052",
        "M055"
      ],
      "bodyMarkdown": "# P022 · MARCO（探索未见语义对应空间的统一高效模型）\n\n> **一句话定位（TL;DR）**：针对现有语义对应方法依赖 `950M` 级 DINOv2+Diffusion 双编码器且在稀疏关键点监督下严重过拟合、难以泛化到未见关键点与新类别的痛点 → 提出单骨干 `DINOv2 ViT-L/14`（`323M`）配合轻量 AdaptFormer、`×4` 亚 Patch 上采样头、**由粗到细余弦退火高斯 RBF 分布损失**与 **MNN+Delaunay 仿射流锚定稠密自蒸馏** → 全面刷新 SPair-71k / AP-10K / PF-PASCAL（SPair-71k `PCK@0.01` 达 `27.0`，`@0.10` 达 `87.2`），并在 SPair-U（`67.5`）与新建 MP-100 未见类基准上大幅领先，同时参数量缩小 **3×**、推理提速约 **10×**（`8.30 FPS`）。\n> **信息覆盖度**：`Full PDF`（已核对 CVPR 2026 Oral / `arXiv:2604.18267v1` 正文与附录共 18 页，含 Algorithm 1、Eqs. 1–17、Tables 1–16；项目页 `https://visinf.github.io/MARCO`；官方源码 `https://github.com/visinf/MARCO`，支持 `torch.hub.load(\"visinf/MARCO\", \"marco\")`）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有最优语义对应模型普遍采用 DINOv2 + Stable Diffusion 双编码器（如 Geo-SC、Jamais Vu），参数量逼近 **950M**、RTX 4090 上 840p 推理仅 **0.85 FPS**。\n  - 更致命的是稀疏监督导致严重表征坍缩：每张图仅标注不到 20 个关键点，微调后模型只顾对齐已知关键点而破坏了冻结 DINOv2 原先局部一致的稠密语义流（Fig. 2b），在**未见关键点（SPair-U）**与**未见类别（MP-100）**上泛化大幅滑坡。\n  - soft-argmax + L2 坐标回归在多峰分布下不稳定，容易将预测拉向多个模态的均值，导致精细阈值定位模糊。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 冻结 DINOv2 特征空间虽空间连贯性有限，但已蕴含稀疏却可靠的**双向互近邻（MNN）**对应线索；以这些 MNN 与稀疏 GT 关键点共同构建 Delaunay 三角剖分并逐三角估计仿射映射，即可把不足 20 个稀疏点扩展成覆盖整件物体的**约 13k 条**高质量稠密伪对应。\n  - 对位移向量做过聚类与 BIC 自动合并后，**仅保留同时包含成对 GT 关键点的运动一致簇**，即可在不依赖 3D 模板、深度估计或类别先验的前提下滤除对称/遮挡引发的错误流。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（单骨干冻结 `DINOv2 ViT-L/14`，总参数 `323M`，额外可调参数 `<5%`）：\n1. **轻量架构增强（Sec. 3.1，Eqs. 1–5）**：\n   - 在冻结 Transformer 高层插入 token 级 AdaptFormer（Eqs. 1–3，瓶颈维度 `×0.5`；*注：正文 Sec. 4 写 `last 12 transformer layers`，附录 Table 7 表格标 `Layers 15–24 (ours)` 达 `87.2 / 67.5`，两者存在轻微信噪，复现时宜核对官方仓库默认配置*）。\n   - 紧凑 `×4` 亚 Patch 上采样头：`ConvTranspose2×2(F) → GELU → DepthwiseConv3×3`（Eqs. 4–5），消除 14×14 粗网格量化瓶颈。\n2. **由粗到细高斯 RBF 分布匹配损失（Sec. 3.2，Eqs. 6–9）**：\n   - 抛弃 soft-argmax L2，计算源描述子与目标特征图的稠密余弦相似度，用交叉熵匹配中心在 GT 关键点的高斯 RBF 目标分布；带宽 $\\sigma(t)$ 随训练步数按余弦退火从 $\\sigma_{\\max}=3$ 收缩至 $\\sigma_{\\min}=1$。\n3. **基于流锚定的稠密自蒸馏（Sec. 3.3，Algorithm 1，Eqs. 10–17）**：\n   - EMA 教师（$\\beta=0.999$）在训练期计算双向互近邻 $P_{\\text{MNN}}$，与稀疏 GT 集合 $E$ 合并（可选限定在 SAM Mask 或仅用 GT 紧致框内，Table 11 证无 Mask 性能几乎不变）。\n   - 在源点集上执行 Delaunay 三角剖分，逐三角估计仿射变换组成连续分段仿射场 $D(u)=\\hat{W}(u)-u$。\n   - 对位移向量先 `k=15` 过聚类再用 **BIC 贪心合并**（免手动调 $k$，Table 10），仅保留源/目标区域 $C_n^s, C_n^t$ 均命中 GT 关键点对的簇形成 $P_{\\text{self}}$，用 L2 soft-argmax 损失自蒸馏学生。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M051 | Coarse-to-Fine Cosine-Annealed Gaussian RBF Correspondence Loss（由粗到细余弦退火高斯 RBF 对应损失） | `源描述子 F̂_s[p_i^s] + 目标稠密特征图 F̂_t + GT 坐标 p_i^t + 训练进度 t/T` -> `标量分布匹配交叉熵损失 L_sup` | 以高斯 RBF 分布为目标执行交叉熵匹配，取代易在多峰下过平滑的 soft-argmax L2；$\\sigma(t)$ 余弦退火（`3→1`）兼顾粗语义对齐与亚 Patch 锐利定位（Eqs. 6–9）。 | 高（纯损失函数替换，不改网络推理结构） | 仅训练期使用；`10 epochs, bs=16, Adam lr=1e-4`。 |\n| M052 | MNN-Delaunay Flow Anchoring Dense Self-Distillation（MNN+Delaunay 逐三角仿射稠密流与 BIC 锚定自蒸馏） | `EMA 教师稠密特征 (F_s^T, F_t^T) + 稀疏锚点 E +（可选）前景掩膜/框` -> `稠密伪对应集 P_self (~13k/对象) + L_self` | 双向互近邻叠加稀疏锚点作 Delaunay 三角剖分与分段仿射插值生成稠密位移场，经 `k=15` 过聚类 + BIC 合并并按锚点对筛选一致运动簇自蒸馏学生（Eqs. 10–17，Algorithm 1）。 | 中（Table 5 已证实可直接外挂给 Geo-SC 等双编码器对应模型，使 SPair-U 从 `56.9` 升至 `63.4`） | 训练期需 EMA 教师与三角剖分；**无需 3D 模板或深度先验**；但核心滤噪仍依赖少量成对锚点（GT 或外部高置信伪锚点）。 |\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：SPair-71k（`53.4k` 训练 / `12.2k` 测试）、AP-10K（同种 I.S. / 跨种 C.S. / 跨科 C.F.）、PF-PASCAL；零样本泛化评估 SPair-U 与本文新建 **MP-100**（5 大宏域，每域采样 `2k` 图对，覆盖未见关键点与未见类别）。指标为逐图 `PCK@α`（`0.01 / 0.05 / 0.10 / 0.15`）。\n- **核心结论（Tables 1–3 & Appendix Table 12）**：\n  - **SPair-71k**（† 为训练期使用对象 Mask）：`MARCO`（无 Mask）`26.6 / 75.5 / 86.7`；`MARCO†` **`27.0 / 77.6 / 87.2`**（超 Geo-SC `21.7 / 72.8 / 83.2` 达 `+5.3 / +4.8 / +4.0`；AP-10K 预训练版达 **`28.5 / 78.3 / 87.3`**，Table 6）。\n  - **AP-10K (`@0.01 / @0.10`)**：I.S. `32.6 / 89.1`、C.S. `32.2 / 88.3`、C.F. `28.5 / 83.4`（超 Geo-SC 最高 `+10.2 @0.01`）。\n  - **PF-PASCAL (`@0.05 / @0.10 / @0.15`)**：`91.1 / 96.9 / 98.6`。\n  - **SPair-U（未见关键点，`@0.10`）**：`MARCO†` **`67.5`**（超 Jamais Vu `62.4` 达 **`+5.1`**，超 Geo-SC `56.9` 达 **`+10.6`**；无 Mask 版 `66.9`；AP-10K 预训练版 **`69.7`**）。\n  - **MP-100 泛化基准（`@0.10`，Table 2）**：未见关键点 Human face **`87.5`**、Apparel items **`55.9`**（超 Jamais Vu `+10.2`）；未见类别 Animal body **`42.3`**、Home furniture **`60.4`**（`+7.7`）、Animal face **`52.6`**（`+4.9`）。\n  - **效率对比（Table 12，单 RTX 4090 @ 840p）**：`Geo-SC / Jamais Vu` 为 `950M / 0.85 FPS`；**`MARCO` 为 `323M / 8.30 FPS`**（体积缩小 ~3×，速度提升 ~10×）。\n- **关键消融发现（Tables 4, 5, 7, 8, 9, 10, 11）**：\n  - **贡献最大组件（Table 4）**：\n    - 架构：冻结 DINOv2 (`6.3 / 53.9 / 54.9`) → `+Adapter` (`14.4 / 76.9 / 60.7`) → `+Upsampling` (**`27.0 / 87.2 / 67.5`**，仅上采样就令 `@0.01` 翻倍 `+12.6`)。\n    - 稠密自蒸馏：去除后 SPair-U 从 **`67.5` 崩塌至 `41.8`**（`-25.7`）；仅 raw flow (`49.6`)、仅 MNN (`52.5`，仍不如冻结 DINOv2)、`+Delaunay & warp` (**`64.7`**，跃升 `+12.2`)、`+GT anchor` (**`67.5`**)。\n  - **退火带宽权衡（Table 4）**：固定 $\\sigma=3$ (`19.5 / 86.8`) 失精、固定 $\\sigma=1$ (`27.8 / 81.0`) 失召且泛化跌至 `62.2`；余弦退火 (`27.0 / 87.2 / 67.5`) 兼得两者。\n  - **微调策略（Table 7）**：全量微调（Full FT）导致 SPair-U 暴跌至 `43.9`（远低于冻结基线 `54.9`），验证了保留冻结 DINOv2 语义骨架的必要性；AdaptFormer (`87.2 / 67.5`) 优于 Classical Adapter (`86.9 / 65.7`) 与 LoRA (`85.2 / 65.6`)。\n  - **外挂通用性与鲁棒性**：Table 5 将 `M052` 外挂至 Geo-SC，SPair-U `56.9 → 63.4`（`+6.5`）；Table 9 加高斯噪声 $\\sigma=5\\text{ px}$ 仍稳定（`67.1`），至 $\\sigma=10\\text{ px}$ 才退化（`65.0`）；Table 11 证不用 SAM Mask、改用 GT 关键点紧致框仅轻微波动（SPair-71k `87.2→86.7`、SPair-U `67.5→66.9`）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **仍依赖稀疏 GT 关键点作为流簇锚点（Sec. 5 原文自陈）**：虽然将标注需求压缩到了每图少量点，但 BIC 运动一致簇过滤仍需要成对 GT 关键点 $(p_i^s, p_i^t)$，无法直接利用互联网级无关键点标注图像对进行大规模自训练。（*潜在补强方向：使用同源 DINOv2-L/14 骨架的 **P024 `dino.txt` (`M055`)** 开放词表像素语义质心 + **P003 (`M007`)** 双向互惠置信构成零人工标注伪锚点。*）\n2. **强对称、无纹理与极度歧义类别仍困难（Table 15）**：如 MP-100 `table`（`23.9`，甚至略低于冻结 DINOv2 `24.0`）、`locust`（`65.8` vs Jamais Vu `71.1`）、`fly`（`66.8` vs `73.4`）和 `polar bear`（`33.1` vs `35.8`）。（*潜在补强方向：引入全局布局/逻辑结构约束或语言提示消歧对称部件。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P024（`dino.txt`）**：**同源 `DINOv2 ViT-L/14` 骨架天作之合！** `P024` 赋予 DINOv2-L/14 像素级语言锚定接口，可直接作为 `P022` `M052` 的零人工关键点语义伪锚点。\n  - 与 **P023（VCP）**：两者均坚持冻结主干 + 极轻量可调旁路（AdaptFormer vs CPG/CPD），且均通过“稀疏锚点 → 稠密扩散”避免破坏基础模型泛化性（底层思想可类比）。\n- **与历史知识库的联想点**：\n  - **P003（ZeroCo `M007`）**：`MARCO` 的 MNN 可直接升级为未归一化双向互惠峰值置信，提高伪锚点纯度。\n  - **P008（JAFAR `M018`）**：对比 `MARCO` 的训练式 `×4` 反卷积上采样头，`M018` 是仅 0.7M 参数、依赖原图边界且免训练的凸组合上采样器，在无标注工业微缺陷定位中可直接互补。\n  - **P019（HETMM `M045/M046`）** & **P014（ADPretrain `M035`）** & **P020（TailedCore `M047`）** & **P016（DictAS `M039`）**：利用预训练 `MARCO` 亚 Patch 特征 + Delaunay 逐三角仿射稠密流将模板非刚性对齐到柔性/多视角工业待测件，可翻转刚性模板匹配假设并治愈 `P019` Table 12 原生 ViT PRO 偏低短板。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/visinf/MARCO`（支持 `torch.hub`）；关联 Jamais Vu（NeurIPS 2025）、Geo-SC（CVPR 2024）、GECO（2025）、AdaptFormer（NeurIPS 2022）。\n"
    },
    {
      "id": "P023",
      "file": "knowledge-base/papers/P023_2027-01-01_vcp.md",
      "dateAdded": "2027-01-01",
      "title": "Visual Consensus Prompting for Co-Salient Object Detection",
      "shortTitle": "VCP（面向协同显著性检测的视觉共识提示微调）",
      "authors": "Jie Wang, Nana Yu, Zihao Zhang, Yahong Han",
      "venueYear": "CVPR 2025",
      "sourceUrl": "https://github.com/WJ-CV/VCP",
      "pdfPath": "pdfs/2027.01.01/Wang_VCP_Visual_Consensus_Prompting_for_Co-Salient_Object_Detection_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2027.01.01/Wang_VCP_Visual_Consensus_Prompting_for_Co-Salient_Object_Detection_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Co-Salient Object Detection",
        "Visual Prompt Tuning",
        "Frequency-Aware Segmentation"
      ],
      "tags": [
        "Visual Consensus Prompt",
        "SegFormer",
        "FFT Handcrafted Prompt",
        "Parameter-Efficient Tuning",
        "CVPR 2025"
      ],
      "tldr": "针对传统 CoSOD 三阶段管线“共识无法及时回传指导编码阶段”且全量微调（18M–393M）开销大并损伤预训练知识的痛点 → 提出冻结基础模型并仅用 **`4.94M` 可调参数（`19.02 MB`）** 构建 **CPG（原型残差显著估计 + Top-$k$ 组内共识提示生成）** 与 **CPD（共识调制 FFT 高频手工提示 + 自适应 MLP 分发注入冻结编码层）** → 全面超越 13 个主流全量微调模型，在最难的 CoCA 数据集上 $S_m$ 提升 **`+5.6%`**（`0.819`）、$F_m$ 提升 **`+6.8%`**（`0.708`），且单卡 RTX 3090 达 **`65.3 FPS`**。",
      "moduleIds": [
        "M001",
        "M006",
        "M009",
        "M010",
        "M012",
        "M031",
        "M036",
        "M037",
        "M038",
        "M050",
        "M053",
        "M054",
        "M055"
      ],
      "bodyMarkdown": "# P023 · VCP（面向协同显著性检测的视觉共识提示微调）\n\n> **一句话定位（TL;DR）**：针对传统 CoSOD 三阶段管线“共识无法及时回传指导编码阶段”且全量微调（18M–393M）开销大并损伤预训练知识的痛点 → 提出冻结基础模型并仅用 **`4.94M` 可调参数（`19.02 MB`）** 构建 **CPG（原型残差显著估计 + Top-$k$ 组内共识提示生成）** 与 **CPD（共识调制 FFT 高频手工提示 + 自适应 MLP 分发注入冻结编码层）** → 全面超越 13 个主流全量微调模型，在最难的 CoCA 数据集上 $S_m$ 提升 **`+5.6%`**（`0.819`）、$F_m$ 提升 **`+6.8%`**（`0.708`），且单卡 RTX 3090 达 **`65.3 FPS`**。\n> **信息覆盖度**：`Full PDF`（已核对 CVPR 2025 Open Access 正文 10 页，含 Eqs. 1–12、Tables 1–4、Figs. 1–5；官方代码：`https://github.com/WJ-CV/VCP`）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 既有 CoSOD 普遍沿用“编码 → 共识提取与分发 → 预测”三阶段架构，虽然共识来自编码特征，但**提取出的共识无法在编码过程中及时反馈指导特征提取**。\n  - 普遍采用全量微调（可调参数高达 `18.4M`–`393.21M`），不仅计算存储昂贵，而且受限的 CoSOD 数据规模会破坏预训练基础模型原有的通用知识表征。\n  - 已有单图视觉提示微调方法（VPT、AdaptFormer、EVP）只关注单图前景或低层手工特征，无法建模跨图像组内的共同显著性并抑制非共同干扰目标。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - 若把 CoSOD 的核心表征（组内共识提取与分发）直接嵌入视觉提示（Prompts），就能用**极少量可调参数**完美统一“参数高效提示微调”与“编码-共识即时双向交互”这两大目标。\n  - 单个图像的 FFT 高频手工特征能增强边缘与微小目标响应，但缺乏组内相关性；**用组内共识提示 $P_{Co}$ 同时调制语义嵌入提示 $P_{Em}$ 与 FFT 高频提示 $P_{Hand}$**，即可过滤无关背景高频干扰并放大目标高频边界。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体管线（默认冻结 ImageNet 预训练 `SegFormer` 四阶段骨架，输入 `288×288`，单张 RTX 3090）：\n1. **CPG 共识提示生成器（Sec. 3.2，Eqs. 1–8）**：\n   - 经降维线性层（缩减比 $r=4$）得到嵌入提示 $P_{Em}\\in\\mathbb{R}^{N\\times L_s\\times C_r}$。\n   - 无需外部大规模 SOD 数据集预训练：预定义 $j$ 个可学习显著性种子 $S_{\\text{seed}}\\in\\mathbb{R}^{j\\times C_r}$，通过 L2 归一化、卷积与 Softmax 得到软分配概率 $S_{\\text{soft}}$（Eq. 1），计算特征与种子的加权残差求和更新原型 $S_{\\text{seed}}^{\\text{update}}$（Eqs. 2–3），并拼接 $P_{Em}$ 预测 4 阶段显著估计图 $\\{M_s\\}_{s=1}^4$（Eq. 4）。\n   - 利用 $\\{M_s\\}$ 过滤前景特征池化得到全局参考，按点积相关度选出组内 **Top-$k$ 代表性共识种子** $Co_{\\text{seed}}^{\\text{rep}}$（Eqs. 5–6），作为动态卷积核作用回原特征并乘以空间注意力 $S_{\\text{att}}$ 输出共识提示 $P_{Co}$（Eqs. 7–8）。\n2. **CPD 共识提示分发器（Sec. 3.3，Eqs. 9–10）**：\n   - 从输入图经 FFT 与多阶段重叠分块嵌入提取高频手工提示 $P_{Hand}$。\n   - 通道拼接共识调制后的双提示：$P_{\\text{Visual}}^{Co} = [P_{Em}+P_{Co},\\; P_{Hand}+P_{Co}]$（Eq. 9）。\n   - 使用 **Adaptive MLP**（同一阶段内每层独享 $\\text{MLP}_S^n$、阶段内共享 $\\text{MLP}_{\\text{up}}$，Eq. 10）将视觉共识提示自适应分发注入冻结 Transformer 各深度层。\n3. **精简预测头与目标函数（Sec. 3.4，Eq. 11）**：\n   - 替换原 SegFormer 高参数解码器（`3.15M`），设计 ASPP + FPN-like + 线性分类器精简头（`1.49M`）。\n   - 总损失：$\\mathcal{L} = \\alpha\\mathcal{L}_w(M, GT) + \\beta\\sum_{s=1}^4\\mathcal{L}_w(M_s, GT) + \\lambda\\mathcal{L}_{ce}(V_{cla}, V_{lab})$（$\\mathcal{L}_w$ 为 BCE+IoU，$\\alpha=10,\\beta=2,\\lambda=0.1$）。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M053 | Prototype-Residual Consensus Prompt Generator（原型残差显著性与 Top-k 组内共识提示生成器 CPG） | `冻结编码器多尺度特征 E_s + 可学习显著种子 S_seed` -> `4 阶段显著图 M_s + 组内共识提示 P_Co` | 通过软分配原型残差聚类生成免外部 SOD 监督的显著图，再筛选组内 Top-$k$ 代表性共识种子作动态卷积核映射回特征并叠加空间注意力（Eqs. 1–8）。 | 高（可剥离 SegFormer 迁入 DINOv2 或免训练特征缓存做“组内正常共识种子”） | 强假设输入组内图像共享同一目标/正常背景分布；混入大量相同异常时会污染 Top-$k$ 共识种子。 |\n| M054 | Consensus-Modulated FFT Visual Prompt Disperser（共识调制 FFT 高频视觉提示分发器 CPD） | `嵌入提示 P_Em + FFT 高频提示 P_Hand + 共识提示 P_Co` -> `分层视觉共识提示 P_S^n` | 将 $P_{Co}$ 同时加性注入 $P_{Em}$ 与 FFT 高频特征并拼接（Eq. 9），再以“层独享 $\\text{MLP}_S^n$ + 阶段共享 $\\text{MLP}_{\\text{up}}$”早注冻结编码层（Eq. 10）。 | 高（总额外参数极低，全套 VCP 仅 `4.94M / 19.02 MB`，`r=8` 版仅 `3.34M`） | FFT 支路计算开销极小；但在纹理密集场景（如多晶硅晶粒）中高频能量不等于异常，必须与组共识或正常库交叉约束。 |\n\n> **工程训练与推理细节（Sec. 4.2）**：单张 **RTX 3090**，PyTorch，AdamW（初始 `lr=5e-4`，余弦衰减），输入 `288×288`。每批随机从 3 个组各取 $N=\\min(N_g(A),N_g(B),N_g(C),16)$ 张图；`D+C` 训练 `100 epochs`（`lr→1e-4`）耗时约 **9 小时**，`D+S` 训练 `200 epochs`（`lr→1e-5`）；推理速度 **`65.3 FPS`**。\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **主要实验设定**：基准 CoCA、CoSOD3k、CoSal2015；训练集 DUT-class（D）、COCO-9k（C）、COCO-SEG（S）；6 项指标（$S_m, E_m^{\\max}, F_m^{\\max}, \\text{MAE}, E_m, F_m$）。\n- **核心结论（Table 1，对比 13 个 SOTA）**：\n  - **CoCA（最难基准）**：`OURS II (D+S)` 达 $S_m$ **`0.819`**（超 CONDA `+5.6%`）、$F_m^{\\max}$ **`0.752`**（`+6.7%`）、$F_m$ **`0.708`**（`+6.8%`）、MAE **`0.054`**（`-2.7%`）；`OURS I (D+C)` 为 `0.774 / 0.680 / 0.660 / 0.069`。\n  - **CoSOD3k**：`OURS II` 达 $S_m$ **`0.895`**（`+3.0%`）、$F_m^{\\max}$ **`0.893`**（`+3.4%`）、MAE **`0.043`**。\n  - **CoSal2015**：`OURS II` 达 $S_m$ **`0.927`**（`+2.7%`）、$F_m^{\\max}$ **`0.941`**（`+3.3%`）、MAE **`0.030`**。\n  - **参数效率**：仅 **`4.94M`（`19 MB`）**，对比全量微调的 CADC++（`393.21M`）、SCED（`156.7M / 1750 MB`）、CONDA（`24.1M / 139.5 MB`）缩减 5×–80×。\n- **关键消融发现（Tables 2–4，均在 D+C 上完成）**：\n  - **主模块累加（Table 2，CoCA $S_m / F_m^{\\max} / \\text{MAE}$）**：\n    - `BL`（冻结骨干+轻量解码）：`0.635 / 0.470 / 0.138`（`0.14M`）\n    - `+PH`：`0.659 / 0.498 / 0.125`（`1.49M`）\n    - `+P_Hand`（FFT，等价 EVP）：`0.704 / 0.561 / 0.111`（`2.04M`）\n    - **`+P_Co`（CPG 核心跃升）**：**`0.763 / 0.662 / 0.073`**（`4.59M`）\n    - `Addition`（相加融合）：`0.755 / 0.646 / 0.080`\n    - **`Concatenation`（拼接融合，最优）**：**`0.774 / 0.680 / 0.069`**（`4.94M`）\n  - **CPD 与辅助损失（Table 3，CoCA $S_m / F_m^{\\max}$）**：去多阶段显著监督 $\\mathcal{L}_w(M_s, GT)$ 暴跌至 `0.742 / 0.634`；换回原 SegFormer Head（参数反降但效果变差）跌至 `0.747 / 0.656`；Share MLP (`0.768`) 与 Unshare MLP (`0.763`, `5.78M`) 均不如 **Adaptive MLP (`0.774`, `4.94M`)**。\n  - **提示范式横评（Table 4，CoCA $S_m$）**：`Full-tuning`（`65.79M`）仅 `0.740`，`AdaptFormer` `0.695`，`VPT-Deep` `0.700`，`EVP` `0.704`，**`VCP (r=4)` `0.774`**（`r=8` 仅 `3.34M` 仍达 **`0.769`**）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **强依赖推理期整组同类别相关图像输入**：VCP 的 Top-$k$ 共识种子从当前输入组内抽取，在单图推理（如单张待测异常图）或组内混入严重非共显著干扰时，需要外部锚点或改用“正常参考库”充当共识组。（*潜在补强方向：在异常检测中可将正常参考特征库视作“共识组”，或结合 **P015 `M036`** 单图内在正常原型 + **P021 `M050`** 反相 VPK 抗污染门控。*）\n2. **默认依赖 ImageNet 预训练 SegFormer 而非更强自监督 VFM**：未验证在 DINOv2 / `dino.txt` 特征空间上的提示迁移效果，且训练期仍需像素级 CoSOD 标签监督 $\\{M_s\\}$。（*潜在补强方向：迁入冻结 `DINOv2-R` 编码器，配合 **P001/P015** 重建式无监督异常检测目标或 **P024 `M055`** 开放词表像素提示。*）\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P022（MARCO）**：均验证了“冻结强骨干 + 极轻量可调旁路（`<5%` 参数）”全面优于全量微调（VCP Table 4 `0.774` vs Full-tuning `0.740`；MARCO Table 7 `67.5` vs Full FT `43.9`）。\n  - 与 **P024（`dino.txt`）**：`P023` 的 `M054`（FFT 高频手工特征 + 共识调制）可补充 ViT Patch 缺失的高频边缘信息；而 `P024` 的像素级语言对齐可帮 `P023` 突破类别组输入依赖。\n- **与历史知识库的联想点**：\n  - **P013（RareCLIP `M031`）+ P015（INP-Former `M036`）+ P002（LogSAD `M006`）**：直接呼应用户 `★` 收藏方向 `2026-12-29#idea-1`（DualRef-RareINP），以“高 FFT 局部高频能量 + 低组内正常共识”构建细裂纹保护锁，防止双参照抑噪误伤真实微裂纹。\n  - **P001（Dinomaly `M001`）+ P015（INP-Former `M036/M037/M038`）+ P021（ReMP-AD `M050`）**：升级用户 `running` 活跃主线 `2026-12-29#idea-3`（INP-SoftDinomaly），将正常共识与高频提示早注冻结编码器，打通编码-共识双向交互。\n  - **P004（UnionCut `M009/M010`）+ P005（DSS `M012`）**：可为 S3OD 候选纠错补充 FFT 高频边界证据。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/WJ-CV/VCP`；关联 EVP（CVPR 2023）、VPT（ECCV 2022）、CONDA（ECCV 2024）、SCED（ACMMM 2023）。\n"
    },
    {
      "id": "P024",
      "file": "knowledge-base/papers/P024_2027-01-01_dino-txt.md",
      "dateAdded": "2027-01-01",
      "title": "DINOv2 Meets Text: A Unified Framework for Image- and Pixel-Level Vision-Language Alignment",
      "shortTitle": "`dino.txt`（DINOv2 融合文本：图像与像素级统一图文对齐框架）",
      "authors": "Cijo Jose, Théo Moutakanni, Dahyun Kang, Federico Baldassarre, Timothée Darcet, Hu Xu, Daniel Li, Marc Szafraniec, Michael Ramamonjisoa, Maxime Oquab, Oriane Siméoni, Huy V. Vo, Patrick Labatut, Piotr Bojanowski",
      "venueYear": "CVPR 2025 (arXiv:2412.16334v1)",
      "sourceUrl": "https://github.com/facebookresearch/dinov2",
      "pdfPath": "pdfs/2027.01.01/Jose_DINOv2_Meets_Text_CVPR_2025_paper.pdf",
      "pdfExists": true,
      "pdfUrl": "/pdfs/2027.01.01/Jose_DINOv2_Meets_Text_CVPR_2025_paper.pdf",
      "sourceFidelity": "Full PDF",
      "domains": [
        "Vision-Language Alignment",
        "Open-Vocabulary Segmentation",
        "Self-Supervised Foundation Models"
      ],
      "tags": [
        "DINOv2",
        "LiT",
        "dino.txt",
        "Dual-Modality Curation",
        "Dense Alignment"
      ],
      "tldr": "针对 DINOv2 等自监督视觉基础模型擅长密集定位却缺乏语言接口、而标准 LiT（冻结视觉只对齐 `[CLS]`）会严重破坏密集分割（ADE20K 仅 `8.3 mIoU`）与检索的痛点 → 提出在冻结 `DINOv2 ViT-L/14` 上叠加 **2 层可训练 Vision Blocks $\\psi$**、拼接 **`[CLS; avg-patch]` 双粒度向量（$2D$ 维）** 对齐从零训练的文本编码器，并结合 **文本频次 ∩ 3 级图像聚类双模态数据筛选** → 仅用 **`19h / 128×A100`（2432 GPU·h）** 即在 ImageNet-1K 达 `81.4%`（`336px`: `81.6%`），免 MaskCLIP 改造的开放词表分割全面碾压 OpenCLIP 与 SigLIP（ADE20K `20.6` vs `5.9/9.1`，HR 滑窗达 **`25.1`**、Cityscapes **`41.0`**）。",
      "moduleIds": [
        "M004",
        "M007",
        "M018",
        "M020",
        "M021",
        "M041",
        "M043",
        "M052",
        "M055",
        "M056",
        "M057"
      ],
      "bodyMarkdown": "# P024 · `dino.txt`（DINOv2 融合文本：图像与像素级统一图文对齐框架）\n\n> **一句话定位（TL;DR）**：针对 DINOv2 等自监督视觉基础模型擅长密集定位却缺乏语言接口、而标准 LiT（冻结视觉只对齐 `[CLS]`）会严重破坏密集分割（ADE20K 仅 `8.3 mIoU`）与检索的痛点 → 提出在冻结 `DINOv2 ViT-L/14` 上叠加 **2 层可训练 Vision Blocks $\\psi$**、拼接 **`[CLS; avg-patch]` 双粒度向量（$2D$ 维）** 对齐从零训练的文本编码器，并结合 **文本频次 ∩ 3 级图像聚类双模态数据筛选** → 仅用 **`19h / 128×A100`（2432 GPU·h）** 即在 ImageNet-1K 达 `81.4%`（`336px`: `81.6%`），免 MaskCLIP 改造的开放词表分割全面碾压 OpenCLIP 与 SigLIP（ADE20K `20.6` vs `5.9/9.1`，HR 滑窗达 **`25.1`**、Cityscapes **`41.0`**）。\n> **信息覆盖度**：`Full PDF`（已核对 CVPR 2025 / `arXiv:2412.16334v1` 正文与附录共 16 页，含 Eqs. 1–2、Tables 1–10、Figs. 1–6；官方集成仓库 `https://github.com/facebookresearch/dinov2`，支持 `torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg4_dinotxt_tet1280d20h24l')`）。\n\n---\n\n## 1. 核心痛点与研究背景\n\n- **现有范式的本质瓶颈**：\n  - 以 DINOv2 为代表的自监督视觉模型具备卓越的像素级几何与语义一致性，但没有自然语言接口；反之 CLIP / SigLIP 虽有图文对齐能力，却因全局对比目标在密集开放词表分割上定位模糊（OpenCLIP L/16 ADE20K 仅 `5.9 mIoU`）。\n  - 直接套用传统 LiT（冻结视觉主干、仅训练文本编码器对齐 `[CLS]`）会导致密集语义分割崩塌（`ADE20K 8.3 mIoU`，Table 2），同时检索表现明显逊色于端到端 CLIP（COCO R@1 `30.2` vs `38.0`，Table 1）。\n- **本文切入假设 / 核心洞察（Key Insight）**：\n  - **在单一无像素监督对比目标中显式拼接全局与局部表征**（$g=[c';\\; \\mathrm{avg}(f'_1,\\dots,f'_N)]\\in\\mathbb{R}^{2D}$），并在冻结骨干顶部保留 **2 层可训练 Vision Blocks $\\psi$** 桥接 SSL 视觉与图文域偏移，无需任何分割标注或 MaskCLIP 式修改即可同时推高分类、检索与像素分割三项指标。\n  - **双模态数据平衡缺一不可**：仅按 MetaCLIP 文本词频筛选会遗漏视觉长尾，仅按图像聚类筛选会倾斜文本分布；取两者交集能以更少配对（`650M/epoch`）显著胜过单模态。\n\n---\n\n## 2. 方法拆解与可复用“乐高模块”清单\n\n整体架构与推理链路（Sec. 3.1–3.3，Eqs. 1–2）：\n1. **冻结视觉主干 + 2 层可训练 Vision Blocks $\\psi$（Eq. 1）**：使用 `DINOv2 ViT-L/14`（推理/对齐时丢弃 register tokens），在其输出上接 2 层可训练 Transformer 块 $\\psi([c, f_1,\\dots,f_N])=[c', f'_1,\\dots,f'_N]$，保持维度 $D$。\n2. **双粒度拼接池化表征（Eq. 2）**：$g = [c';\\; \\sigma([f'_1,\\dots,f'_N])] \\in \\mathbb{R}^{2D}$（实验证 $\\sigma=\\mathrm{avg}$ 最优），与从零训练的文本编码器（宽 `768→1280`，输出 `2D` 维）做对称 InfoNCE 对比对齐。\n3. **免改造稠密分割推理（Sec. 3.3）**：直接取每个 Patch 输出 $f'_p\\in\\mathbb{R}^D$ 与文本向量 $T_q\\in\\mathbb{R}^{2D}$ 的**后半段**（对应 `avg-patch`）做点乘与 argmax——**完全不需要 MaskCLIP `[value]` 改造**（Appendix Table 8 证实纯 `[patch]` 最优）。\n4. **双模态数据筛选（Sec. 3.2）**：在 `LVTD-2.3B` 上取 MetaCLIP 文本频次平衡（`900M/epoch`）与 Vo et al. 3 级层级 k-means 视觉聚类平衡（`20M / 800K / 80K` 中心，`1.5B/epoch`）之**交集**，每轮得到 `650M` 高质量图文对。\n5. **高分辨率非矩形滑窗推理（Sec. 4.2）**：约 `800` 个多尺度/非矩形畸变裁剪（占图面积 `1% / 10% / 100%`，每像素平均被访问 `40` 次，**单 A100 耗时约 `10 s/图`**），再用 `k=32` k-means 聚合并对聚类中心做零样本分类以平滑噪声。\n\n| Module ID | 模块名称 | 输入 -> 输出接口 | 核心机制简述 | 即插即用度 | 依赖假设与额外开销 |\n| :--- | :--- | :--- | :--- | :--- | :--- |\n| M055 | Frozen DINOv2 + 2 Vision Blocks + `[CLS; avg-patch]` Alignment（冻结 DINOv2 双块适配与全局局部拼接对齐 `dino.txt`） | `图像 I + 开放文本提示词集 Q` -> `全局向量 g∈R^{2D} + 稠密补丁向量 f'_p∈R^D + 文本向量 T_q∈R^{2D}` | 冻结 DINOv2 顶加 2 层可训练块 $\\psi$，以 `[CLS; avg-patch]` 拼接对齐文本；稠密推理仅取补丁特征与文本向量后半段点乘（Eqs. 1–2），无需 MaskCLIP。 | 高（官方已集成 `torch.hub`，可直接零训练推理） | 公开权重绑定 **`ViT-L/14`**（与现有 `S/14` 缓存不互通）；冻结视觉主干略微压低文本编码器质量（MTEB 低 CLIP `-4.2%`）。 |\n| M056 | Dual-Modality Text-Frequency ∩ Hierarchical-Image-Cluster Curation（文本频次×层级视觉聚类双模态数据筛选） | `大规模原始图文对池 LVTD-2.3B` -> `均衡高信息图文子集 (650M/epoch)` | 对 MetaCLIP 文本平衡集（`900M`）与 3 级层级 k-means 图像平衡集（`1.5B`）取交集，同时消除语义与视觉分布长尾偏差（Table 4）。 | 中（离线数据管线设计原则，可直接迁入工业图文/合成样本池构建） | 全量运行需大规模聚类算力；思想可轻量化迁入小规模正常库或合成数据平衡采样。 |\n| M057 | Non-Rectangular Multi-Scale Sliding-Window + K-Means Segmentation Smoothing（非矩形多尺度滑窗与 K-Means 语义平滑推理） | `高分辨率原图 I + 冻结 dino.txt 模型 + 类别文本` -> `高分辨率密集分割图` | ~`800` 次非矩形多尺度裁剪（`1%/10%/100%` 面积，40 visits/px）聚合特征后再以 `k=32` k-means 聚类中心零样本打标（Sec. 4.2）。 | 高（免训练后处理推理协议） | **单张 A100 耗时约 `10 s/图`**，极慢且不适于工业在线检测；在追求速度时应替换为 **P008 `M018` JAFAR**（~16ms）。 |\n\n---\n\n## 3. 核心实验结果与关键消融发现\n\n- **训练算力对比（Appendix Table 7）**：`dino.txt` 仅见 `3.2B` 样本（`50K iters, bs=65K`），**`128×A100` 19h = `2,432 GPU·h`**（`336px` 版为 `4,096 GPU·h`）；对照 CLIP `73,728 V100·h`、OpenCLIP `50,800 A100·h`、MetaCLIP `92,160 V100·h`（DINOv2 ViT-g 预训练 `22,000` + ViT-L 蒸馏 `8,000 A100·h` 可由众多下游任务均摊）。\n- **主性能（Table 5，分类/检索，ViT-L/14 `224 / 336`）**：\n  - IN1K **`81.4 / 81.6`**、IN-v2 **`75.7 / 75.9`**、IN-A **`80.0 / 83.2`**、ObjNet **`72.4 / 74.5`**、iNat21 `18.8 / 19.4`、PL205 `61.2 / 61.2`、COCO R@1 `45.4 / 44.9`、Flickr R@1 `77.1 / 77.6`。\n- **开放词表语义分割（Table 6，mIoU）**：\n  - `OpenCLIP ViT-L/16`：`ADE 5.9 / City 9.8 / VOC 30.0 / Stuff 8.3 / C59 13.1`；\n  - `SigLIP ViT-L/14`：`ADE 9.1 / City 18.3 / VOC 30.3 / Stuff 9.5 / C59 13.7`；\n  - **`dino.txt`（单尺度免改）**：`ADE 20.6 / City 32.1 / VOC 62.1 / Stuff 20.9 / C59 30.9`；\n  - **`HR(dino.txt)`（`M057` 滑窗）**：**`ADE 25.1 / City 41.0 / VOC 67.6 / Stuff 24.1 / C59 36.7`**。\n- **关键消融发现（Tables 2–4 & Appendix Tables 8–9）**：\n  - **池化拼接（Table 2，IN1K / COCO / ADE）**：`[CLS]` `78.8 / 30.2 / 8.3`；`[avg]` `74.7 / 32.7 / 13.3`；**`[CLS avg]` `79.2 / 34.7 / 18.2`**（三任务同时跃升）。Appendix Table 9 排除维度因素：将 `[CLS]` 强行投影到 `2048` 维仅得 `78.8 / 30.9`。\n  - **Vision Blocks $\\psi$（Table 3）**：0 块 `COCO 35.1 / ADE 18.2` → 1 块 `40.8 / 20.5` → **2 块 `42.1 / 20.4`**（大幅弥合视觉-图文域差异）。\n  - **双模态数据筛选（Table 4，IN1K / COCO / ADE）**：None `80.3 / 42.9 / 20.0` → Text only `80.8 / 43.9 / 20.5` → Image only `80.9 / 43.7 / 20.4` → **Both `81.4 / 45.4 / 20.6`**。\n  - **稠密推理向量选择（Appendix Table 8，ADE / Cityscapes）**：MaskCLIP `[value]` `7.0 / 11.7`、`[CLS patch]` `19.9 / 26.2`、`[value patch]` `20.0 / 29.0`、**纯 `[patch]` `20.6 / 32.1`**（拼接 `[CLS]` 反而受显著全局概念污染）。\n\n---\n\n## 4. 局限性与未解痛点（未来组合挂钩点）\n\n1. **上下文语义溢出与边界模糊（Sec. 4.5）**：在 ADE20K 上原始 `dino.txt` 仅 `20.6 mIoU`，而使用 Oracle GT 掩膜聚合时的理论上限高达 **`38.9 mIoU`**；差距源于上下文溢出（如把“shower”标签泄漏到“wall”上）与重叠物体；另外数据集类名称过于宽泛或歧义（如 `building`/`throne`），手工优化词表（Appendix Table 10）可额外带来 **`+2.1 mIoU`**。（*潜在补强方向：外挂 **P009 `M020/M021`** 作用域掩膜切断跨区溢出，并用 **P002 `M004`** 思维匹配规则生成更精准的描述性提示词。*）\n2. **800-crop HR 滑窗推理极慢（`~10 s/图`，A100）**：完全无法用于实时质检或批量工业筛查。（*潜在补强方向：用 **P008 `M018` JAFAR** 0.7M 参数凸组合特征上采样器替代滑窗，提速 >500×。*）\n3. **冻结视觉骨干拖累文本编码器质量（Sec. 4.5）**：在 MTEB 文本基准上 `dino.txt` 文本编码器平均落后 CLIP **`-4.2%`**（移除 2 层 Vision Blocks 后再跌 **`-3.2%`**），这也解释了为何图像-文本检索仍落后于端到端 SigLIP（COCO `45.4` vs `52.7`）。\n\n---\n\n## 5. 跨论文联想线索\n\n- **与今日其他论文的连接点**：\n  - 与 **P022（MARCO）**：共享 **`DINOv2 ViT-L/14`** 骨架，`P024` 像素级开放词表语义质心可替代 `P022` `M052` 对人工 GT 关键点的依赖，推进无标注大规模语义对应学习。\n  - 与 **P023（VCP）**：`P024` 提供的开放词表语义聚焦可帮助 `P023` 摆脱“必须输入同类别多图组”的推理前提。\n- **与历史知识库的联想点**：\n  - **P008（JAFAR `M018`）+ P009（CorrCLIP `M020/M021`）+ P017（FAPrompt `M041`）**：以 `M018` 替代低效滑窗 `M057`，以 `M020/M021` 遏制 Sec. 4.5 语义溢出，终结工业异常检测中 CLIP（语言）与 DINOv2（视觉检索）的双空间割裂！\n  - **P002（LogSAD `M004`）+ P003（ZeroCo `M007`）**：`M004` 解决 Appendix Table 10 揭示的“默认类名称歧义”痛点（额外 `+2.1 mIoU`），`M007` 为语义伪锚点提供双向互惠几何置信校验。\n  - **P018（Bayes-PFL `M043`）**：提示分布采样可缓解冻结视觉导致文本表征偏弱的问题。\n- **值得关注的相关工作 / 代码仓库**：`https://github.com/facebookresearch/dinov2`；关联 LiT（CVPR 2022）、MetaCLIP（ICLR 2024）、SigLIP（ICCV 2023）、MaskCLIP（ECCV 2022）。\n"
    }
  ],
  "modules": [
    {
      "id": "M001",
      "name": "Noisy MLP Bottleneck（噪声瓶颈）",
      "sourcePaper": "P001",
      "category": "一、模型架构与表征",
      "io": "8层编码器中间特征聚合 -> 带随机失活的瓶颈 Token 序列",
      "problem": "将“重建”转化为“去噪恢复”，无需手工伪异常即可抑制恒等映射/过泛化",
      "plugAndPlay": "高",
      "assumptions": "零额外参数；需与训练式解码器配合（默认 drop=0.2，Real-IAD 为 0.4）"
    },
    {
      "id": "M002",
      "name": "Unfocused Linear Attention Decoder（失焦线性注意力解码器）",
      "sourcePaper": "P001",
      "category": "二、注意力与高效推理",
      "io": "瓶颈 Token (N×d) -> 恢复后的多层 Token (N×d)",
      "problem": "反向利用线性注意力“无法局部聚焦”的副效应强迫全局上下文恢复，复杂度降至 O(Nd²)",
      "plugAndPlay": "高",
      "assumptions": "需正常数据训练；高度随机局部纹理可能抬高正常误差"
    },
    {
      "id": "M003",
      "name": "Loose Group-to-Group Reconstruction + Hard-Mining Global Cosine Loss",
      "sourcePaper": "P001",
      "category": "三、训练策略与目标函数",
      "io": "编码器/解码器 8 层特征图 -> 标量训练损失 / 2组余弦异常图",
      "problem": "放宽层间逐层对齐并缩放批内易重建点梯度至 0.1×，加大解码器模仿难度",
      "plugAndPlay": "中",
      "assumptions": "适用于柱状同构 ViT 层；**必须与 M001（NB）联用**，单独用反而掉点"
    },
    {
      "id": "M004",
      "name": "Match-of-Thought（MoT 思维匹配规则生成）",
      "sourcePaper": "P002",
      "category": "四、数据、对齐、Agent 与系统",
      "io": "少量正常图 + 约束文本 -> 兴趣词表（含背景）+ 组合匹配规则",
      "problem": "将高层逻辑规划与测试期视觉检测解耦，规避直接用 LMM 推理产生的计数/空间幻觉",
      "plugAndPlay": "高",
      "assumptions": "需领域对象可被自然语言明确描述；离线一次性调用 GPT-4V"
    },
    {
      "id": "M005",
      "name": "Interest-Granularity Hungarian Bipartite Matcher",
      "sourcePaper": "P002",
      "category": "五、其他跨领域机制",
      "io": "查询图区域特征集 P, 正常库特征集 Q -> 最小权匹配平均距离 s_in",
      "problem": "用匈牙利算法重述区域集合匹配，同时兼顾结构与组成/数量逻辑异常",
      "plugAndPlay": "中",
      "assumptions": "默认依赖 SAM+CLIP 开放词表分割；无语义纹理可改用超像素/邻域集合"
    },
    {
      "id": "M006",
      "name": "Validation-Statistics Z-Score + Sigmoid Score Calibration",
      "sourcePaper": "P002",
      "category": "五、其他跨领域机制",
      "io": "多分支原始异常分 + 正常验证集 -> 对齐到 (0,1) 的标准化分",
      "problem": "统一异构检测分支（如检索/重建/区域）量纲；原 max 为 OR 门，抑噪需改为门控加权",
      "plugAndPlay": "高",
      "assumptions": "需干净的正常验证集统计无偏均值与标准差 (μ, σ)"
    },
    {
      "id": "M007",
      "name": "Pre-Softmax Reciprocal Cross-Attention Cost Volume（未归一化双向互惠代价体）",
      "sourcePaper": "P003",
      "category": "二、注意力与高效推理",
      "io": "图像对 (I_t, I_s) 或相似度矩阵 -> 双向互惠代价体 C' 与对应流",
      "problem": "规避 Softmax 单向归一化破坏对称性，精准提取跨视图/双向互惠几何对应",
      "plugAndPlay": "高",
      "assumptions": "完整 CroCo-v2 版隐含同物理场景假设（RTX 3090 224² 约 100.5 ms/对, 1.61 GB）"
    },
    {
      "id": "M008",
      "name": "Cost Aggregation & Target-Axis-Only Upsampling Head",
      "sourcePaper": "P003",
      "category": "一、模型架构与表征",
      "io": "低分辨率代价体 C_att + 解码特征 -> 高分辨率精细代价体 C''",
      "problem": "从粗 ViT Patch 代价体恢复细粒度定位，同时保护源轴匹配分布完整性",
      "plugAndPlay": "中",
      "assumptions": "需有监督匹配数据训练"
    },
    {
      "id": "M009",
      "name": "Unit-Voter Min-Cut Ensemble Foreground Union（全 Patch 种子图割集成前景先验）",
      "sourcePaper": "P004",
      "category": "五、其他跨领域机制",
      "io": "冻结 DINO 最后层 Key 特征 (28×28×d) -> 连续前景热图 H / 二值 Mask U_cut",
      "problem": "以全部 784 个 Patch 为种子并行运行 min-cut 弱分类器投票聚合反转，取代脆弱启发式前景先验",
      "plugAndPlay": "高",
      "assumptions": "Table 6 实测 0.1 FPS（~10 s/图），仅适合小规模 dev 对照；依赖显著前景物体假设"
    },
    {
      "id": "M010",
      "name": "IoU-Gated Self-Denoising Distillation（IoU 门控自去噪蒸馏头 UnionSeg）",
      "sourcePaper": "P004",
      "category": "三、训练策略与目标函数",
      "io": "图像 / 冻结 DINO ViT-S/8 特征 -> 连续前景置信度图 U_seg^s ∈ (0,1) 与二值 Mask",
      "problem": "用单层 1×1 卷积 + IoU 门控动态自纠错标签蒸馏慢速图割集成，兼得高精确率与极速推理",
      "plugAndPlay": "高",
      "assumptions": "Table 6 实测 125 FPS（比 UnionCut 快 1250×）；可复用已训练权重，DUTS-TR 蒸馏仅 600 iter"
    },
    {
      "id": "M011",
      "name": "Feature-Coherence Part Composition（特征一致性迭代部件整合 PC）",
      "sourcePaper": "P005",
      "category": "五、其他跨领域机制",
      "io": "Patch 特征 X + 初始聚类二值图 Y_c -> 收敛的软/二值对象区域图",
      "problem": "按距前背景质心 L2 距离差迭代软更新，最小化类内紧致度减类间分离度能量，合并碎片化目标部件",
      "plugAndPlay": "高",
      "assumptions": "无训练、DINOv2 PCA-16 后迭代收敛快；易受初始背景簇噪声影响，可与外部环境锚点结合"
    },
    {
      "id": "M012",
      "name": "Heuristic-Pruned Bottom-Up Pairwise Mask Tournament（启发式初筛 + 自底向上成对锦标赛选模 SMS）",
      "sourcePaper": "P005",
      "category": "四、数据、对齐、Agent 与系统",
      "io": "原图 I + 候选 Mask 集合 + 相似度图 sim_i -> 最终优选 Mask m̂",
      "problem": "以自相似相关性加边界接触率初筛 Top-K，再自底向上成对比较，减少多候选一次选择幻觉",
      "plugAndPlay": "高",
      "assumptions": "排序框架与裁判解耦；原版 Qwen2.5-VL-7B 耗时 30.59s/图（17.90 GB），轻量部署需换用视觉双证据打分器"
    },
    {
      "id": "M013",
      "name": "Global-to-Local Background Prototype Retrieval（全局到局部背景原型检索 G2L）",
      "sourcePaper": "P006",
      "category": "五、其他跨领域机制",
      "io": "查询图 Patch 特征 F + 外部环境库 (P^g, P^l) -> 粗/精背景相似度图与 Mask",
      "problem": "先用 Top-N 全局原型初筛，再以粗掩膜池化特征检索 Top-K 风格匹配子库做局部细检，平衡精度与效率",
      "plugAndPlay": "高",
      "assumptions": "可直接复用公开环境图像或替换为真实正常样本库，无需重跑 48GB DiffPro（检索约 12GB）"
    },
    {
      "id": "M014",
      "name": "Contrastive Self-Retrieval Refinement（图内前背景对比自检索 SR）",
      "sourcePaper": "P006",
      "category": "五、其他跨领域机制",
      "io": "查询图特征 F + 外部粗背景 Mask M_1 -> 对比相似度图 S^s 与精修 Mask M_2",
      "problem": "用外部掩膜在图内池化背景与前景原型并取余弦差值，弥合外部原型库与真实目标图间的分布域偏移",
      "plugAndPlay": "高",
      "assumptions": "零额外参数纯矩阵运算；隐含图内同时存在前景与背景假设，纯正常图易放大纹理涨落"
    },
    {
      "id": "M015",
      "name": "KDE-AT Bimodal Inter-Peak Adaptive Thresholding（核密度估计双峰谷底自适应阈值）",
      "sourcePaper": "P006",
      "category": "五、其他跨领域机制",
      "io": "一维相似度分布 S -> 逐图自适应二值化阈值 τ*",
      "problem": "高斯 KDE（Scott 带宽）拟合密度曲线并取双峰谷底极小值，消除全局固定阈值超参搜索",
      "plugAndPlay": "中",
      "assumptions": "强依赖前背景共存的双峰分布假设；纯正常工业图（单峰）下失效，须改用 M006 Z-Score"
    },
    {
      "id": "M016",
      "name": "Noise-Estimated Positional Bias Orthogonal Projection（噪声子空间位置偏差正交投影）",
      "sourcePaper": "P007",
      "category": "一、模型架构与表征",
      "io": "冻结 ViT 密集特征 F + 单张高斯噪声图 -> 去偏特征 F̃",
      "problem": "仅用 1 张噪声图 SVD 提取位置偏差子空间并正交剔除，消除跨图同位置误匹配",
      "plugAndPlay": "高",
      "assumptions": "DINOv3 显著有效（s=500），DINOv2 偏差较弱；固定位置有语义（如光伏栅线）时不可全量替换原特征"
    },
    {
      "id": "M017",
      "name": "Dual-Space Multiplicative Cluster Aggregation（双空间乘法簇聚合与反向近邻定位）",
      "sourcePaper": "P007",
      "category": "五、其他跨领域机制",
      "io": "原始特征 F^t + 去偏特征 (F̃^t, F̃^r) + 参考掩膜 M^r -> 聚合后目标 Mask",
      "problem": "原特征凝聚聚类（τ=0.6）保内聚，去偏特征反向近邻滤背景，以 S_k = s_cross × s_intra 乘法融合（α=0.2）",
      "plugAndPlay": "高",
      "assumptions": "无需 SAM2，可作纹理区域提议；强跨图匹配前提下表现最佳"
    },
    {
      "id": "M018",
      "name": "SFT-Modulated RoPE Value-Free Cross-Attention Upsampler（SFT 调制无 Value 交叉注意力上采样器）",
      "sourcePaper": "P008",
      "category": "一、模型架构与表征",
      "io": "高清原图 I + 低清特征 F_lr + 目标网格 -> 高分辨率对齐特征 F̂_HR",
      "problem": "无 Value 投影凸组合保留原 VFM 度量空间，利用原图边缘消除边界混叠",
      "plugAndPlay": "高",
      "assumptions": "仅 0.7M 参数；A100 上采样前向 56² 为 4.0ms/0.6GB，448² 为 94.0ms/7.7GB；强依赖 RoPE（勿先去偏）"
    },
    {
      "id": "M019",
      "name": "Resolution-Agnostic Downsampled-Input Self-Supervision（分辨率无关下采样自监督蒸馏目标）",
      "sourcePaper": "P008",
      "category": "三、训练策略与目标函数",
      "io": "成对图像 (I_low, I) + 冻结基础模型 VFM -> Cosine + L2 特征蒸馏损失",
      "problem": "无需下游标注或高清伪标签即可训练通用特征上采样器，支持极端倍率外推（8²→896²）",
      "plugAndPlay": "高",
      "assumptions": "公开权重可免训练复用；垂直工业域微调时须警惕高频噪声伪边界"
    },
    {
      "id": "M020",
      "name": "Scope-Restricted Correlation Masking（区域作用域相关掩膜 SR）",
      "sourcePaper": "P009",
      "category": "二、注意力与高效推理",
      "io": "区域 Mask 集 M (含未分割区 m_0) + 相似度矩阵 S -> 作用域 E 与 Masked Softmax 注意力",
      "problem": "聚类合并区域后构造块对角交互掩膜切断跨类污染；Table 3 证实可即插即用",
      "plugAndPlay": "高",
      "assumptions": "工业微缺陷须改为异常分门控软约束，避免抹平细裂纹；低分辨率 Mask 存在量化误差"
    },
    {
      "id": "M021",
      "name": "DINO Q+K Masked Correlation Reconstruction（DINO Q+K 低温掩膜相关性重构 VR）",
      "sourcePaper": "P009",
      "category": "二、注意力与高效推理",
      "io": "DINO 末层 (Q_D, K_D) + 作用域 E -> 低温锐化相关性注意力 Attn",
      "problem": "用 DINO 的 Q_D+K_D 余弦相似度替换噪声大的 CLIP 注意力（τ=0.25）",
      "plugAndPlay": "高",
      "assumptions": "DINO-S 亦达 74.3/43.9 近乎持平 B/8；若主干已有 DINOv2 可直接复用其 Q/K"
    },
    {
      "id": "M022",
      "name": "Mask-Guided Intra-Region Mode Purification（掩膜内众数投票修正 MC）",
      "sourcePaper": "P009",
      "category": "五、其他跨领域机制",
      "io": "粗预测图 pred + 区域 Mask M -> 区域一致预测图",
      "problem": "对每个分割区域 m_i (i>0) 执行众数投票消除碎片化噪声",
      "plugAndPlay": "高",
      "assumptions": "仅适合自然语义分割；工业微缺陷检测下会直接抹除极细裂纹，必须禁用或改为软平滑"
    },
    {
      "id": "M023",
      "name": "3-Stage Synthetic Generator + DINOv2 Feature-Diff Filter（三阶段缺陷合成与特征差分质检过滤器）",
      "sourcePaper": "P010",
      "category": "四、数据、对齐、Agent 与系统",
      "io": "成对图 (I, I_a) + 冻结 DINOv2 -> 过滤后异常图与二值 Mask M",
      "problem": "计算成对 DINOv2 余弦距离 max(M_d)>T (T=0.3) 自动剔除约 30% 失效样本并提取 Mask",
      "plugAndPlay": "高",
      "assumptions": "过滤器可独立脱离 FLUX 接入任意合成流；Table 5 移除后 P-AUC 暴跌 14.6 点"
    },
    {
      "id": "M024",
      "name": "Attention QV-Proj LoRA + Confidence-Aware Anomaly Decoder（VFM 内部 LoRA 适配与置信度感知解码器）",
      "sourcePaper": "P010",
      "category": "一、模型架构与表征",
      "io": "单张待测图 I -> 异常图 M_o + 置信度图 c + 图像分 A_o",
      "problem": "在 ViT Q/V/Proj 注入 LoRA(r=64) 演进内部表征并同时预测置信度，支持零样本推理",
      "plugAndPlay": "高",
      "assumptions": "公开权重免训练推理 A100 约 20.5ms；KSDD 存在高 P-AUROC/低 P-F1 阈值敏感风险，须与正常库校准融合"
    },
    {
      "id": "M025",
      "name": "Self-Predicted Confidence-Weighted Pixel Loss（自预测置信度加权像素损失）",
      "sourcePaper": "P010",
      "category": "三、训练策略与目标函数",
      "io": "(M_o, M_GT) + 解码器置信度图 c -> 标量分割损失 L_seg",
      "problem": "按 L_base·(1+e^c) - αlog(1+e^c) 自动降权模糊/噪声合成掩膜像素（α=0.1, β=5）",
      "plugAndPlay": "高",
      "assumptions": "需解码器多输出 1 通道 c；Table 5 单独贡献 P-AUROC +2.0 / P-F1 +6.3"
    },
    {
      "id": "M026",
      "name": "Sinkhorn Optimal-Transport Defect Feature Alignment（Sinkhorn 最优传输缺陷特征对齐 FA）",
      "sourcePaper": "P011",
      "category": "三、训练策略与目标函数",
      "io": "参考缺陷特征集 V^ref + 生成缺陷特征集 V^gen -> 可微传输能量 L_FA",
      "problem": "替代均值余弦相似度保留不同形状掩膜下的细粒度结构分布（Table 6 Acc +12.92）",
      "plugAndPlay": "中",
      "assumptions": "开销随掩膜 token 数二次增长；需先局部裁剪放大处理极小缺陷"
    },
    {
      "id": "M027",
      "name": "Adaptive Anomaly Mask Unchanged-Region Guidance（自适应遗漏缺陷掩膜引导 AAM）",
      "sourcePaper": "P011",
      "category": "五、其他跨领域机制",
      "io": "正常图 x^n + 中间生成图 x_t^gen + 掩膜 m^gen -> 遗漏子掩膜 m_t^aam 与 L_AAM",
      "problem": "像素差分定位掩膜内尚未变化的小/窄漏生区并追加对齐梯度（Table 6 P-AUC +0.8）",
      "plugAndPlay": "中",
      "assumptions": "仅去噪前 3/5 步开启防伪影；思想可迁入合成损失中强化弱响应细裂纹区域"
    },
    {
      "id": "M028",
      "name": "Dual-Source Self-Attention + Latent AdaIN Texture Preservation（双源注意力与潜空间 AdaIN 纹理保真 TP）",
      "sourcePaper": "P011",
      "category": "二、注意力与高效推理",
      "io": "生成潜变量/KV + 正常背景潜变量/KV + 掩膜 m -> 无缝融合潜变量",
      "problem": "去噪后期注入正常背景 KV 并做 Masked AdaIN 色调纹理对齐，消除人工贴片痕迹",
      "plugAndPlay": "高",
      "assumptions": "完整扩散版依赖 DDIM Inversion 缓存；非扩散场景可迁移为局部均值方差/频域纹理融合"
    },
    {
      "id": "M029",
      "name": "IQR-Saturated Soft Confident Learning Weighting（IQR 饱和反比样本软降权）",
      "sourcePaper": "P012",
      "category": "三、训练策略与目标函数",
      "io": "每样本异常分 a_θ(x_i) + 样本损失 -> 权重 w_i ∈ (0,1] 与加权损失",
      "problem": "基于 IQR 阈值 t=Q3+κ(Q3-Q1) 动态压低可疑/边界/不确定标注样本梯度",
      "plugAndPlay": "高",
      "assumptions": "开销极低，可直接处理 ELPV 0.333/0.666 标注；宽分布正常纹理建议设权重下界防误报"
    },
    {
      "id": "M030",
      "name": "Loss-Covariance Adaptive Regularization + MAML Outer Loop（损失协方差自适应正则与元学习稳定器）",
      "sourcePaper": "P012",
      "category": "三、训练策略与目标函数",
      "io": "互斥任务损失 (L_train, L_val) -> 自适应 L2 系数 λ(Σ) 与外环更新",
      "problem": "以 det(Σ) 衡量训练-验证波动并增强 L2 正则，避免对软权重自证实过拟合",
      "plugAndPlay": "中",
      "assumptions": "完整版需划分互斥任务并双层更新（Table 5 移除掉点 2.4）；轻量版可仅保留定期验证集正则"
    },
    {
      "id": "M031",
      "name": "Cross-Image Top-X% Support Rarity Scorer（跨图独立支持度 Top-X% 稀有度评分）",
      "sourcePaper": "P013",
      "category": "五、其他跨领域机制",
      "io": "查询 Patch 特征 + 逐图分桶参考库 {F_i} -> 稀有度异常分 ∈ (0,1)",
      "problem": "对每张独立参考图取最大余弦相似度得向量 s_m，取 Top-X%（30%）均值并取反衡量跨图共支持度",
      "plugAndPlay": "高",
      "assumptions": "纯矩阵运算可直接接入 DINOv2 缓存；罕见正常批次若用全局 X% 易误伤，宜先按风格分桶"
    },
    {
      "id": "M032",
      "name": "Sequential Coreset Sampling Dual-Bank + Loose Similarity（SCS 顺序核心集双库与宽松相似度 LS）",
      "sourcePaper": "P013",
      "category": "二、注意力与高效推理",
      "io": "流式 Patch 特征 F_test + 双记忆库 (M_F, M_S) -> 定长双库与校准相似度",
      "problem": "按前序最大余弦去冗余维持槽位稳定，再按 Top-Y%（1%）分位归一化截断补偿余弦连乘衰减",
      "plugAndPlay": "高",
      "assumptions": "RTX 3090 下 N_I,max=1000 仅 4520 MB/61.2 ms；Y% 过大（>2%）易拉低异常对比度"
    },
    {
      "id": "M033",
      "name": "Residual-Feature Learnable KV-Subtraction Projector（残差特征可学习 KV 减法注意力投影器）",
      "sourcePaper": "P014",
      "category": "一、模型架构与表征",
      "io": "多层残差特征 r^l -> 高判别异常表征 z^l",
      "problem": "以 Nr=2048 可学习参考向量作 K/V、输入作 Q 做单层交叉注意力后减法残差剥离正常分布",
      "plugAndPlay": "高",
      "assumptions": "DINOv2-B 版 21.3M 参数/137.7G FLOPs（224²）；公开权重绑死 DINOv2-B 不可直接用于 S/14 缓存"
    },
    {
      "id": "M034",
      "name": "Center-Shifted Angle + One-Sided Pseudo-Huber Norm Contrastive Pretraining（中心平移角度与单边范数对比目标）",
      "sourcePaper": "P014",
      "category": "三、训练策略与目标函数",
      "io": "带正常/异常掩膜的多层特征 -> 对比损失与无参 FeatureNorm 分数",
      "problem": "减正常中心算角度对比并配合超球单边收缩/推出（r=0.4, Δr=0.75），支持直接取 L2 范数打分",
      "plugAndPlay": "中",
      "assumptions": "预训练须冻结主干（解冻即崩塌）且需大规模掩膜异常数据；公开权重可直接推理"
    },
    {
      "id": "M035",
      "name": "Grid-Codebook KL Semantic-Aligned Reference Matcher（网格码本 KL 语义对齐参考检索）",
      "sourcePaper": "P014",
      "category": "五、其他跨领域机制",
      "io": "待测图 I + 正常参考库 {I_i} -> Top-K 对齐参考图索引",
      "problem": "ResNet-18 一层特征分 5×5 网格聚 5 类建直方图，用块内最大 KL 散度均值检索对齐参考",
      "plugAndPlay": "高",
      "assumptions": "仅约 0.1 GFLOPs，正常直方图可离线缓存；在形态变异大的工业图上缓解 8-shot 随机参考敏感"
    },
    {
      "id": "M036",
      "name": "Single-Image INP Extractor & Coherence Loss（单图内在正常原型提取器与一致性约束）",
      "sourcePaper": "P015",
      "category": "一、模型架构与表征",
      "io": "多层 Patch 特征 F_Q -> M=6 个内在原型 P 与距离图 d_i",
      "problem": "少量可学习 Query 从待测图自身聚合主流正常纹理，并由最近原型余弦均值防吸入异常",
      "plugAndPlay": "高",
      "assumptions": "隐含局部异常假设；遇大面积/重复缺陷或同分布逻辑异常易将异常吸入原型，须外部锚定"
    },
    {
      "id": "M037",
      "name": "Residual-Free ReLU INP-Guided Decoder（去残差 ReLU 原型引导线性复杂度解码器）",
      "sourcePaper": "P015",
      "category": "二、注意力与高效推理",
      "io": "上层特征 f_D^(l-1) + 原型 P -> 重建特征 f_D^l",
      "problem": "将 K/V 锁死在 M=6 个正常原型上并移除首条残差连接、启用 ReLU 注意力，根除恒等映射",
      "plugAndPlay": "高",
      "assumptions": "较标准自注意力 MACs 降 130.7×、K/V/A 显存降 ~128×；可直接替换 P001 M002 解码器"
    },
    {
      "id": "M038",
      "name": "Relative-Error Soft Mining Loss（相对重建误差连续软挖掘损失）",
      "sourcePaper": "P015",
      "category": "三、训练策略与目标函数",
      "io": "编码/解码特征 (f_Q^l, f_D^l) -> 温度幂次重加权余弦损失 L_sm",
      "problem": "按 w^l=(M^l/u(M^l))^γ（γ=3.0）连续放大难重建正常区域梯度，收窄正常与异常分布重叠",
      "plugAndPlay": "高",
      "assumptions": "纯损失函数替换，升级 P001 M003 硬阈值 0.1× 缩放；须搭配防恒等映射瓶颈/解码器"
    },
    {
      "id": "M039",
      "name": "Sparse Probability Simplex Dictionary Lookup（概率单纯形稀疏字典查询 SPM / Sparsemax）",
      "sourcePaper": "P016",
      "category": "二、注意力与高效推理",
      "io": "查询特征 x_q + 正常字典特征 (F_K, F_V) -> 稀疏权重 ŵ、活跃支持数 t*、重建特征 x_r",
      "problem": "按 Algorithm 1 求解单纯形投影置零无关背景，允许少数相关正常 Patch 凸组合重建当前块",
      "plugAndPlay": "高",
      "assumptions": "零参数可直接接入冻结 DINOv2 缓存；高参考量下须温度缩放 z 防过稠密或退化为 1-NN"
    },
    {
      "id": "M040",
      "name": "Self-Supervised Q/K/V Dictionary Generators + CQC/TAC Regularization（自监督字典生成器与防过重建正则）",
      "sourcePaper": "P016",
      "category": "三、训练策略与目标函数",
      "io": "正常参考图 + 合成异常查询图 -> 自适应 (F_Q, F_K, F_V) 与防过重建损失",
      "problem": "g_Q/g_K/g_V（Value 带残差）配合对比查询 L_CQC 与正常文本对齐 L_TAC 阻止异常被过度重建",
      "plugAndPlay": "中",
      "assumptions": "完整版 30 epochs（RTX 3090 bs=24）；无 CLIP 场景可独立拔出 L_CQC 防过重建"
    },
    {
      "id": "M041",
      "name": "Compound Orthogonal Abnormality Prompt Bank（正常锚定复合正交异常提示库 CAP）",
      "sourcePaper": "P017",
      "category": "一、模型架构与表征",
      "io": "共享正常 token V + K=10 组异常偏移 token -> 原型化细粒度异常嵌入 F_a 与正交损失 L_oc",
      "problem": "以共享正常基底叠加正交细粒度异常偏离并取平均原型，打破单一粗提示的同质化瓶颈",
      "plugAndPlay": "高",
      "assumptions": "需辅助集监督微调提示；Table 3 显示单加 CAP 在工业 PRO 微跌（84.8→83.9），须与 M042 联用"
    },
    {
      "id": "M042",
      "name": "Null-Regularized Top-M Patch Abnormality Prior（正常置零正则的 Top-M 块异常先验 DAP）",
      "sourcePaper": "P017",
      "category": "三、训练策略与目标函数",
      "io": "待测图 Top-M 最可疑 Patch p_x -> 样本级异常偏移 Ω_x + 置零损失 L_prior",
      "problem": "仅从 Top-M 高分局部块提取样本先验注入异常提示，并逼迫正常图输出零向量防噪声污染",
      "plugAndPlay": "高",
      "assumptions": "需图像级正常/异常标签施加 L_prior（Table 3 移除后工业 PRO 跌 1.2）"
    },
    {
      "id": "M043",
      "name": "ISD-IAD Planar Normalizing Flow Prompt Sampler（图相关/无关解耦平面流提示采样器）",
      "sourcePaper": "P018",
      "category": "一、模型架构与表征",
      "io": "全局图特征 x + 自由状态向量 -> R 组多样提示嵌入与 ELBO 正则 L_p",
      "problem": "10 层可逆平面流解耦建模动态上下文与静态状态分布并 MC 采样，防辅助类过拟合",
      "plugAndPlay": "高",
      "assumptions": "RTX 3090 下 R=10 实测 388.5 ms/图；采样波动能否预测误判属待验证假设（原文未证）"
    },
    {
      "id": "M044",
      "name": "Residual Cross-Modal Attention Text-to-Patch Refiner（残差跨模态注意力对齐模块 RCA）",
      "sourcePaper": "P018",
      "category": "二、注意力与高效推理",
      "io": "动态文本嵌入 Z^t + Patch 特征 F^I -> 精化文本嵌入 F^t",
      "problem": "以动态采样文本作 Query、局部视觉特征作 K/V 做残差交叉注意力，桥接双模态细粒度对齐",
      "plugAndPlay": "高",
      "assumptions": "极轻量单层注意力；Table 2 移除后 MVTec P-AUROC 跌 2.1、P-AP 跌 2.2"
    },
    {
      "id": "M045",
      "name": "Affine-Invariant Bidirectional Template Mutual Matching（仿射不变双向模板互匹配 ATMM）",
      "sourcePaper": "P019",
      "category": "五、其他跨领域机制",
      "io": "多层查询特征 + 模板库 + 局部窗 n×m -> 前/反向及融合异常图",
      "problem": "在局部 Patch 窗内执行 Q→T（结构/仿射）与 T→Q（缺件/逻辑）逐点双向最小余弦距离融合",
      "plugAndPlay": "高",
      "assumptions": "免训练且支持热更新；原生 ViT 特征下 PRO 偏低（Table 12 仅 88.7%），需配高清上采样"
    },
    {
      "id": "M046",
      "name": "OPTICS + Farthest Hard-Normal Prototype Compression（OPTICS 密度中心 + 困难正常边界压缩 PTS）",
      "sourcePaper": "P019",
      "category": "四、数据、对齐、Agent 与系统",
      "io": "逐位置原始正常模板集 + 预算 K -> K 张代表模板",
      "problem": "先用 OPTICS 保留高密度简单正常中心，再用最大总余弦距离贪心补齐边界困难正常原型",
      "plugAndPlay": "高",
      "assumptions": "离线压缩提速 5.5×（26.1 FPS）；强假设模板库无污染，脏库下须前置 P020 M047/M048"
    },
    {
      "id": "M047",
      "name": "Reflective-Symmetry Class Cardinality Predictor & Elbow Tail Sampler（反射对称类规模预测与肘部长尾采样器 TailSampler）",
      "sourcePaper": "P020",
      "category": "四、数据、对齐、Agent 与系统",
      "io": "无标签训练图全局嵌入 {e_i} -> 估计类规模 κ_i 与长尾样本集 S_tail",
      "problem": "半角 p=85% 自适应半径 + 邻域的邻域众数估计 κ_i，经 Elbow 截断无监督挑出罕见正常类/批次",
      "plugAndPlay": "高",
      "assumptions": "零训练纯几何计算；依赖全局嵌入对类/风格的可分性（Sec. 7），可迁移至参数化抗噪加权"
    },
    {
      "id": "M048",
      "name": "Noise-Denoised Head + Protected Tail Dual-Path Coreset Bank（去噪头类 + 保护尾类双路径记忆库）",
      "sourcePaper": "P020",
      "category": "四、数据、对齐、Agent 与系统",
      "io": "全量 Patch 特征 P + 长尾子集 S_tail -> 抗噪且均衡记忆库",
      "problem": "对高频头类做 LOF 离群清洗，同时绕过清洗保护 S_tail 独立核心集并取并集，破解降噪即杀尾",
      "plugAndPlay": "高",
      "assumptions": "假设长尾类以正常为主；高噪声下偶有严重缺陷误入 S_tail 需二次置信审核"
    },
    {
      "id": "M049",
      "name": "Class-Token Balanced Global Prototype Retrieval（类 Token 置信平衡全局原型检索 ICTR）",
      "sourcePaper": "P021",
      "category": "五、其他跨领域机制",
      "io": "查询 ([CLS], Patch) + 参考库 ([CLS], Patch) -> 平衡权重、原型与双残差异常分",
      "problem": "按参考与查询相似度减去参考间最小余弦偏置赋权，再稀疏融合原型与 1-NN 双残差打分",
      "plugAndPlay": "高",
      "assumptions": "完全免训练、可直接接入 DINOv2 缓存；硬阈值 λ 跨域敏感（0.64 vs 0.72），宜替为 M039"
    },
    {
      "id": "M050",
      "name": "Intra-Image VPK Feature-Gated Encoder + Connected-Region Pooling（图内视觉先验软门控与连通域池化 VLPF）",
      "sourcePaper": "P021",
      "category": "二、注意力与高效推理",
      "io": "图内 Patch 特征 F_patch + 中间层激活 -> 重加权编码特征与区域精化特征",
      "problem": "用 Top-m_k 自相似补值定位可疑区并以 1.2/0.8 温和门控中间层，再与文本掩膜交集做连通域池化",
      "plugAndPlay": "高",
      "assumptions": "免训练版 VLPF* 可直接插拔提升 MuSc P-F1 +0.8%；反相可作 INP 抗污染屏蔽门控"
    },
    {
      "id": "M051",
      "name": "Coarse-to-Fine Cosine-Annealed Gaussian RBF Correspondence Loss（由粗到细余弦退火高斯 RBF 对应损失）",
      "sourcePaper": "P022",
      "category": "三、训练策略与目标函数",
      "io": "源描述子 + 目标稠密特征图 + GT 坐标 + 训练进度 t/T -> 分布匹配交叉熵损失 L_sup",
      "problem": "用高斯 RBF 分布交叉熵取代易在多峰下过平滑的 soft-argmax L2，σ 余弦退火（3→1）兼顾粗对齐与亚 Patch 精度",
      "plugAndPlay": "高",
      "assumptions": "仅训练期使用（不改推理结构）；10 epochs, bs=16, Adam lr=1e-4"
    },
    {
      "id": "M052",
      "name": "MNN-Delaunay Flow Anchoring Dense Self-Distillation（MNN+Delaunay 逐三角仿射稠密流与 BIC 锚定自蒸馏）",
      "sourcePaper": "P022",
      "category": "四、数据、对齐、Agent 与系统",
      "io": "EMA 教师特征 (F_s^T, F_t^T) + 稀疏锚点 E +（可选）前景掩膜/框 -> 稠密伪对应集 P_self 与 L_self",
      "problem": "MNN 叠加稀疏锚点做 Delaunay 分段仿射稠密流，经 k=15 过聚类与 BIC 合并并按锚点对筛选一致运动簇自蒸馏",
      "plugAndPlay": "中",
      "assumptions": "无需 3D 模板或深度先验；外挂 Geo-SC 可提 SPair-U +6.5，但核心滤噪仍依赖成对锚点"
    },
    {
      "id": "M053",
      "name": "Prototype-Residual Consensus Prompt Generator（原型残差显著性与 Top-k 组内共识提示生成器 CPG）",
      "sourcePaper": "P023",
      "category": "一、模型架构与表征",
      "io": "冻结编码器多尺度特征 E_s + 可学习显著种子 -> 4 阶段显著图 M_s 与组内共识提示 P_Co",
      "problem": "通过软分配原型残差聚类生成免外部 SOD 监督的显著图，再筛 Top-k 代表种子作动态卷积核映射回特征",
      "plugAndPlay": "高",
      "assumptions": "假设组内图像共享同一目标/正常背景分布；混入大量相同异常时会污染共识种子"
    },
    {
      "id": "M054",
      "name": "Consensus-Modulated FFT Visual Prompt Disperser（共识调制 FFT 高频视觉提示分发器 CPD）",
      "sourcePaper": "P023",
      "category": "二、注意力与高效推理",
      "io": "嵌入提示 P_Em + FFT 高频提示 P_Hand + 共识提示 P_Co -> 分层视觉共识提示 P_S^n",
      "problem": "共识提示加性注入嵌入与 FFT 高频特征并通道拼接，再以 Adaptive MLP 早注冻结编码层",
      "plugAndPlay": "高",
      "assumptions": "全套 VCP 仅 4.94M/19.02MB（r=8 版 3.34M）；纹理密集场景高频能量须与正常共识交叉约束"
    },
    {
      "id": "M055",
      "name": "Frozen DINOv2 + 2 Vision Blocks + `[CLS; avg-patch]` Alignment（冻结 DINOv2 双块适配与全局局部拼接对齐 `dino.txt`）",
      "sourcePaper": "P024",
      "category": "一、模型架构与表征",
      "io": "图像 I + 开放文本提示词集 Q -> 全局向量 g (2D) + 稠密补丁向量 f'_p (D) + 文本向量 T_q (2D)",
      "problem": "冻结 DINOv2 顶加 2 层可训练块适配域偏移，拼接 `[CLS; avg-patch]` 对齐文本并免 MaskCLIP 做稠密分割",
      "plugAndPlay": "高",
      "assumptions": "官方已集成 `torch.hub`；权重绑定 ViT-L/14（不互通 S/14 缓存），冻结视觉略降文本编码器质量"
    },
    {
      "id": "M056",
      "name": "Dual-Modality Text-Frequency ∩ Hierarchical-Image-Cluster Curation（文本频次×层级视觉聚类双模态数据筛选）",
      "sourcePaper": "P024",
      "category": "四、数据、对齐、Agent 与系统",
      "io": "大规模原始图文对池 LVTD-2.3B -> 均衡高信息图文子集 (650M/epoch)",
      "problem": "取 MetaCLIP 文本平衡（900M）与 3 级层级 k-means 视觉聚类平衡（1.5B）之交集，同时消除双模态长尾偏差",
      "plugAndPlay": "中",
      "assumptions": "全量运行需大算力离线聚类；轻量化平衡原则可直接迁入工业图文/合成样本池构建"
    },
    {
      "id": "M057",
      "name": "Non-Rectangular Multi-Scale Sliding-Window + K-Means Segmentation Smoothing（非矩形多尺度滑窗与 K-Means 语义平滑推理）",
      "sourcePaper": "P024",
      "category": "五、其他跨领域机制",
      "io": "高分辨率原图 I + 冻结 dino.txt 模型 + 类别文本 -> 高分辨率密集分割图",
      "problem": "~800 次非矩形多尺度裁剪（1%/10%/100% 面积，40 visits/px）聚合特征后再以 k=32 聚类中心零样本打标",
      "plugAndPlay": "高",
      "assumptions": "单张 A100 耗时约 10s/图，不适于在线质检；追求速度应替换为 P008 M018 JAFAR"
    }
  ],
  "reports": [
    {
      "id": "2027-01-01",
      "file": "daily-ideas/2027-01-01.md",
      "date": "2027-01-01",
      "dayIndex": 8,
      "title": "每日计算机论文 Idea 报告 · 2027-01-01（Day 8）",
      "summary": "今日三篇分别聚焦**通用语义对应（MARCO, CVPR 2026 Oral）**、**协同显著性提示微调（VCP, CVPR 2025）**与**DINOv2 图文像素级对齐（`dino.txt`, CVPR 2025）**。整体呈**「局部模块可迁移」**：拒绝强拼三合一缝合怪，但 `P022 × P024` 共享同源 `DINOv2 ViT-L/14` 骨架可深度互补，且三篇共同强化了**“冻结强骨干 + 极轻量旁路/锚点扩散”**范式，并与历史知识库中的异常检测、高清上采样及活跃主线产生了极强的跨日化学反应。最推荐优先落地验证的是零训练、直接复用现有特征缓存的 **Idea 1（`FreqCon-DualRef`）**，以及升级 `running` 主线的 **Idea 2（`PromptINP-Dinomaly`）**。",
      "verdict": "`局部模块可迁移`（三篇任务目标不同且 `P023` 基于 `SegFormer` 而 `P022`/`P024` 基于 `DINOv2 ViT-L/14`，不建议强行三合一拼装；但 `P022 × P024` 同源骨干可直接串联协同，且三篇的轻量化设计可精准补强历史知识库的多条主线与开放问题）。",
      "newPapers": [
        "P022",
        "P023",
        "P024"
      ],
      "reusedPapers": [
        "P001",
        "P002",
        "P003",
        "P008",
        "P009",
        "P013",
        "P014",
        "P015",
        "P016",
        "P017",
        "P019",
        "P020",
        "P021"
      ],
      "ideasCount": 5,
      "ideas": [
        {
          "key": "2027-01-01#idea-1",
          "reportDate": "2027-01-01",
          "index": 1,
          "title": "`FreqCon-DualRef`（频域高频共识保护锁驱动的双参照 AnomalyDINO）",
          "badges": [
            "现有基线快验证",
            "跨日联动"
          ],
          "lineage": "主干复用 `★` 收藏 `2026-12-29#idea-1`（AnomalyDINO `DINOv2-S/14 224px` + `P013` `M031` 跨图稀有度 + `P015` `M036` 图内正常原型）+ 融入今日 **`P023`**（`M053` 组内 Top-k 共识种子思路 + `M054` FFT 高频提示）+ 历史 **`P002`**（`M006` 正常验证集 Z-Score 校准）。",
          "motivation": "双参照（跨图稀有度 + 图内原型）在抑制多晶硅正常晶粒误报时，仍存在一个微妙风险——**极其细微且局部对比度弱的真裂纹**若与周围背景特征接近，可能被双参照误判为“疑似正常”而遭到分数压制；与此同时，正常晶粒边界虽然在图像上也具高频响应，但它们在**正常电池片组内高频重复出现（高共识）**，而真裂纹恰恰具有**高 FFT 局部高频能量 + 低组内正常共识**的双重签名。",
          "mermaid": "flowchart LR\n    I[\"ELPV / UCF-EL 原图与特征缓存\"] --> D[\"双参照主干 (AnomalyDINO + M031 + M036)\"]\n    I --> F[\"FFT 局部高频能量图 (P023 / M054)\"]\n    I --> C[\"正常参考组 Top-k 共识种子 (P023 / M053)\"]\n    F --> L{\"高频 + 低共识保护锁\"}\n    C --> L\n    D --> CAL[\"Z-Score 校准与受限抑噪门控 (P002 / M006)\"]\n    L -->|\"触发保护: 禁止抑噪\"| CAL\n    L -->|\"高共识纹理: 允许抑噪\"| CAL\n    CAL --> O[\"校准后异常图与图像分数\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（把 FFT 与组共识耦合为非对称抑噪保护锁，切中双参照误杀微裂纹痛点）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（零训练、直接复用现有 S/14 缓存，一天内可跑完消融）"
            },
            {
              "label": "算力/资源需求",
              "value": "低（CPU 或任意单卡）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "FFT 对成像噪声与栅线边缘同样敏感 → 先做栅线周期频率带通滤除，并在独立开发集用 `M006` Z-Score 标定锁阈值。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P013",
            "P015",
            "P023"
          ],
          "referencedModules": [
            "M006",
            "M031",
            "M036",
            "M053",
            "M054"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干复用 `★` 收藏 `2026-12-29#idea-1`（AnomalyDINO `DINOv2-S/14 224px` + `P013` `M031` 跨图稀有度 + `P015` `M036` 图内正常原型）+ 融入今日 **`P023`**（`M053` 组内 Top-k 共识种子思路 + `M054` FFT 高频提示）+ 历史 **`P002`**（`M006` 正常验证集 Z-Score 校准）。\n- **实验基础定位**：`复用现有基线`（零训练，直接读取现有 `DINOv2-S/14 224px` Poly 特征缓存与 ELPV / UCF-EL 原图，仅增加数十行轻量 NumPy/PyTorch FFT 高频能量与组共识保护锁脚本；单卡/CPU 均可分钟级跑通）。\n- **目标痛点与动机**：双参照（跨图稀有度 + 图内原型）在抑制多晶硅正常晶粒误报时，仍存在一个微妙风险——**极其细微且局部对比度弱的真裂纹**若与周围背景特征接近，可能被双参照误判为“疑似正常”而遭到分数压制；与此同时，正常晶粒边界虽然在图像上也具高频响应，但它们在**正常电池片组内高频重复出现（高共识）**，而真裂纹恰恰具有**高 FFT 局部高频能量 + 低组内正常共识**的双重签名。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"ELPV / UCF-EL 原图与特征缓存\"] --> D[\"双参照主干 (AnomalyDINO + M031 + M036)\"]\n    I --> F[\"FFT 局部高频能量图 (P023 / M054)\"]\n    I --> C[\"正常参考组 Top-k 共识种子 (P023 / M053)\"]\n    F --> L{\"高频 + 低共识保护锁\"}\n    C --> L\n    D --> CAL[\"Z-Score 校准与受限抑噪门控 (P002 / M006)\"]\n    L -->|\"触发保护: 禁止抑噪\"| CAL\n    L -->|\"高共识纹理: 允许抑噪\"| CAL\n    CAL --> O[\"校准后异常图与图像分数\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 不是把 FFT 高频图当作额外异常分支直接相加（那样会把多晶正常晶界全部误报为缺陷，见 `P023` 模块限制），而是把 `M053` 的“组内共识”与 `M054` 的“FFT 高频能量”耦合为**非对称保护锁（Asymmetric Protection Lock）**：**只有“高共识晶粒高频”才允许被双参照抑噪，而“高 FFT 高频 + 低组内共识”的疑似细裂纹会被硬性锁定保留原高分**，直接解决了双参照“抑噪误伤微裂纹”与 FFT“高频误报晶界”的互斥难题。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：ELPV（固定组件 ID 分组划分，防同组件泄漏）+ UCF-EL（像素级细裂纹定位验证）。\n  - **对照基线**：原始 AnomalyDINO（`94.05%` 历史基线作参照）、`DualRef-RareINP`（`2026-12-29#idea-1` 原版无保护锁）。\n  - **关键指标**：Image AUROC、AP、FPR@95TPR、**细裂纹 Recall / 漏检数**、Pixel AUROC 与 AUPRO、额外推理耗时（ms/图）。\n  - **核心消融组**：(1) 仅 AnomalyDINO；(2) 双参照无锁；(3) 双参照 + 直接加 FFT 分数（预期晶粒误报暴升）；(4) 双参照 + 仅高频保护锁（无共识）；(5) **完整 `FreqCon-DualRef`（高频 + 低共识保护锁）**；(6) 同尺寸随机参考对照排除样本量增益。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把 FFT 与组共识耦合为非对称抑噪保护锁，切中双参照误杀微裂纹痛点） | ⭐⭐⭐⭐⭐（零训练、直接复用现有 S/14 缓存，一天内可跑完消融） | 低（CPU 或任意单卡） | FFT 对成像噪声与栅线边缘同样敏感 → 先做栅线周期频率带通滤除，并在独立开发集用 `M006` Z-Score 标定锁阈值。 |"
        },
        {
          "key": "2027-01-01#idea-2",
          "reportDate": "2027-01-01",
          "index": 2,
          "title": "`PromptINP-Dinomaly`（共识与频域提示早注冻结编码器的 INP-SoftDinomaly）",
          "badges": [
            "跨日联动",
            "活跃主线升级"
          ],
          "lineage": "直接升级网页端 `running` 活跃主线 `2026-12-29#idea-3`（**`P001`** `M001` 噪声瓶颈 + **`P015`** `M036` INP 提取器 / `M037` 去残差 ReLU 解码器 / `M038` 软挖掘损失）+ 融入今日 **`P023`**（`M053` CPG 共识提示生成 + `M054` CPD 自适应 MLP 分发）+ 历史 **`P021`**（`M050` 反相 VPK 抗污染门控）。",
          "motivation": "当前 `INP-SoftDinomaly` 仍停留在 `P023` 指出的经典三阶段盲区——“先冻结编码 → 再提取正常原型 INP → 最后解码重建”。**编码器在前半程毫无正常共识与高频边界指引**，遇到与多晶背景对比微弱的细裂纹时，异常信号在进入解码器之前就已经被粗粒度注意力平均稀释；同时若待测图含较明显缺陷，直接从待测图提取的原型种子可能混入异常。",
          "mermaid": "flowchart LR\n    I[\"待测图 + 正常参考小批\"] --> E1[\"冻结 DINOv2-R 前段编码块\"]\n    E1 --> VPK[\"反相 VPK 抗污染掩膜 (P021 / M050)\"]\n    E1 --> CPG[\"CPG 共识种子提取 (P023 / M053)\"]\n    VPK --> CPG\n    I --> FFT[\"FFT 高频手工提示 (P023 / M054)\"]\n    CPG --> CPD[\"CPD 自适应 MLP 早注分发 (P023 / M054)\"]\n    FFT --> CPD\n    CPD --> E2[\"冻结 DINOv2-R 后段编码块\"]\n    E2 --> NB[\"噪声瓶颈 + 去残差 INP 解码 (P001 / M001 + P015 / M037)\"]\n    NB --> L[\"软挖掘重建误差与异常图 (P015 / M038)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（首次将 VCP 的编码-共识双向交互迁移进无监督异常检测并结合反相 VPK 净化）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（仅增 `<3M` 可调参数，直接复用 `INP-SoftDinomaly` 代码主干）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（单卡 RTX 3090 可训练，`bs=1` 推理轻量）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "训练期若提示模块容量过大可能“绕过瓶颈”产生恒等映射 → 严格限制缩减比（如 `r=8`）并保留 `M001` 随机失活噪声瓶颈。"
            }
          ],
          "referencedPapers": [
            "P001",
            "P015",
            "P021",
            "P023"
          ],
          "referencedModules": [
            "M001",
            "M036",
            "M037",
            "M038",
            "M050",
            "M053",
            "M054"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：直接升级网页端 `running` 活跃主线 `2026-12-29#idea-3`（**`P001`** `M001` 噪声瓶颈 + **`P015`** `M036` INP 提取器 / `M037` 去残差 ReLU 解码器 / `M038` 软挖掘损失）+ 融入今日 **`P023`**（`M053` CPG 共识提示生成 + `M054` CPD 自适应 MLP 分发）+ 历史 **`P021`**（`M050` 反相 VPK 抗污染门控）。\n- **实验基础定位**：`复用现有训练主线（轻量扩展）`（在活跃主线 `INP-SoftDinomaly` 的冻结 `DINOv2-R` 编码器旁路挂载 `<3M` 可调提示参数，保留原解码与损失管线；单卡 RTX 3090 可训练，无需从头预训练骨干）。\n- **目标痛点与动机**：当前 `INP-SoftDinomaly` 仍停留在 `P023` 指出的经典三阶段盲区——“先冻结编码 → 再提取正常原型 INP → 最后解码重建”。**编码器在前半程毫无正常共识与高频边界指引**，遇到与多晶背景对比微弱的细裂纹时，异常信号在进入解码器之前就已经被粗粒度注意力平均稀释；同时若待测图含较明显缺陷，直接从待测图提取的原型种子可能混入异常。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图 + 正常参考小批\"] --> E1[\"冻结 DINOv2-R 前段编码块\"]\n    E1 --> VPK[\"反相 VPK 抗污染掩膜 (P021 / M050)\"]\n    E1 --> CPG[\"CPG 共识种子提取 (P023 / M053)\"]\n    VPK --> CPG\n    I --> FFT[\"FFT 高频手工提示 (P023 / M054)\"]\n    CPG --> CPD[\"CPD 自适应 MLP 早注分发 (P023 / M054)\"]\n    FFT --> CPD\n    CPD --> E2[\"冻结 DINOv2-R 后段编码块\"]\n    E2 --> NB[\"噪声瓶颈 + 去残差 INP 解码 (P001 / M001 + P015 / M037)\"]\n    NB --> L[\"软挖掘重建误差与异常图 (P015 / M038)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P023` 为 CoSOD 设计的“编码-共识即时交互”范式**重构为“编码-正常共识双向增强”**：用 `P021 M050` 的**反相 VPK**（屏蔽图内孤立异常 Patch）净化 `M053` 的共识种子，再与 FFT 高频特征一起由 `M054` 的 Adaptive MLP 提前注入冻结编码器中后层。如此，**正常区域被共识引导聚拢得更紧致，而微裂纹高频异常在进入 `M001/M037` 重建瓶颈前就被刻意“保留且放大”**，突破后置解码无法恢复丢失特征的物理天花板。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：MVTec-AD（多类与 4-shot）、VisA、Real-IAD，并迁移至 UCF-EL 与 ELPV 组件分组协议。\n  - **对照基线**：`P001` Dinomaly、`P015` INP-Former、当前活跃主线 `INP-SoftDinomaly`（无早注提示）。\n  - **关键指标**：I-AUROC / I-AP / I-F1、P-AUROC / P-AP / **AUPRO**、可调参数量（M）、单图显存与吞吐（FPS）。\n  - **核心消融组**：(1) 无早注 `INP-SoftDinomaly`；(2) 仅早注 `P_Em`（等价 VPT/AdaptFormer）；(3) 早注 `P_Em + FFT`（无共识）；(4) 早注 `CPG + CPD`（无反相 VPK 净化）；(5) **完整 `PromptINP-Dinomaly`**；(6) 验证 Table 3 式 `Share / Unshare / Adaptive MLP` 参数效率权衡。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（首次将 VCP 的编码-共识双向交互迁移进无监督异常检测并结合反相 VPK 净化） | ⭐⭐⭐⭐☆（仅增 `<3M` 可调参数，直接复用 `INP-SoftDinomaly` 代码主干） | 中（单卡 RTX 3090 可训练，`bs=1` 推理轻量） | 训练期若提示模块容量过大可能“绕过瓶颈”产生恒等映射 → 严格限制缩减比（如 `r=8`）并保留 `M001` 随机失活噪声瓶颈。 |"
        },
        {
          "key": "2027-01-01#idea-3",
          "reportDate": "2027-01-01",
          "index": 3,
          "title": "`JAFAR-DinoTxt-AD`（亚像素无滑窗开放词表 DINOv2-Text 统一分割与异常检测）",
          "badges": [
            "跳出导读",
            "新基线探索"
          ],
          "lineage": "今日 **`P024`**（`M055` 冻结 DINOv2 双块拼接对齐，刻意弃用超慢的 `M057` 滑窗）+ 历史 **`P008`**（`M018` JAFAR 0.7M 无 Value 凸组合上采样器）+ 历史 **`P009`**（`M020` 作用域相关掩膜 / `M021` DINO 低温相关性重构）+ 可插拔历史 **`P017`**（`M041` 复合正交细粒度异常提示思路）与呼应 `★` 收藏 `JAFAR-DiffDual`。",
          "motivation": "当前零样本/开放词表异常检测（如 FAPrompt / RareCLIP）全部建立在 **CLIP** 空间上，导致语言提示定位模糊、无法与 **DINOv2** 视觉最近邻检索共享同一特征度量空间；而今日的 `P024`（`dino.txt`）虽然打通了 DINOv2 与文本，却暴露出两大硬伤（Sec. 4.5）：(1) 为提分辨率引入的 800-crop 滑窗 `M057` 单张 A100 耗时高达 **10 秒**；(2) ADE20K 原始 `20.6 mIoU` 距 Oracle GT 掩膜上限 `38.9 mIoU` 差距巨大，主因是**上下文语义溢出**与粗网格混叠。",
          "mermaid": "flowchart LR\n    I[\"高分辨率原图 I\"] --> DT[\"冻结 dino.txt 视觉分支 (P024 / M055)\"]\n    T[\"细粒度正常/缺陷文本 (P017 / M041 思路)\"] --> TE[\"dino.txt 文本分支后半段 (P024 / M055)\"]\n    DT -->|\"低清 patch 特征 (保留 RoPE)\"| JF[\"JAFAR 0.7M 凸组合上采样 (P008 / M018)\"]\n    I --> JF\n    JF --> SR[\"作用域掩膜与 DINO Q+K 重构 (P009 / M020 + M021)\"]\n    SR --> DOT[\"统一 DINOv2 空间像素点乘与视觉检索融合\"]\n    TE --> DOT\n    DOT --> O[\"亚像素开放词表分割图 / 零样本异常热力图\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（用凸组合上采样+作用域重构终结 CLIP/DINO 双空间割裂并提速 500×）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（全程免训练 `torch.hub` 可直载，需新建 `ViT-L/14` 推理脚本）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（单卡 RTX 3090 可跑；先在 `56²/112²` 起步控显存）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "`dino.txt` 预训练偏向自然场景且无微缺陷词对齐（且文本 MTEB 低 CLIP 4.2%）→ 在工业端使用 `P002 M004` 描述性词表并做双分支验证，若 JAFAR 权重仅发布于基础 DINOv2-L 而非 reg4-dinotxt 变体，先验证线性投影兼容性。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P008",
            "P009",
            "P017",
            "P024"
          ],
          "referencedModules": [
            "M004",
            "M018",
            "M020",
            "M021",
            "M041",
            "M055",
            "M057"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：今日 **`P024`**（`M055` 冻结 DINOv2 双块拼接对齐，刻意弃用超慢的 `M057` 滑窗）+ 历史 **`P008`**（`M018` JAFAR 0.7M 无 Value 凸组合上采样器）+ 历史 **`P009`**（`M020` 作用域相关掩膜 / `M021` DINO 低温相关性重构）+ 可插拔历史 **`P017`**（`M041` 复合正交细粒度异常提示思路）与呼应 `★` 收藏 `JAFAR-DiffDual`。\n- **实验基础定位**：`需新建基线探索（低门槛免训练推理）`（可直接通过 `torch.hub` 加载官方 `dinov2_vitl14_reg4_dinotxt_tet1280d20h24l` 与 JAFAR 权重；**注意 `ViT-L/14` 与现有 `S/14` 缓存不互通**，但推理完全免训练，单卡 RTX 3090 可直接验证）。\n- **目标痛点与动机**：当前零样本/开放词表异常检测（如 FAPrompt / RareCLIP）全部建立在 **CLIP** 空间上，导致语言提示定位模糊、无法与 **DINOv2** 视觉最近邻检索共享同一特征度量空间；而今日的 `P024`（`dino.txt`）虽然打通了 DINOv2 与文本，却暴露出两大硬伤（Sec. 4.5）：(1) 为提分辨率引入的 800-crop 滑窗 `M057` 单张 A100 耗时高达 **10 秒**；(2) ADE20K 原始 `20.6 mIoU` 距 Oracle GT 掩膜上限 `38.9 mIoU` 差距巨大，主因是**上下文语义溢出**与粗网格混叠。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"高分辨率原图 I\"] --> DT[\"冻结 dino.txt 视觉分支 (P024 / M055)\"]\n    T[\"细粒度正常/缺陷文本 (P017 / M041 思路)\"] --> TE[\"dino.txt 文本分支后半段 (P024 / M055)\"]\n    DT -->|\"低清 patch 特征 (保留 RoPE)\"| JF[\"JAFAR 0.7M 凸组合上采样 (P008 / M018)\"]\n    I --> JF\n    JF --> SR[\"作用域掩膜与 DINO Q+K 重构 (P009 / M020 + M021)\"]\n    SR --> DOT[\"统一 DINOv2 空间像素点乘与视觉检索融合\"]\n    TE --> DOT\n    DOT --> O[\"亚像素开放词表分割图 / 零样本异常热力图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 三个模块精确咬合互救：`P008 M018` 的**无 Value 凸组合特性**既严守 `dino.txt` 已对齐好的 `patch ↔ text_half` 度量空间（零微调零域偏移！），又以 ~16ms（`224²` 仅 1.1GB，若 `56²` 仅 4ms）取代 ~10s 的 `M057` 滑窗实现 **>500× 提速**；随后 `P009 M020/M021` 切断跨物体语义泄漏，直取 `dino.txt` Sec. 4.5 指出的 `20.6 → 38.9 mIoU` 巨大鸿沟；最终首次在同一 DINOv2 空间无缝统一“语言语义证据”与“视觉检索证据”。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：(a) 开放词表分割验证 ADE20K / Cityscapes / VOC（对照 `dino.txt` Table 6）；(b) 零样本/少样本异常定位验证 MVTec-AD / VisA / UCF-EL（注意先检查 `dino.txt` 对细裂纹文本的响应上限，避免类名称模糊）。\n  - **对照基线**：原生 `dino.txt`（单尺度）、`HR(dino.txt)`（`M057` 800-crop 滑窗）、CLIP+MaskCLIP+JAFAR（`P008` Table 3 基线）。\n  - **关键指标**：分割 mIoU、单图耗时（ms/图）与峰值显存（GB）；异常检测 I-AUROC / P-AUROC / **AUPRO / P-AP**。\n  - **核心消融组**：(1) 原生 `dino.txt`；(2) 双线性插值上采样；(3) `dino.txt + M057` 滑窗；(4) `dino.txt + JAFAR`（先证凸组合保留对齐并提速 >500×）；(5) **`dino.txt + JAFAR + M020/M021` 作用域软约束**。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（用凸组合上采样+作用域重构终结 CLIP/DINO 双空间割裂并提速 500×） | ⭐⭐⭐⭐☆（全程免训练 `torch.hub` 可直载，需新建 `ViT-L/14` 推理脚本） | 中（单卡 RTX 3090 可跑；先在 `56²/112²` 起步控显存） | `dino.txt` 预训练偏向自然场景且无微缺陷词对齐（且文本 MTEB 低 CLIP 4.2%）→ 在工业端使用 `P002 M004` 描述性词表并做双分支验证，若 JAFAR 权重仅发布于基础 DINOv2-L 而非 reg4-dinotxt 变体，先验证线性投影兼容性。 |"
        },
        {
          "key": "2027-01-01#idea-4",
          "reportDate": "2027-01-01",
          "index": 4,
          "title": "`TextAnchor-MARCO`（开放词表自锚定的无关键点稠密语义对应学习）",
          "badges": [
            "自由发散",
            "顶会潜力"
          ],
          "lineage": "今日 **`P022`**（`M051` 退火高斯 RBF 损失 + `M052` MNN+Delaunay 逐三角仿射稠密流与 BIC 锚定自蒸馏）+ 今日 **`P024`**（`M055` 同源 `DINOv2 ViT-L/14` 像素级开放词表图文对齐）+ 历史 **`P003`**（`M007` 未归一化双向互惠峰值置信）+ 历史 **`P002`**（`M004` 离线部件词表生成思路）。",
          "motivation": "`P022`（MARCO, CVPR 2026 Oral）在论文结语 Sec. 5 中**亲口指出了自身最大的未解天花板**——虽然 `M052` 将不足 20 个关键点扩展为 ~13k 条稠密伪对应，但 BIC 运动一致簇过滤**仍必须依赖人工标注的成对 GT 关键点 $(p_i^s, p_i^t)$**！这导致模型无法扩展到海量无关键点标注的互联网图像对，也限制了对 MP-100 中 `table (23.9)` 等对称/歧义类别的语义消歧能力。",
          "mermaid": "flowchart LR\n    P[\"无关键点标注图像对 (Is, It)\"] --> M4[\"离线部件词表生成 (P002 / M004)\"]\n    M4 --> DT[\"同源 dino.txt 像素语义对齐 (P024 / M055)\"]\n    P --> DT\n    DT --> ANC[\"语义部件质心伪锚点 + 双向互惠置信过滤 (P003 / M007)\"]\n    P --> EMA[\"MARCO EMA 教师特征 (P022)\"]\n    EMA --> DEL[\"MNN + Delaunay 稠密流与 BIC 聚类 (P022 / M052)\"]\n    ANC -->|\"零人工 GT 语义锚点\"| DEL\n    DEL --> STU[\"学生适配与退火高斯 RBF 监督 (P022 / M051)\"]\n    STU --> O[\"无关键点标注通用稠密对应模型\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（直击 CVPR 2026 Oral 结语钦定的核心未来工作，具备独立顶会论文潜力）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐☆☆（需整合 `visinf/MARCO` 与 `dinov2` 官方仓并设计自动部件词表缓存）"
            },
            {
              "label": "算力/资源需求",
              "value": "中至高（单卡 4090/3090 可做 SPair 级验证；大尺度扩张需多卡）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "`dino.txt` 对“左/右”镜像对称部件同样可能混淆 → 结合 `P022` Delaunay 几何拓扑一致性与 `M007` 双向互惠置信双滤，仅保留高唯一性语义锚点。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P003",
            "P022",
            "P024"
          ],
          "referencedModules": [
            "M004",
            "M007",
            "M051",
            "M052",
            "M055"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：今日 **`P022`**（`M051` 退火高斯 RBF 损失 + `M052` MNN+Delaunay 逐三角仿射稠密流与 BIC 锚定自蒸馏）+ 今日 **`P024`**（`M055` 同源 `DINOv2 ViT-L/14` 像素级开放词表图文对齐）+ 历史 **`P003`**（`M007` 未归一化双向互惠峰值置信）+ 历史 **`P002`**（`M004` 离线部件词表生成思路）。\n- **实验基础定位**：`需新建基线探索（纯学术顶会方向）`（脱离当前工业检测项目束缚，直接基于 `visinf/MARCO` 与 `facebookresearch/dinov2` 官方代码仓构建；两者同为 `DINOv2 ViT-L/14`，可免去双编码器冗余，单卡 RTX 4090/3090 上 10 epochs 训练可验证）。\n- **目标痛点与动机**：`P022`（MARCO, CVPR 2026 Oral）在论文结语 Sec. 5 中**亲口指出了自身最大的未解天花板**——虽然 `M052` 将不足 20 个关键点扩展为 ~13k 条稠密伪对应，但 BIC 运动一致簇过滤**仍必须依赖人工标注的成对 GT 关键点 $(p_i^s, p_i^t)$**！这导致模型无法扩展到海量无关键点标注的互联网图像对，也限制了对 MP-100 中 `table (23.9)` 等对称/歧义类别的语义消歧能力。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    P[\"无关键点标注图像对 (Is, It)\"] --> M4[\"离线部件词表生成 (P002 / M004)\"]\n    M4 --> DT[\"同源 dino.txt 像素语义对齐 (P024 / M055)\"]\n    P --> DT\n    DT --> ANC[\"语义部件质心伪锚点 + 双向互惠置信过滤 (P003 / M007)\"]\n    P --> EMA[\"MARCO EMA 教师特征 (P022)\"]\n    EMA --> DEL[\"MNN + Delaunay 稠密流与 BIC 聚类 (P022 / M052)\"]\n    ANC -->|\"零人工 GT 语义锚点\"| DEL\n    DEL --> STU[\"学生适配与退火高斯 RBF 监督 (P022 / M051)\"]\n    STU --> O[\"无关键点标注通用稠密对应模型\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - `P022` 的核心瓶颈是“没有 GT 锚点就无法区分**一致但错误**的对称运动簇（例如左翼映射到右翼）”，而纯视觉 MNN 自己无法打破对称歧义（`Table 4` 证纯 MNN `52.5` 反低于冻结基线 `54.9`）。同源 `P024`（`dino.txt`）恰好能提供**具备全局与部位语义区分力的文本锚点**（如 `left/front wheel`、`head`、`handle`），再叠加 `P003 M007` 未归一化双向互惠峰值置信滤除低质量质心，**首次让 MARCO 的流锚定自蒸馏彻底摆脱人工关键点标注，形成自闭环的 Web 规模稠密对应学习引擎**。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：在 **SPair-71k**（屏蔽 GT 关键点仅用图像对！）、**AP-10K** 与 **MP-100** 未见类/未见关键点上评估。\n  - **对照基线**：完全无监督的 `DINOv2+NN`、`SD+DINOv2`、`DIY-SC`，以及强监督上限原版 `MARCO`（`87.2 / 67.5`）。\n  - **关键指标**：SPair-71k / AP-10K / SPair-U / MP-100 的 **`PCK@0.01 / @0.05 / @0.10`**，伪锚点命中率与噪声估计（复现 `MARCO` Table 9 高斯扰动测试）。\n  - **核心消融组**：(1) 无 GT 锚点纯 MNN + Delaunay（验证对称坍缩）；(2) 仅 `dino.txt` 质心伪锚点；(3) `dino.txt` + `M007` 双向互惠置信过滤；(4) **全量 `TextAnchor-MARCO`（无监督训练 + 10% 少样本 GT 混合微调对照上限）**。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（直击 CVPR 2026 Oral 结语钦定的核心未来工作，具备独立顶会论文潜力） | ⭐⭐⭐☆☆（需整合 `visinf/MARCO` 与 `dinov2` 官方仓并设计自动部件词表缓存） | 中至高（单卡 4090/3090 可做 SPair 级验证；大尺度扩张需多卡） | `dino.txt` 对“左/右”镜像对称部件同样可能混淆 → 结合 `P022` Delaunay 几何拓扑一致性与 `M007` 双向互惠置信双滤，仅保留高唯一性语义锚点。 |"
        },
        {
          "key": "2027-01-01#idea-5",
          "reportDate": "2027-01-01",
          "index": 5,
          "title": "`FlowWarp-HETMM`（非刚性稠密对应形变对齐的无训练工业异常检测）",
          "badges": [
            "反直觉突破",
            "跨界迁移"
          ],
          "lineage": "今日 **`P022`**（预训练单骨干 MARCO `×4` 亚 Patch 特征 + `M052` Delaunay 逐三角仿射稠密流）+ 历史 **`P019`**（`M045` 双向互匹配 ATMM + `M046` PTS 困难正常边界压缩）+ 历史 **`P014`**（`M035` 网格码本 KL 语义对齐参考预选）+ 历史 **`P020`**（`M047` 长尾无监督保护）+ 历史 **`P016`**（`M039` 零阈值 Sparsemax 稀疏字典查询）。",
          "motivation": "传统模板匹配工业异常检测（如 `P019` HETMM）有一个几乎没人质疑的默认前提——**“待测件与正常模板在空间上刚性对齐，只需在固定 $n\\times m$ 搜索窗里暴力找最近邻”**。一旦遇到柔性线缆弯曲、零件轻微旋转/透视偏移、或多视角姿态变化（Real-IAD、MVTec cable/screw/hazelnut、MVTec LOCO），大搜索窗会严重稀释异常并放过微小错位，而原生 ViT 的粗网格又让 `P019` Table 12 的 PRO 暴跌至 `88.7%`（vs CNN `96.4%`）。",
          "mermaid": "flowchart LR\n    Q[\"非刚性/多视角待测件 Q\"] --> KL[\"语义对齐参考预选 + 长尾保护 (P014 / M035 + P020 / M047)\"]\n    KL --> MF[\"预训练 MARCO ×4 亚 Patch 特征 (P022)\"]\n    Q --> MF\n    MF --> WARP[\"MNN + Delaunay 分段仿射流对齐 (P022 / M052)\"]\n    WARP -->|\"对齐后模板特征 T_warped\"| ATM[\"极小窗双向互匹配 (P019 / M045 + P016 / M039)\"]\n    MF --> ATM\n    WARP -->|\"流场雅可比畸变图\"| FUSE[\"外观双残差 + 几何撕裂联合异常分\"]\n    ATM --> FUSE\n    FUSE --> O[\"抗形变结构与逻辑异常热力图\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（跨界反转刚性模板假设，将 Delaunay 流扭曲与雅可比撕裂引入免训练工业 AD）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐☆☆（`MARCO` 与 `HETMM` 均免训练开源，但 Delaunay 扭曲与雅可比计算需小心边界退化）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（单卡 RTX 3090 推理，预计算参考特征可加速）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "**核心风险**：过于自由的非刚性扭曲可能把大面积真实缺陷“对齐抹平” → 强制对局部仿射形变施加平滑正则并**保留雅可比畸变异常分**作为双重兜底，确保“抹平外观残差必然引爆几何畸变”。"
            }
          ],
          "referencedPapers": [
            "P014",
            "P016",
            "P019",
            "P020",
            "P022"
          ],
          "referencedModules": [
            "M035",
            "M039",
            "M045",
            "M046",
            "M047",
            "M052"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：今日 **`P022`**（预训练单骨干 MARCO `×4` 亚 Patch 特征 + `M052` Delaunay 逐三角仿射稠密流）+ 历史 **`P019`**（`M045` 双向互匹配 ATMM + `M046` PTS 困难正常边界压缩）+ 历史 **`P014`**（`M035` 网格码本 KL 语义对齐参考预选）+ 历史 **`P020`**（`M047` 长尾无监督保护）+ 历史 **`P016`**（`M039` 零阈值 Sparsemax 稀疏字典查询）。\n- **实验基础定位**：`需新建基线探索（跨界免训练推理）`（直接 `torch.hub.load(\"visinf/MARCO\", \"marco\")` 提取亚 Patch 特征与稠密流，全程零训练，`MARCO` 官方 `8.30 FPS @ 840p`；**目标场景刻意跳出刚性齐整的光伏片**，主攻柔性/旋转/视角变化剧烈的工业与逻辑异常数据集）。\n- **目标痛点与动机**：传统模板匹配工业异常检测（如 `P019` HETMM）有一个几乎没人质疑的默认前提——**“待测件与正常模板在空间上刚性对齐，只需在固定 $n\\times m$ 搜索窗里暴力找最近邻”**。一旦遇到柔性线缆弯曲、零件轻微旋转/透视偏移、或多视角姿态变化（Real-IAD、MVTec cable/screw/hazelnut、MVTec LOCO），大搜索窗会严重稀释异常并放过微小错位，而原生 ViT 的粗网格又让 `P019` Table 12 的 PRO 暴跌至 `88.7%`（vs CNN `96.4%`）。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"非刚性/多视角待测件 Q\"] --> KL[\"语义对齐参考预选 + 长尾保护 (P014 / M035 + P020 / M047)\"]\n    KL --> MF[\"预训练 MARCO ×4 亚 Patch 特征 (P022)\"]\n    Q --> MF\n    MF --> WARP[\"MNN + Delaunay 分段仿射流对齐 (P022 / M052)\"]\n    WARP -->|\"对齐后模板特征 T_warped\"| ATM[\"极小窗双向互匹配 (P019 / M045 + P016 / M039)\"]\n    MF --> ATM\n    WARP -->|\"流场雅可比畸变图\"| FUSE[\"外观双残差 + 几何撕裂联合异常分\"]\n    ATM --> FUSE\n    FUSE --> O[\"抗形变结构与逻辑异常热力图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - **反直觉翻转**：把“扩大匹配搜索窗容忍形变”彻底反转成**“先用语义对应把模板非刚性扭曲对齐到待测件真实几何表面，再在极小窗口（如 `1×1` 或 `3×3`）执行双向互匹配”**！同时引发三重化学反应：(1) `MARCO` 的 `×4` 亚 Patch 特征直接修复 `P019` Table 12 原生 ViT 的 PRO 定位短板；(2) 外观对齐残差与**稠密流雅可比行列式/折叠畸变图**天然互补——正常弯曲产生平滑低畸变流，而**断裂/缺件/多余异物**会撕裂局部 Delaunay 三角形并激增雅可比畸变；(3) 保留 `M045` 的双向匹配特性，同时兼得结构与逻辑异常检测。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：MVTec-AD（重点子集 `cable`, `screw`, `hazelnut`, `transistor`）、MVTec LOCO（结构+逻辑异常）、Real-IAD（多视角）。\n  - **对照基线**：原版 `P019` HETMM（`WResNet101` 与 `ViT-B/16`）、`AnomalyDINO`、刚性大窗口 `MARCO+ATMM`（不做形变对齐）。\n  - **关键指标**：Image AUROC、Pixel AUROC、**AUPRO**（重点验证 ViT 特征 PRO 是否从 `~89%` 跃升）、MVTec LOCO 结构/逻辑双分与单图耗时。\n  - **核心消融组**：(1) 原生 DINOv2 + `ATMM`；(2) `MARCO` 特征 + 刚性大窗 `ATMM`（隔离 `×4` 亚 Patch 增益）；(3) **`MARCO` + Delaunay 流对齐 + 极小窗 `ATMM`**；(4) 再叠雅可比畸变能量分支；(5) 叠加 `M039` Sparsemax 替代硬最近邻。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（跨界反转刚性模板假设，将 Delaunay 流扭曲与雅可比撕裂引入免训练工业 AD） | ⭐⭐⭐☆☆（`MARCO` 与 `HETMM` 均免训练开源，但 Delaunay 扭曲与雅可比计算需小心边界退化） | 中（单卡 RTX 3090 推理，预计算参考特征可加速） | **核心风险**：过于自由的非刚性扭曲可能把大面积真实缺陷“对齐抹平” → 强制对局部仿射形变施加平滑正则并**保留雅可比畸变异常分**作为双重兜底，确保“抹平外观残差必然引爆几何畸变”。 |"
        }
      ],
      "bodyMarkdown": "# 每日计算机论文 Idea 报告 · 2027-01-01（Day 8）\n\n> **今日总览**：今日三篇分别聚焦**通用语义对应（MARCO, CVPR 2026 Oral）**、**协同显著性提示微调（VCP, CVPR 2025）**与**DINOv2 图文像素级对齐（`dino.txt`, CVPR 2025）**。整体呈**「局部模块可迁移」**：拒绝强拼三合一缝合怪，但 `P022 × P024` 共享同源 `DINOv2 ViT-L/14` 骨架可深度互补，且三篇共同强化了**“冻结强骨干 + 极轻量旁路/锚点扩散”**范式，并与历史知识库中的异常检测、高清上采样及活跃主线产生了极强的跨日化学反应。最推荐优先落地验证的是零训练、直接复用现有特征缓存的 **Idea 1（`FreqCon-DualRef`）**，以及升级 `running` 主线的 **Idea 2（`PromptINP-Dinomaly`）**。\n\n---\n\n## 一、今日三篇论文速览与模块对比矩阵\n\n| ID | 论文标题 / 简题 | 会议/年份 | 核心领域 | 解决的核心痛点 | 提炼模块 ID | 信息完整度 | 详情笔记 |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n| P022 | MARCO: Navigating the Unseen Space of Semantic Correspondence | CVPR 2026 Oral (arXiv:2604.18267v1) | 语义对应 / 密集匹配 / 自蒸馏 | 稀疏关键点监督致表征坍缩且双编码器（950M）过于沉重 | M051, M052 | Full PDF | [P022 笔记](../knowledge-base/papers/P022_2027-01-01_marco.md) |\n| P023 | Visual Consensus Prompting for Co-Salient Object Detection | CVPR 2025 | 协同显著性检测 / 视觉提示微调 | 传统三阶段 CoSOD 共识无法早注编码器且全量微调伤预训练知识 | M053, M054 | Full PDF | [P023 笔记](../knowledge-base/papers/P023_2027-01-01_vcp.md) |\n| P024 | DINOv2 Meets Text: A Unified Framework for Image- and Pixel-Level Vision-Language Alignment | CVPR 2025 (arXiv:2412.16334v1) | 图文对齐 / 开放词表分割 / 基础模型 | DINOv2 缺语言接口且标准 LiT 对齐 `[CLS]` 毁坏密集像素分割 | M055, M056, M057 | Full PDF | [P024 笔记](../knowledge-base/papers/P024_2027-01-01_dino-txt.md) |\n\n---\n\n## 二、今日三篇组合可行性诊断（Anti-Forcing 评估）\n\n- **总体判定**：`局部模块可迁移`（三篇任务目标不同且 `P023` 基于 `SegFormer` 而 `P022`/`P024` 基于 `DINOv2 ViT-L/14`，不建议强行三合一拼装；但 `P022 × P024` 同源骨干可直接串联协同，且三篇的轻量化设计可精准补强历史知识库的多条主线与开放问题）。\n- **逐对兼容性分析**：\n\n| 论文组合对 | 兼容性评级 | 真互补 / 假拼接说明 | 接口与假设冲突点 |\n| :--- | :--- | :--- | :--- |\n| P022 × P023 | 底层思想可类比 | 两者均证明“冻结主干 + `<5%` 参数旁路”远胜全量微调（MARCO `67.5 vs 43.9`；VCP `0.774 vs 0.740`），且均为“稀疏种子/锚点 → 稠密扩散”。 | 骨干（DINOv2-L/14 vs SegFormer）与监督范式（关键点成对流 vs 组内 CoSOD 掩膜）差异大，不宜直接端到端拼接。 |\n| P022 × P024 | 局部模块可迁移 | **同源 `DINOv2 ViT-L/14` 骨架！** `P024` 像素级开放词表语言锚定可直击 `P022` Sec. 5 遗留的“仍依赖人工 GT 关键点作流簇锚点”瓶颈。 | `P022` 需保留亚 Patch 空间对齐，`P024` 文本编码器 MTEB 略弱（`-4.2%`），需叠加双向互惠置信滤噪。 |\n| P023 × P024 | 局部模块可迁移 | `P023` 的共识调制 FFT 高频提示（`M054`）可弥补 ViT 粗网格高频边缘缺失，`P024` 文本语义可帮 `P023` 摆脱“推理期必须输入同类别图组”约束。 | 需适配 SegFormer 多阶段特征接口与 ViT 柱状特征接口；多晶纹理高频能量并不等价异常，需共识门控。 |\n\n---\n\n## 三、核心创新 Idea 提案\n\n> 每日固定产出 **5 个分层 Idea 提案**，打破输入导读的思维锚定，严守 Anti-Forcing 原则（绝不硬拼凑数）。今日 5 个 Idea 全部显式跨日复用历史知识库资产，并主动避开网页端已放弃的失败方向。\n\n### Idea 1：`FreqCon-DualRef`（频域高频共识保护锁驱动的双参照 AnomalyDINO） `[现有基线快验证 | 跨日联动]`\n\n- **来源血统**：主干复用 `★` 收藏 `2026-12-29#idea-1`（AnomalyDINO `DINOv2-S/14 224px` + `P013` `M031` 跨图稀有度 + `P015` `M036` 图内正常原型）+ 融入今日 **`P023`**（`M053` 组内 Top-k 共识种子思路 + `M054` FFT 高频提示）+ 历史 **`P002`**（`M006` 正常验证集 Z-Score 校准）。\n- **实验基础定位**：`复用现有基线`（零训练，直接读取现有 `DINOv2-S/14 224px` Poly 特征缓存与 ELPV / UCF-EL 原图，仅增加数十行轻量 NumPy/PyTorch FFT 高频能量与组共识保护锁脚本；单卡/CPU 均可分钟级跑通）。\n- **目标痛点与动机**：双参照（跨图稀有度 + 图内原型）在抑制多晶硅正常晶粒误报时，仍存在一个微妙风险——**极其细微且局部对比度弱的真裂纹**若与周围背景特征接近，可能被双参照误判为“疑似正常”而遭到分数压制；与此同时，正常晶粒边界虽然在图像上也具高频响应，但它们在**正常电池片组内高频重复出现（高共识）**，而真裂纹恰恰具有**高 FFT 局部高频能量 + 低组内正常共识**的双重签名。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"ELPV / UCF-EL 原图与特征缓存\"] --> D[\"双参照主干 (AnomalyDINO + M031 + M036)\"]\n    I --> F[\"FFT 局部高频能量图 (P023 / M054)\"]\n    I --> C[\"正常参考组 Top-k 共识种子 (P023 / M053)\"]\n    F --> L{\"高频 + 低共识保护锁\"}\n    C --> L\n    D --> CAL[\"Z-Score 校准与受限抑噪门控 (P002 / M006)\"]\n    L -->|\"触发保护: 禁止抑噪\"| CAL\n    L -->|\"高共识纹理: 允许抑噪\"| CAL\n    CAL --> O[\"校准后异常图与图像分数\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 不是把 FFT 高频图当作额外异常分支直接相加（那样会把多晶正常晶界全部误报为缺陷，见 `P023` 模块限制），而是把 `M053` 的“组内共识”与 `M054` 的“FFT 高频能量”耦合为**非对称保护锁（Asymmetric Protection Lock）**：**只有“高共识晶粒高频”才允许被双参照抑噪，而“高 FFT 高频 + 低组内共识”的疑似细裂纹会被硬性锁定保留原高分**，直接解决了双参照“抑噪误伤微裂纹”与 FFT“高频误报晶界”的互斥难题。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：ELPV（固定组件 ID 分组划分，防同组件泄漏）+ UCF-EL（像素级细裂纹定位验证）。\n  - **对照基线**：原始 AnomalyDINO（`94.05%` 历史基线作参照）、`DualRef-RareINP`（`2026-12-29#idea-1` 原版无保护锁）。\n  - **关键指标**：Image AUROC、AP、FPR@95TPR、**细裂纹 Recall / 漏检数**、Pixel AUROC 与 AUPRO、额外推理耗时（ms/图）。\n  - **核心消融组**：(1) 仅 AnomalyDINO；(2) 双参照无锁；(3) 双参照 + 直接加 FFT 分数（预期晶粒误报暴升）；(4) 双参照 + 仅高频保护锁（无共识）；(5) **完整 `FreqCon-DualRef`（高频 + 低共识保护锁）**；(6) 同尺寸随机参考对照排除样本量增益。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把 FFT 与组共识耦合为非对称抑噪保护锁，切中双参照误杀微裂纹痛点） | ⭐⭐⭐⭐⭐（零训练、直接复用现有 S/14 缓存，一天内可跑完消融） | 低（CPU 或任意单卡） | FFT 对成像噪声与栅线边缘同样敏感 → 先做栅线周期频率带通滤除，并在独立开发集用 `M006` Z-Score 标定锁阈值。 |\n\n---\n\n### Idea 2：`PromptINP-Dinomaly`（共识与频域提示早注冻结编码器的 INP-SoftDinomaly） `[跨日联动 | 活跃主线升级]`\n\n- **来源血统**：直接升级网页端 `running` 活跃主线 `2026-12-29#idea-3`（**`P001`** `M001` 噪声瓶颈 + **`P015`** `M036` INP 提取器 / `M037` 去残差 ReLU 解码器 / `M038` 软挖掘损失）+ 融入今日 **`P023`**（`M053` CPG 共识提示生成 + `M054` CPD 自适应 MLP 分发）+ 历史 **`P021`**（`M050` 反相 VPK 抗污染门控）。\n- **实验基础定位**：`复用现有训练主线（轻量扩展）`（在活跃主线 `INP-SoftDinomaly` 的冻结 `DINOv2-R` 编码器旁路挂载 `<3M` 可调提示参数，保留原解码与损失管线；单卡 RTX 3090 可训练，无需从头预训练骨干）。\n- **目标痛点与动机**：当前 `INP-SoftDinomaly` 仍停留在 `P023` 指出的经典三阶段盲区——“先冻结编码 → 再提取正常原型 INP → 最后解码重建”。**编码器在前半程毫无正常共识与高频边界指引**，遇到与多晶背景对比微弱的细裂纹时，异常信号在进入解码器之前就已经被粗粒度注意力平均稀释；同时若待测图含较明显缺陷，直接从待测图提取的原型种子可能混入异常。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图 + 正常参考小批\"] --> E1[\"冻结 DINOv2-R 前段编码块\"]\n    E1 --> VPK[\"反相 VPK 抗污染掩膜 (P021 / M050)\"]\n    E1 --> CPG[\"CPG 共识种子提取 (P023 / M053)\"]\n    VPK --> CPG\n    I --> FFT[\"FFT 高频手工提示 (P023 / M054)\"]\n    CPG --> CPD[\"CPD 自适应 MLP 早注分发 (P023 / M054)\"]\n    FFT --> CPD\n    CPD --> E2[\"冻结 DINOv2-R 后段编码块\"]\n    E2 --> NB[\"噪声瓶颈 + 去残差 INP 解码 (P001 / M001 + P015 / M037)\"]\n    NB --> L[\"软挖掘重建误差与异常图 (P015 / M038)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P023` 为 CoSOD 设计的“编码-共识即时交互”范式**重构为“编码-正常共识双向增强”**：用 `P021 M050` 的**反相 VPK**（屏蔽图内孤立异常 Patch）净化 `M053` 的共识种子，再与 FFT 高频特征一起由 `M054` 的 Adaptive MLP 提前注入冻结编码器中后层。如此，**正常区域被共识引导聚拢得更紧致，而微裂纹高频异常在进入 `M001/M037` 重建瓶颈前就被刻意“保留且放大”**，突破后置解码无法恢复丢失特征的物理天花板。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：MVTec-AD（多类与 4-shot）、VisA、Real-IAD，并迁移至 UCF-EL 与 ELPV 组件分组协议。\n  - **对照基线**：`P001` Dinomaly、`P015` INP-Former、当前活跃主线 `INP-SoftDinomaly`（无早注提示）。\n  - **关键指标**：I-AUROC / I-AP / I-F1、P-AUROC / P-AP / **AUPRO**、可调参数量（M）、单图显存与吞吐（FPS）。\n  - **核心消融组**：(1) 无早注 `INP-SoftDinomaly`；(2) 仅早注 `P_Em`（等价 VPT/AdaptFormer）；(3) 早注 `P_Em + FFT`（无共识）；(4) 早注 `CPG + CPD`（无反相 VPK 净化）；(5) **完整 `PromptINP-Dinomaly`**；(6) 验证 Table 3 式 `Share / Unshare / Adaptive MLP` 参数效率权衡。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（首次将 VCP 的编码-共识双向交互迁移进无监督异常检测并结合反相 VPK 净化） | ⭐⭐⭐⭐☆（仅增 `<3M` 可调参数，直接复用 `INP-SoftDinomaly` 代码主干） | 中（单卡 RTX 3090 可训练，`bs=1` 推理轻量） | 训练期若提示模块容量过大可能“绕过瓶颈”产生恒等映射 → 严格限制缩减比（如 `r=8`）并保留 `M001` 随机失活噪声瓶颈。 |\n\n---\n\n### Idea 3：`JAFAR-DinoTxt-AD`（亚像素无滑窗开放词表 DINOv2-Text 统一分割与异常检测） `[跳出导读 | 新基线探索]`\n\n- **来源血统**：今日 **`P024`**（`M055` 冻结 DINOv2 双块拼接对齐，刻意弃用超慢的 `M057` 滑窗）+ 历史 **`P008`**（`M018` JAFAR 0.7M 无 Value 凸组合上采样器）+ 历史 **`P009`**（`M020` 作用域相关掩膜 / `M021` DINO 低温相关性重构）+ 可插拔历史 **`P017`**（`M041` 复合正交细粒度异常提示思路）与呼应 `★` 收藏 `JAFAR-DiffDual`。\n- **实验基础定位**：`需新建基线探索（低门槛免训练推理）`（可直接通过 `torch.hub` 加载官方 `dinov2_vitl14_reg4_dinotxt_tet1280d20h24l` 与 JAFAR 权重；**注意 `ViT-L/14` 与现有 `S/14` 缓存不互通**，但推理完全免训练，单卡 RTX 3090 可直接验证）。\n- **目标痛点与动机**：当前零样本/开放词表异常检测（如 FAPrompt / RareCLIP）全部建立在 **CLIP** 空间上，导致语言提示定位模糊、无法与 **DINOv2** 视觉最近邻检索共享同一特征度量空间；而今日的 `P024`（`dino.txt`）虽然打通了 DINOv2 与文本，却暴露出两大硬伤（Sec. 4.5）：(1) 为提分辨率引入的 800-crop 滑窗 `M057` 单张 A100 耗时高达 **10 秒**；(2) ADE20K 原始 `20.6 mIoU` 距 Oracle GT 掩膜上限 `38.9 mIoU` 差距巨大，主因是**上下文语义溢出**与粗网格混叠。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"高分辨率原图 I\"] --> DT[\"冻结 dino.txt 视觉分支 (P024 / M055)\"]\n    T[\"细粒度正常/缺陷文本 (P017 / M041 思路)\"] --> TE[\"dino.txt 文本分支后半段 (P024 / M055)\"]\n    DT -->|\"低清 patch 特征 (保留 RoPE)\"| JF[\"JAFAR 0.7M 凸组合上采样 (P008 / M018)\"]\n    I --> JF\n    JF --> SR[\"作用域掩膜与 DINO Q+K 重构 (P009 / M020 + M021)\"]\n    SR --> DOT[\"统一 DINOv2 空间像素点乘与视觉检索融合\"]\n    TE --> DOT\n    DOT --> O[\"亚像素开放词表分割图 / 零样本异常热力图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 三个模块精确咬合互救：`P008 M018` 的**无 Value 凸组合特性**既严守 `dino.txt` 已对齐好的 `patch ↔ text_half` 度量空间（零微调零域偏移！），又以 ~16ms（`224²` 仅 1.1GB，若 `56²` 仅 4ms）取代 ~10s 的 `M057` 滑窗实现 **>500× 提速**；随后 `P009 M020/M021` 切断跨物体语义泄漏，直取 `dino.txt` Sec. 4.5 指出的 `20.6 → 38.9 mIoU` 巨大鸿沟；最终首次在同一 DINOv2 空间无缝统一“语言语义证据”与“视觉检索证据”。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：(a) 开放词表分割验证 ADE20K / Cityscapes / VOC（对照 `dino.txt` Table 6）；(b) 零样本/少样本异常定位验证 MVTec-AD / VisA / UCF-EL（注意先检查 `dino.txt` 对细裂纹文本的响应上限，避免类名称模糊）。\n  - **对照基线**：原生 `dino.txt`（单尺度）、`HR(dino.txt)`（`M057` 800-crop 滑窗）、CLIP+MaskCLIP+JAFAR（`P008` Table 3 基线）。\n  - **关键指标**：分割 mIoU、单图耗时（ms/图）与峰值显存（GB）；异常检测 I-AUROC / P-AUROC / **AUPRO / P-AP**。\n  - **核心消融组**：(1) 原生 `dino.txt`；(2) 双线性插值上采样；(3) `dino.txt + M057` 滑窗；(4) `dino.txt + JAFAR`（先证凸组合保留对齐并提速 >500×）；(5) **`dino.txt + JAFAR + M020/M021` 作用域软约束**。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（用凸组合上采样+作用域重构终结 CLIP/DINO 双空间割裂并提速 500×） | ⭐⭐⭐⭐☆（全程免训练 `torch.hub` 可直载，需新建 `ViT-L/14` 推理脚本） | 中（单卡 RTX 3090 可跑；先在 `56²/112²` 起步控显存） | `dino.txt` 预训练偏向自然场景且无微缺陷词对齐（且文本 MTEB 低 CLIP 4.2%）→ 在工业端使用 `P002 M004` 描述性词表并做双分支验证，若 JAFAR 权重仅发布于基础 DINOv2-L 而非 reg4-dinotxt 变体，先验证线性投影兼容性。 |\n\n---\n\n### Idea 4：`TextAnchor-MARCO`（开放词表自锚定的无关键点稠密语义对应学习） `[自由发散 | 顶会潜力]`\n\n- **来源血统**：今日 **`P022`**（`M051` 退火高斯 RBF 损失 + `M052` MNN+Delaunay 逐三角仿射稠密流与 BIC 锚定自蒸馏）+ 今日 **`P024`**（`M055` 同源 `DINOv2 ViT-L/14` 像素级开放词表图文对齐）+ 历史 **`P003`**（`M007` 未归一化双向互惠峰值置信）+ 历史 **`P002`**（`M004` 离线部件词表生成思路）。\n- **实验基础定位**：`需新建基线探索（纯学术顶会方向）`（脱离当前工业检测项目束缚，直接基于 `visinf/MARCO` 与 `facebookresearch/dinov2` 官方代码仓构建；两者同为 `DINOv2 ViT-L/14`，可免去双编码器冗余，单卡 RTX 4090/3090 上 10 epochs 训练可验证）。\n- **目标痛点与动机**：`P022`（MARCO, CVPR 2026 Oral）在论文结语 Sec. 5 中**亲口指出了自身最大的未解天花板**——虽然 `M052` 将不足 20 个关键点扩展为 ~13k 条稠密伪对应，但 BIC 运动一致簇过滤**仍必须依赖人工标注的成对 GT 关键点 $(p_i^s, p_i^t)$**！这导致模型无法扩展到海量无关键点标注的互联网图像对，也限制了对 MP-100 中 `table (23.9)` 等对称/歧义类别的语义消歧能力。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    P[\"无关键点标注图像对 (Is, It)\"] --> M4[\"离线部件词表生成 (P002 / M004)\"]\n    M4 --> DT[\"同源 dino.txt 像素语义对齐 (P024 / M055)\"]\n    P --> DT\n    DT --> ANC[\"语义部件质心伪锚点 + 双向互惠置信过滤 (P003 / M007)\"]\n    P --> EMA[\"MARCO EMA 教师特征 (P022)\"]\n    EMA --> DEL[\"MNN + Delaunay 稠密流与 BIC 聚类 (P022 / M052)\"]\n    ANC -->|\"零人工 GT 语义锚点\"| DEL\n    DEL --> STU[\"学生适配与退火高斯 RBF 监督 (P022 / M051)\"]\n    STU --> O[\"无关键点标注通用稠密对应模型\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - `P022` 的核心瓶颈是“没有 GT 锚点就无法区分**一致但错误**的对称运动簇（例如左翼映射到右翼）”，而纯视觉 MNN 自己无法打破对称歧义（`Table 4` 证纯 MNN `52.5` 反低于冻结基线 `54.9`）。同源 `P024`（`dino.txt`）恰好能提供**具备全局与部位语义区分力的文本锚点**（如 `left/front wheel`、`head`、`handle`），再叠加 `P003 M007` 未归一化双向互惠峰值置信滤除低质量质心，**首次让 MARCO 的流锚定自蒸馏彻底摆脱人工关键点标注，形成自闭环的 Web 规模稠密对应学习引擎**。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：在 **SPair-71k**（屏蔽 GT 关键点仅用图像对！）、**AP-10K** 与 **MP-100** 未见类/未见关键点上评估。\n  - **对照基线**：完全无监督的 `DINOv2+NN`、`SD+DINOv2`、`DIY-SC`，以及强监督上限原版 `MARCO`（`87.2 / 67.5`）。\n  - **关键指标**：SPair-71k / AP-10K / SPair-U / MP-100 的 **`PCK@0.01 / @0.05 / @0.10`**，伪锚点命中率与噪声估计（复现 `MARCO` Table 9 高斯扰动测试）。\n  - **核心消融组**：(1) 无 GT 锚点纯 MNN + Delaunay（验证对称坍缩）；(2) 仅 `dino.txt` 质心伪锚点；(3) `dino.txt` + `M007` 双向互惠置信过滤；(4) **全量 `TextAnchor-MARCO`（无监督训练 + 10% 少样本 GT 混合微调对照上限）**。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（直击 CVPR 2026 Oral 结语钦定的核心未来工作，具备独立顶会论文潜力） | ⭐⭐⭐☆☆（需整合 `visinf/MARCO` 与 `dinov2` 官方仓并设计自动部件词表缓存） | 中至高（单卡 4090/3090 可做 SPair 级验证；大尺度扩张需多卡） | `dino.txt` 对“左/右”镜像对称部件同样可能混淆 → 结合 `P022` Delaunay 几何拓扑一致性与 `M007` 双向互惠置信双滤，仅保留高唯一性语义锚点。 |\n\n---\n\n### Idea 5：`FlowWarp-HETMM`（非刚性稠密对应形变对齐的无训练工业异常检测） `[反直觉突破 | 跨界迁移]`\n\n- **来源血统**：今日 **`P022`**（预训练单骨干 MARCO `×4` 亚 Patch 特征 + `M052` Delaunay 逐三角仿射稠密流）+ 历史 **`P019`**（`M045` 双向互匹配 ATMM + `M046` PTS 困难正常边界压缩）+ 历史 **`P014`**（`M035` 网格码本 KL 语义对齐参考预选）+ 历史 **`P020`**（`M047` 长尾无监督保护）+ 历史 **`P016`**（`M039` 零阈值 Sparsemax 稀疏字典查询）。\n- **实验基础定位**：`需新建基线探索（跨界免训练推理）`（直接 `torch.hub.load(\"visinf/MARCO\", \"marco\")` 提取亚 Patch 特征与稠密流，全程零训练，`MARCO` 官方 `8.30 FPS @ 840p`；**目标场景刻意跳出刚性齐整的光伏片**，主攻柔性/旋转/视角变化剧烈的工业与逻辑异常数据集）。\n- **目标痛点与动机**：传统模板匹配工业异常检测（如 `P019` HETMM）有一个几乎没人质疑的默认前提——**“待测件与正常模板在空间上刚性对齐，只需在固定 $n\\times m$ 搜索窗里暴力找最近邻”**。一旦遇到柔性线缆弯曲、零件轻微旋转/透视偏移、或多视角姿态变化（Real-IAD、MVTec cable/screw/hazelnut、MVTec LOCO），大搜索窗会严重稀释异常并放过微小错位，而原生 ViT 的粗网格又让 `P019` Table 12 的 PRO 暴跌至 `88.7%`（vs CNN `96.4%`）。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"非刚性/多视角待测件 Q\"] --> KL[\"语义对齐参考预选 + 长尾保护 (P014 / M035 + P020 / M047)\"]\n    KL --> MF[\"预训练 MARCO ×4 亚 Patch 特征 (P022)\"]\n    Q --> MF\n    MF --> WARP[\"MNN + Delaunay 分段仿射流对齐 (P022 / M052)\"]\n    WARP -->|\"对齐后模板特征 T_warped\"| ATM[\"极小窗双向互匹配 (P019 / M045 + P016 / M039)\"]\n    MF --> ATM\n    WARP -->|\"流场雅可比畸变图\"| FUSE[\"外观双残差 + 几何撕裂联合异常分\"]\n    ATM --> FUSE\n    FUSE --> O[\"抗形变结构与逻辑异常热力图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - **反直觉翻转**：把“扩大匹配搜索窗容忍形变”彻底反转成**“先用语义对应把模板非刚性扭曲对齐到待测件真实几何表面，再在极小窗口（如 `1×1` 或 `3×3`）执行双向互匹配”**！同时引发三重化学反应：(1) `MARCO` 的 `×4` 亚 Patch 特征直接修复 `P019` Table 12 原生 ViT 的 PRO 定位短板；(2) 外观对齐残差与**稠密流雅可比行列式/折叠畸变图**天然互补——正常弯曲产生平滑低畸变流，而**断裂/缺件/多余异物**会撕裂局部 Delaunay 三角形并激增雅可比畸变；(3) 保留 `M045` 的双向匹配特性，同时兼得结构与逻辑异常检测。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：MVTec-AD（重点子集 `cable`, `screw`, `hazelnut`, `transistor`）、MVTec LOCO（结构+逻辑异常）、Real-IAD（多视角）。\n  - **对照基线**：原版 `P019` HETMM（`WResNet101` 与 `ViT-B/16`）、`AnomalyDINO`、刚性大窗口 `MARCO+ATMM`（不做形变对齐）。\n  - **关键指标**：Image AUROC、Pixel AUROC、**AUPRO**（重点验证 ViT 特征 PRO 是否从 `~89%` 跃升）、MVTec LOCO 结构/逻辑双分与单图耗时。\n  - **核心消融组**：(1) 原生 DINOv2 + `ATMM`；(2) `MARCO` 特征 + 刚性大窗 `ATMM`（隔离 `×4` 亚 Patch 增益）；(3) **`MARCO` + Delaunay 流对齐 + 极小窗 `ATMM`**；(4) 再叠雅可比畸变能量分支；(5) 叠加 `M039` Sparsemax 替代硬最近邻。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（跨界反转刚性模板假设，将 Delaunay 流扭曲与雅可比撕裂引入免训练工业 AD） | ⭐⭐⭐☆☆（`MARCO` 与 `HETMM` 均免训练开源，但 Delaunay 扭曲与雅可比计算需小心边界退化） | 中（单卡 RTX 3090 推理，预计算参考特征可加速） | **核心风险**：过于自由的非刚性扭曲可能把大面积真实缺陷“对齐抹平” → 强制对局部仿射形变施加平滑正则并**保留雅可比畸变异常分**作为双重兜底，确保“抹平外观残差必然引爆几何畸变”。 |\n\n---\n\n## 四、跨日知识库联动记录\n\n| 唤醒的历史资产 | 触发关联维度 | 如何在今日报告中被复用 / 为什么最终放弃 |\n| :--- | :--- | :--- |\n| **`P013` (`M031`) + `P015` (`M036`) + `P002` (`M006`)** | `★` 收藏 `2026-12-29#idea-1`（DualRef-RareINP） | 在 **Idea 1（`FreqCon-DualRef`）** 中作为主干，由 `P023 M053/M054` 提供高频+低共识非对称保护锁，避免双参照误杀微裂纹。 |\n| **`P001` (`M001`) + `P015` (`M036/M037/M038`) + `P021` (`M050`)** | 网页端 `running` 活跃主线 `2026-12-29#idea-3`（INP-SoftDinomaly） | 在 **Idea 2（`PromptINP-Dinomaly`）** 中被直接升级：用反相 `VPK` 净化 `P023 M053` 共识种子并经 `M054` 早注冻结编码器，打破三阶段盲区。 |\n| **`P008` (`M018`) + `P009` (`M020/M021`) + `P017` (`M041`)** | 痛点互补 & 接口兼容（`★` `JAFAR-DiffDual` 同源技术） | 在 **Idea 3（`JAFAR-DinoTxt-AD`）** 中以 0.7M 凸组合上采样替换 `P024 M057` 慢速滑窗（提速 >500×），用 `M020/M021` 遏制语义溢出。 |\n| **`P003` (`M007`) + `P002` (`M004`)** | 痛点互补（语义伪锚点纯度与词表精准度） | 在 **Idea 4（`TextAnchor-MARCO`）** 中协同 `P024 M055` 为 `P022 M052` 生成零人工关键点标注的高纯度语义锚点。 |\n| **`P019` (`M045/M046`) + `P014` (`M035`) + `P020` (`M047`) + `P016` (`M039`)** | 跨界反转与局限互补（治愈 ViT PRO 偏低） | 在 **Idea 5（`FlowWarp-HETMM`）** 中结合 `P022` `×4` 亚 Patch 特征与 Delaunay 仿射流，构建抗非刚性形变的免训练双向匹配检测器。 |\n| *主动规避：`2026-12-26#idea-2`（EASE G2L/SR on Poly）* | 网页端已标记 `rejected` | 今日未在多晶光伏主线上继续沿用 EASE 的 G2L/SR 硬前背景对比框架，转而采用基于正常参考组共识与 FFT 频域保护锁的思路。 |\n| *主动规避：`2026-12-27#idea-2`（`P007` / `M016`）* | 网页端已标记 `rejected` | 今日全篇 Idea 提案均不再引用位置去偏投影路径，避免在已放弃方向上重复消耗算力。 |\n| *主动规避：`2026-12-28#idea-1`（`P010` / `M024`）* | 网页端已标记 `rejected` | 今日全篇 Idea 提案均不再调用零样本 LoRA 通用异常检测器路线，转向统一 DINOv2-Text 开放空间与非刚性几何对齐新切口。 |\n\n---\n\n## 五、今日知识库增量日志\n\n- **新增论文**：`P022`（MARCO）、`P023`（VCP）、`P024`（`dino.txt`）→ 已追加至 [index.md](../knowledge-base/index.md)（累计 **24 篇**）。\n- **新增模块**：`M051`–`M057`（共 7 个高复用模块）→ 已追加至 [module-bank.md](../knowledge-base/module-bank.md)（累计 **57 个**）。\n- **PDF 本地归档**：3 篇原件均已归档至 `pdfs/2027.01.01/`（字节数 100% 校验一致，不纳入 Git 版本库）。\n- **下一步优先建议**：\n  1. **当日即可启动**：在现有 `DINOv2-S/14 224px` 缓存上先跑 **Idea 1（`FreqCon-DualRef`）** 的 6 组消融脚本，确认非对称频域+共识保护锁是否真正降低了细裂纹漏检；\n  2. **同步推进活跃主线**：在 `INP-SoftDinomaly` 代码中挂入 `r=8` 轻量 `CPG+CPD` 早注模块与反相 VPK 门控（**Idea 2**），对照可调参数增幅与 AUPRO 收益；\n  3. **探索性低成本探测**：单卡 `torch.hub` 拉取 `dino.txt` + `JAFAR`（**Idea 3**）或 `MARCO`（**Idea 5**），分别验证统一图文空间与非刚性对齐两个全新切口。\n"
    },
    {
      "id": "2026-12-31",
      "file": "daily-ideas/2026-12-31.md",
      "date": "2026-12-31",
      "dayIndex": 7,
      "title": "每日计算机论文 Idea 报告 · 2026-12-31（Day 7 · 异常检测专题 3/3）",
      "summary": "异常检测专题收官日的三篇论文全部直击**“真实工业参考库的三大顽疾”**——**P019（HETMM）** 解决“类内困难正常边界被简单样本淹没 + 缺件逻辑异常”，**P020（TailedCore）** 解决“脏库降噪误杀长尾稀有类”，**P021（ReMP-AD）** 解决“少样本参考图等权合并受类内变异噪声污染”。本期累计知识库正式突破 **21 篇论文 / 50 个乐高模块**！下面按 5-Idea 分层规则产出 5 个非硬凑、全部实现跨日复利联动的创新方案。",
      "verdict": "`强互补（模块级可直接组合，痛点首尾相接；严禁把 WResNet101 256² + WRN-50 + CLIP ViT-L-14 518² 三套骨干硬堆串联）`",
      "newPapers": [
        "P019",
        "P020",
        "P021"
      ],
      "reusedPapers": [
        "P001",
        "P002",
        "P008",
        "P012",
        "P013",
        "P015",
        "P016",
        "P017"
      ],
      "ideasCount": 5,
      "ideas": [
        {
          "key": "2026-12-31#idea-1",
          "reportDate": "2026-12-31",
          "index": 1,
          "title": "CTB-SparsePoly — 参考图像置信平衡 × 零阈值自适应稀疏原型检索的 AnomalyDINO",
          "badges": [
            "今日首推",
            "现有基线快验证",
            "跨日联动",
            "模块重构"
          ],
          "lineage": "主干 `AnomalyDINO`（现有 `DINOv2-S/14 224px` `[CLS]` + Patch 缓存） + 融入 `P021`（`M049` 免训练 `CTB` + 双残差 Eq. 6） + 跨日复用 `P016`（`M039` 零阈值 Sparsemax 替换 `P021` 硬阈值 `λ`） + `P013`（`M031` 跨图稀有度支持） + `P002`（`M006` 正常验证集 Z-Score 校准）",
          "motivation": "多晶硅（Poly）正常参考库混有不同晶粒密度、亮度与拍摄批次的硅片；传统 `AnomalyDINO` 对所有参考图等权对待，异质参考会稀释最近邻精度。`P021` 的 `CTB` 提供了极简免训练的图像级置信赋权，但其 `GPR` 硬阈值 $\\lambda$ 在不同数据集间剧烈波动（VisA `0.72` vs MVTec `0.64`），直接照搬到 EL 数据集极难调参。",
          "mermaid": "flowchart LR\n    Q[\"待测图缓存 (CLS + Patch)\"] --> CTB[\"参考图置信平衡 CTB (P021 M049)\"]\n    REF[\"正常参考库缓存 (CLS + Patch)\"] --> CTB\n    CTB --> W[\"加权相似度矩阵 W_pro = W_cls * W_patch\"]\n    W --> SPM[\"零阈值 Sparsemax 自适应稀疏 (跨日 P016 M039)\"]\n    SPM --> PRO[\"融合原型 F_pro 与双残差分 M_mem\"]\n    PRO --> R[\"跨图 Top-X% 支持度核验 (跨日 P013 M031)\"]\n    R --> CAL[\"验证集 Z-Score 校准 (跨日 P002 M006)\"]\n    CAL --> O[\"输出低误报 Poly 异常图与图像分\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（零阈值 Sparsemax 彻底治愈 `ICTR` 硬阈值敏感痛点）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（纯矩阵运算，零训练零新权重，直接吃现有缓存）"
            },
            {
              "label": "算力/资源需求",
              "value": "极低（CPU / 单卡秒级验证）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：`CTB` 依赖 `[CLS]` 与晶粒风格相关性 → 在 1-shot 下先检查权重方差（Table 5 曾现微波动），必要时加温度阻尼"
            }
          ],
          "referencedPapers": [
            "P002",
            "P013",
            "P016",
            "P021"
          ],
          "referencedModules": [
            "M006",
            "M031",
            "M039",
            "M049"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `AnomalyDINO`（现有 `DINOv2-S/14 224px` `[CLS]` + Patch 缓存） + 融入 `P021`（`M049` 免训练 `CTB` + 双残差 Eq. 6） + 跨日复用 `P016`（`M039` 零阈值 Sparsemax 替换 `P021` 硬阈值 `λ`） + `P013`（`M031` 跨图稀有度支持） + `P002`（`M006` 正常验证集 Z-Score 校准）\n- **实验基础定位**：`复用现有基线`（**零训练、无需新权重**，直接复用现有 `DINOv2-S/14` 的 `[CLS]` 与 Patch 特征缓存，CPU/单卡秒级跑通 MVP）\n- **目标痛点与动机**：多晶硅（Poly）正常参考库混有不同晶粒密度、亮度与拍摄批次的硅片；传统 `AnomalyDINO` 对所有参考图等权对待，异质参考会稀释最近邻精度。`P021` 的 `CTB` 提供了极简免训练的图像级置信赋权，但其 `GPR` 硬阈值 $\\lambda$ 在不同数据集间剧烈波动（VisA `0.72` vs MVTec `0.64`），直接照搬到 EL 数据集极难调参。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"待测图缓存 (CLS + Patch)\"] --> CTB[\"参考图置信平衡 CTB (P021 M049)\"]\n    REF[\"正常参考库缓存 (CLS + Patch)\"] --> CTB\n    CTB --> W[\"加权相似度矩阵 W_pro = W_cls * W_patch\"]\n    W --> SPM[\"零阈值 Sparsemax 自适应稀疏 (跨日 P016 M039)\"]\n    SPM --> PRO[\"融合原型 F_pro 与双残差分 M_mem\"]\n    PRO --> R[\"跨图 Top-X% 支持度核验 (跨日 P013 M031)\"]\n    R --> CAL[\"验证集 Z-Score 校准 (跨日 P002 M006)\"]\n    CAL --> O[\"输出低误报 Poly 异常图与图像分\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 用 `P016 M039`（概率单纯形 Sparsemax 投影）**原地替换** `P021 M049` 中域敏感的硬阈值 $\\lambda$（Eq. 4），让每个 Patch 根据 `CTB` 置信加权后的分布**自适应决定保留多少条对齐参考特征**（彻底消除 `0.64/0.72` 手工魔数）；\n  - 再借 `P021` Eq. (6) 的**“原型重建残差 + 1-NN 残差”双残差互补打分**，并叠加 `P013 M031` 跨图独立支持度，防止单张高权参考图偶发撞库压低真实微裂纹分数。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：固定 ELPV 组件 ID 分组协议（Image 指标）+ `UCF-EL`（Pixel 定位）；辅助冒烟用 `MVTec wood / cable` 4–16 shot。\n  - **对照基线**：原始 `AnomalyDINO`（1-NN）。\n  - **关键指标**：`I-AUROC`、`AP`、`FPR@95TPR`、细裂纹召回率、额外毫秒耗时。\n  - **核心消融组**：① 原版 1-NN；② `1-NN + CTB`；③ `ICTR` 硬阈值 $\\lambda\\in\\{0.6,0.65,0.7,0.75\\}$（展示敏感性）；④ `CTB + Sparsemax`（零阈值 `M039`）；⑤ 叠加 `M031 + M006`。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（零阈值 Sparsemax 彻底治愈 `ICTR` 硬阈值敏感痛点） | ⭐⭐⭐⭐⭐（纯矩阵运算，零训练零新权重，直接吃现有缓存） | 极低（CPU / 单卡秒级验证） | 风险：`CTB` 依赖 `[CLS]` 与晶粒风格相关性 → 在 1-shot 下先检查权重方差（Table 5 曾现微波动），必要时加温度阻尼 |"
        },
        {
          "key": "2026-12-31#idea-2",
          "reportDate": "2026-12-31",
          "index": 2,
          "title": "CleanPTS-TailedBank — 长尾模式保护 × 抗污染困难正常压缩的工业热更新记忆库",
          "badges": [
            "今日内组合",
            "跨日联动",
            "模块重构"
          ],
          "lineage": "主干 `P020`（`M047` TailSampler + `M048` 双路径抗噪记忆库） + 深度耦合 `P019`（`M046` OPTICS+最远困难正常压缩 PTS + `M045` ATMM 双向互匹配） + 跨日复用 `P012`（`M029` IQR 软置信审核）",
          "motivation": "实际工业产线（如多型号光伏/PCB 混线且人工清洗不彻底）同时面临三大需求：**① 训练集混入少量缺陷噪声**、**② 稀有型号/罕见正常批次极少样本（长尾）**、**③ 产线需要极低延迟热更新与逻辑异常检出**。`P019` 的 `PTS` 能把库压缩至 60 张提速 5.5×（`26.1 FPS`），但其最远贪心策略遇脏库即崩溃；`P020` 的 `TailedCore` 能抗噪保尾，却缺少类内困难正常边界压缩和缺件逻辑互匹配。",
          "mermaid": "flowchart LR\n    RAW[\"混杂脏库 + 长尾正常样本\"] --> TS[\"TailSampler 类规模预测 (P020 M047)\"]\n    TS --> HEAD[\"高频头类分区: LOF + IQR 软清洗 (P020 M048 / 跨日 P012 M029)\"]\n    TS --> TAIL[\"长尾稀有分区: 豁免清洗保护\"]\n    HEAD --> PTS[\"分桶 OPTICS + 困难正常边界压缩 PTS (P019 M046)\"]\n    TAIL --> AUD[\"二次置信核验防严重异常混入\"]\n    AUD --> MERGE[\"均衡洁净热更新记忆库\"]\n    PTS --> MERGE\n    MERGE --> ATMM[\"ATMM 局部窗双向互匹配 (P019 M045)\"]\n    ATMM --> O[\"实时低误报结构+逻辑异常图 (支持热更新)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（精准化解两大顶刊模块“脏库 vs 边界压缩”正面冲突，兼得实时热更新）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（全流程免训练，官方 `HETMM` 与 `TailedCore` 均已开源）"
            },
            {
              "label": "算力/资源需求",
              "value": "低（单卡/CPU 离线建库，`60 sheets` 仅 `26.1 FPS` 级轻量推理）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：极度异常的重度缺陷可能骗过全局向量进入尾类 → 限制尾类保护的 `M046` 配额上限并做 `M029` 软置信二次审核"
            }
          ],
          "referencedPapers": [
            "P012",
            "P019",
            "P020"
          ],
          "referencedModules": [
            "M029",
            "M045",
            "M046",
            "M047",
            "M048"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `P020`（`M047` TailSampler + `M048` 双路径抗噪记忆库） + 深度耦合 `P019`（`M046` OPTICS+最远困难正常压缩 PTS + `M045` ATMM 双向互匹配） + 跨日复用 `P012`（`M029` IQR 软置信审核）\n- **实验基础定位**：`需新建基线探索`（依托 `WResNet101 / WRN-50` 轻量免训练 CNN 特征；**无须训练神经网络**，只需离线跑一次压缩建库脚本）\n- **目标痛点与动机**：实际工业产线（如多型号光伏/PCB 混线且人工清洗不彻底）同时面临三大需求：**① 训练集混入少量缺陷噪声**、**② 稀有型号/罕见正常批次极少样本（长尾）**、**③ 产线需要极低延迟热更新与逻辑异常检出**。`P019` 的 `PTS` 能把库压缩至 60 张提速 5.5×（`26.1 FPS`），但其最远贪心策略遇脏库即崩溃；`P020` 的 `TailedCore` 能抗噪保尾，却缺少类内困难正常边界压缩和缺件逻辑互匹配。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    RAW[\"混杂脏库 + 长尾正常样本\"] --> TS[\"TailSampler 类规模预测 (P020 M047)\"]\n    TS --> HEAD[\"高频头类分区: LOF + IQR 软清洗 (P020 M048 / 跨日 P012 M029)\"]\n    TS --> TAIL[\"长尾稀有分区: 豁免清洗保护\"]\n    HEAD --> PTS[\"分桶 OPTICS + 困难正常边界压缩 PTS (P019 M046)\"]\n    TAIL --> AUD[\"二次置信核验防严重异常混入\"]\n    AUD --> MERGE[\"均衡洁净热更新记忆库\"]\n    PTS --> MERGE\n    MERGE --> ATMM[\"ATMM 局部窗双向互匹配 (P019 M045)\"]\n    ATMM --> O[\"实时低误报结构+逻辑异常图 (支持热更新)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 精准解除 `P019` 与 `P020` 的正面碰撞：先由 `TailSampler` 将未知混杂库拆分为“头类”与“尾类”——对头类用 `LOF` + `M029` IQR 清洗掉混入缺陷后再放心启用 `M046 PTS` 的**最远困难正常贪心**（此时选出的最远点不再是噪声，而是真正稀贵的困难正常边界！）；同时对尾类施加轻量二次审核，修正 `P020` Table 6 中因严重缺陷混入 `S_tail` 导致的头类掉点（`97.60→95.78`）。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec AD` 与 `VisA` 的 **Pareto / step(K=4) + 10% 噪声污染**协议（对齐 `P020`），外加 `MVTec SL / LOCO`（验证逻辑异常保留能力）。\n  - **对照基线**：`PatchCore`、`SoftPatch`、`TailedCore`（`P020`）、`HETMM-PTS`（`P019` 裸跑脏库）。\n  - **关键指标**：`I-AUC`（区分头类/尾类/全部）、`P-AUC`、`PRO`、模板库张数与 `FPS`。\n  - **核心消融组**：① `PTS` 裸跑脏库（证实最远贪心崩溃）；② `SoftPatch + PTS`（证实杀尾类）；③ `TailedCore` 全库（慢）；④ **`CleanPTS-TailedBank`**（快且保尾抗噪）；⑤ 推理期 1-NN vs `M045 ATMM`。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（精准化解两大顶刊模块“脏库 vs 边界压缩”正面冲突，兼得实时热更新） | ⭐⭐⭐⭐☆（全流程免训练，官方 `HETMM` 与 `TailedCore` 均已开源） | 低（单卡/CPU 离线建库，`60 sheets` 仅 `26.1 FPS` 级轻量推理） | 风险：极度异常的重度缺陷可能骗过全局向量进入尾类 → 限制尾类保护的 `M046` 配额上限并做 `M029` 软置信二次审核 |"
        },
        {
          "key": "2026-12-31#idea-3",
          "reportDate": "2026-12-31",
          "index": 3,
          "title": "VPK-Guided-INP — 视觉显著先验反相门控的抗污染单图原型提取与区域精化",
          "badges": [
            "跳出导读",
            "新基线探索",
            "跨日联动"
          ],
          "lineage": "直接补强用户当前 **`running`** 方案 `2026-12-29#idea-3`（`INP-SoftDinomaly`：`P015` `M036`、`M037`、`M038`） + **反相改写** `P021`（`M050` 免训练 `VPK` 视觉显著先验与连通域池化） + 跨日复用 `P017`（`M042` 正常置零正则思想）",
          "motivation": "与 Day 6 Idea 2（从外部找锚点）正交，本方案思考另一个更本质的问题：**能不能完全不依赖外部正常参考库，在单图内部就把明显缺陷 Patch 挡在 `INP Extractor` 门外？** `P015` 的 `INP` 交叉注意力直接面向全图所有 Patch 提取正常原型，当缺陷面积稍大或对比极强时，原型查询 Query 仍会被吸引到异常区域。",
          "mermaid": "flowchart LR\n    F[\"单图多层 Patch 特征 F_Q\"] --> VPK[\"图内 Top-m_k 自相似补值 VPK (P021 M050)\"]\n    VPK --> INV[\"反相软门控 W_norm = 1 - alpha * sigmoid(S_vpk)\"]\n    F --> INP[\"加权 INP 提取器 (跨日 P015 M036)\"]\n    INV --> INP\n    INP --> DEC[\"去残差 ReLU 解码器 (跨日 P015 M037)\"]\n    DEC --> MAP[\"逐点余弦重建误差图\"]\n    VPK --> REG[\"高响应连通域池化精化 (P021 M050)\"]\n    MAP --> REG\n    REG --> O[\"输出抗污染单图异常图与分数\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（巧妙反相复用 `VPK` 同时做提取端抗污染与输出端区域精化）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（先挂载公开权重免训练探针，仅增一次单图矩阵乘法）"
            },
            {
              "label": "算力/资源需求",
              "value": "低（单卡 batch=1，几乎无额外显存）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：罕见正常边角/栅线在图内也很孤立，可能被 `VPK` 反相压低 → 改用温和软偏置并仅屏蔽 Top 极值区（与 `M036` 交叉对照）"
            }
          ],
          "referencedPapers": [
            "P015",
            "P017",
            "P021"
          ],
          "referencedModules": [
            "M036",
            "M037",
            "M038",
            "M039",
            "M042",
            "M050"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：直接补强用户当前 **`running`** 方案 `2026-12-29#idea-3`（`INP-SoftDinomaly`：`P015` `M036`、`M037`、`M038`） + **反相改写** `P021`（`M050` 免训练 `VPK` 视觉显著先验与连通域池化） + 跨日复用 `P017`（`M042` 正常置零正则思想）\n- **实验基础定位**：`需新建基线探索`（**跳出导读全新切口**：在 `INP-Former` 公开权重上零训练插入反相 `VPK` 掩膜作为前置探针，无需重新训 200 epochs；验证有收益后再考虑轻量微调）\n- **目标痛点与动机**：与 Day 6 Idea 2（从外部找锚点）正交，本方案思考另一个更本质的问题：**能不能完全不依赖外部正常参考库，在单图内部就把明显缺陷 Patch 挡在 `INP Extractor` 门外？** `P015` 的 `INP` 交叉注意力直接面向全图所有 Patch 提取正常原型，当缺陷面积稍大或对比极强时，原型查询 Query 仍会被吸引到异常区域。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    F[\"单图多层 Patch 特征 F_Q\"] --> VPK[\"图内 Top-m_k 自相似补值 VPK (P021 M050)\"]\n    VPK --> INV[\"反相软门控 W_norm = 1 - alpha * sigmoid(S_vpk)\"]\n    F --> INP[\"加权 INP 提取器 (跨日 P015 M036)\"]\n    INV --> INP\n    INP --> DEC[\"去残差 ReLU 解码器 (跨日 P015 M037)\"]\n    DEC --> MAP[\"逐点余弦重建误差图\"]\n    VPK --> REG[\"高响应连通域池化精化 (P021 M050)\"]\n    MAP --> REG\n    REG --> O[\"输出抗污染单图异常图与分数\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P021 M050` 原用于“**放大**异常区让 CLIP 关注”的 `VPK` 先验做**概念反相（inversion）**——在 `P015 M036` 提取单图正常原型的交叉注意力 Key 端施加负向软偏置（降低孤立可疑 Patch 成为“正常原型原料”的权重），而在解码后的异常定位端又正向复用连通区域池化（$m_\\alpha=0.2$）提升缺陷区域完整性！\n  - 一份零参数计算（单张 $N\\times N$ 余弦矩阵）同时承担**“提取端排异 + 输出端聚拢”**双重职责，完全无需外部记忆库。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec-AD`（重点监控 `Transistor`/`Cable`/大面积缺陷类）、`VisA` 与 `UCF-EL`。\n  - **对照基线**：原始 `INP-Former` 公开权重推理；Day 6 Idea 2 的外部 `M039` 体检对照。\n  - **关键指标**：`I-AUROC`、`P-AP`、`AUPRO`、中/大面积异常召回率、单图毫秒增量。\n  - **核心消融组**：① `INP-Former` 原版；② 仅加提取端反相 `VPK` 软掩膜（零训练）；③ 仅加输出端连通域池化；④ 两者联合；⑤ 对比不同 `m_k` 比例（`5%/15%/30%`）避免误屏蔽稀少正常纹理。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（巧妙反相复用 `VPK` 同时做提取端抗污染与输出端区域精化） | ⭐⭐⭐⭐☆（先挂载公开权重免训练探针，仅增一次单图矩阵乘法） | 低（单卡 batch=1，几乎无额外显存） | 风险：罕见正常边角/栅线在图内也很孤立，可能被 `VPK` 反相压低 → 改用温和软偏置并仅屏蔽 Top 极值区（与 `M036` 交叉对照） |"
        },
        {
          "key": "2026-12-31#idea-4",
          "reportDate": "2026-12-31",
          "index": 4,
          "title": "MultiScale-ViT-ATMM — 高清多尺度特征上采样 × 稀疏字典双向互惠的通用结构与逻辑异常检测",
          "badges": [
            "自由发散",
            "顶会潜力",
            "跨日联动"
          ],
          "lineage": "主干 `P019`（`M045` ATMM 双向互匹配） + 跨日复用 `P008`（`M018` JAFAR 0.7M 无 Value 高清上采样器） + `P016`（`M039` Sparsemax 自适应稀疏查询） + `P002`（`M006` 正常验证集 Z-Score 校准）",
          "motivation": "`P019` Table 12 暴露了一个极有价值的反常现象——**`ATMM` 在 CNN（WResNet101）上 PRO 高达 `96.4%`，但一换成更强的 ViT 骨干 PRO 就暴跌至 `88.7%`（-7.7 点）**！根因是 ViT 的 `14×/16×` 粗下采样使 `n×m` 邻域搜索失去了像素级边缘精度，而传统 CNN 又缺乏基础视觉模型（VFM）的语义与少样本泛化能力。",
          "mermaid": "flowchart LR\n    I[\"待测图与少量正常模板 (DINOv2 + 原图)\"] --> J[\"JAFAR 0.7M 高清无失真上采样 (跨日 P008 M018)\"]\n    J --> F[\"多尺度高清特征图 (如 56x56 / 112x112)\"]\n    F --> FWD[\"前向稀疏窗口检索 Q->T (P019 M045 + P016 M039)\"]\n    F --> BWD[\"反向稀疏窗口检索 T->Q (P019 M045 + P016 M039)\"]\n    FWD --> CAL[\"验证集 Z-Score 双分支校准 (跨日 P002 M006)\"]\n    BWD --> CAL\n    CAL --> O[\"统一结构 + 逻辑异常检测图 (零训练)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（精准定位并有望从机理上解决 `P019` Table 12 的 ViT PRO 崩塌悬案）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（全部公开权重免训练，0.7M JAFAR 极轻）"
            },
            {
              "label": "算力/资源需求",
              "value": "低至中（A100 下 `56²` 上采样仅 `4.0ms/0.6GB`，可先在 `56²` 测通）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：局部窗双向 Sparsemax 算力随窗面积和模板数增长 → 搭配 `P019 M046` PTS 压缩模板至 30–60 张控耗时"
            }
          ],
          "referencedPapers": [
            "P002",
            "P008",
            "P016",
            "P019"
          ],
          "referencedModules": [
            "M006",
            "M018",
            "M039",
            "M045",
            "M046"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `P019`（`M045` ATMM 双向互匹配） + 跨日复用 `P008`（`M018` JAFAR 0.7M 无 Value 高清上采样器） + `P016`（`M039` Sparsemax 自适应稀疏查询） + `P002`（`M006` 正常验证集 Z-Score 校准）\n- **实验基础定位**：`需新建基线探索`（**纯自由发散 / 顶会潜力主线**，跳出单一 ELPV 任务，直指统一**结构 + 逻辑异常检测**顶会基准 `MVTec LOCO` / `MVTec SL`；**全链条免训练**，直接加载公开 `DINOv2` + `JAFAR` 权重）\n- **目标痛点与动机**：`P019` Table 12 暴露了一个极有价值的反常现象——**`ATMM` 在 CNN（WResNet101）上 PRO 高达 `96.4%`，但一换成更强的 ViT 骨干 PRO 就暴跌至 `88.7%`（-7.7 点）**！根因是 ViT 的 `14×/16×` 粗下采样使 `n×m` 邻域搜索失去了像素级边缘精度，而传统 CNN 又缺乏基础视觉模型（VFM）的语义与少样本泛化能力。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图与少量正常模板 (DINOv2 + 原图)\"] --> J[\"JAFAR 0.7M 高清无失真上采样 (跨日 P008 M018)\"]\n    J --> F[\"多尺度高清特征图 (如 56x56 / 112x112)\"]\n    F --> FWD[\"前向稀疏窗口检索 Q->T (P019 M045 + P016 M039)\"]\n    F --> BWD[\"反向稀疏窗口检索 T->Q (P019 M045 + P016 M039)\"]\n    FWD --> CAL[\"验证集 Z-Score 双分支校准 (跨日 P002 M006)\"]\n    BWD --> CAL\n    CAL --> O[\"统一结构 + 逻辑异常检测图 (零训练)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - `P008 M018`（JAFAR）采用无 Value 投影凸组合，在恢复 `56²/112²` 高清空间边界的同时**严格保留原 VFM 的余弦度量几何**——这恰恰解开了 `P019 M045` 在 ViT 上 PRO 崩塌的枷锁；\n  - 再把 `ATMM` 内原先易受单点噪声影响的 `min(1-cos)` 升级为 `P016 M039` **局部窗口内 Sparsemax 稀疏凸组合残差**，令模型同时拥有 **VFM 的少样本泛化力 + CNN 级低 FPR 边界锐度 + 双向逻辑缺件检出能力**，且**零训练开销**！\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec LOCO`（核心验证逻辑异常）、`MVTec SL`、`MVTec AD` 与 `VisA`（4-shot 与全量双协议）。\n  - **对照基线**：`HETMM (WResNet101)`、`HETMM (ViT-B/16)`（复现 PRO 跌至 ~88.7%）、`LogSAD`（`P002`，全量 90.2%）。\n  - **关键指标**：结构 `I-AUC`、逻辑 `I-AUC`、总平均 `I-AUC`、**`PRO`**、`P-AP`、单图延迟/显存。\n  - **核心消融组**：① 原生 `DINOv2 + ATMM`（低分辨率）；② 双线性插值对照；③ **`+ JAFAR (M018)`**（核心验证是否救活 ViT PRO）；④ 将 `min` 替换为 **`Sparsemax (M039)`**；⑤ 叠加 `M006` 前/反向校准（对比硬相加 Eq. 6）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（精准定位并有望从机理上解决 `P019` Table 12 的 ViT PRO 崩塌悬案） | ⭐⭐⭐⭐☆（全部公开权重免训练，0.7M JAFAR 极轻） | 低至中（A100 下 `56²` 上采样仅 `4.0ms/0.6GB`，可先在 `56²` 测通） | 风险：局部窗双向 Sparsemax 算力随窗面积和模板数增长 → 搭配 `P019 M046` PTS 压缩模板至 30–60 张控耗时 |"
        },
        {
          "key": "2026-12-31#idea-5",
          "reportDate": "2026-12-31",
          "index": 5,
          "title": "TailAware-CoMet — 全局类规模估计反哺置信元学习，破解参数化抗噪训练的“降噪即杀尾”悖论",
          "badges": [
            "反直觉突破",
            "跨界迁移",
            "跨日联动"
          ],
          "lineage": "**反直觉跨界迁移** `P020`（`M047` 非参数几何类规模预测 TailSampler） → 注入跨日参数化抗噪训练 `P012`（`M029` IQR 饱和软降权 + `M030` 损失协方差自适应正则 MAML） + 重建主干 `P001`（`M001` 噪声瓶颈） / `P015`（`M038` 连续软挖掘）",
          "motivation": "几乎所有抗噪异常检测论文（包括 `P012 CoMet`）都默认“训练集只有单一均匀分布的正常类”，因此用全局统一的 IQR 阈值 $t=Q_3+\\kappa(Q_3-Q_1)$ 给高异常分样本降权。**但在真实多类别或包含罕见正常纹理批次的脏数据集中，全局 IQR 会把“尾类/罕见正常样本”和“真缺陷噪声”一视同仁地降权压死**——让 `CoMet` 在长尾脏数据上遭遇和 `SoftPatch` 完全相同的“降噪即杀尾”悖论！",
          "mermaid": "flowchart LR\n    DATA[\"脏长尾训练集 (未知类别 + 10% 缺陷/噪声标注)\"] --> GAP[\"离线提取冻结全局嵌入 {e_i}\"]\n    GAP --> TS[\"TailSampler 估计每样本类规模 κ_i (跨界 P020 M047)\"]\n    TS --> BUCKET[\"按 κ_i 划分为头类密集桶 vs 尾类稀疏桶\"]\n    MODEL[\"重建/密度网络 (跨日 P001 M001 / P015 M038)\"] --> SCORE[\"实时异常分 a_θ(x_i)\"]\n    BUCKET --> IQR[\"桶内自适应 IQR 阈值 t(κ_i) 与尾类下界 w_min(κ_i)\"]\n    SCORE --> IQR\n    IQR --> WT[\"Tail-Aware 软置信权重 w_i (升级 P012 M029)\"]\n    WT --> MAML[\"损失协方差正则元学习外环 (跨日 P012 M030)\"]\n    MAML --> O[\"既抗噪声污染又保长尾类别的统一检测器\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（首次将非参数类规模估计耦合进置信元学习，系统性填补参数化长尾抗噪空白）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐☆☆（需改动 `CoMet` 采样与损失脚本；`TailSampler` 本身仅离线跑一次）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（单卡 RTX 3090/4090，参考 `P012` `180 epochs`；可先在轻量 `SimpleNet` 头验证）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：尾类本身若混有重度噪声会因高 `w_min` 损害收敛 → 先用 `P020` 干净尾类假设验证，再在尾类比例污染下测灵敏度"
            }
          ],
          "referencedPapers": [
            "P001",
            "P012",
            "P015",
            "P020"
          ],
          "referencedModules": [
            "M001",
            "M029",
            "M030",
            "M038",
            "M047"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：**反直觉跨界迁移** `P020`（`M047` 非参数几何类规模预测 TailSampler） → 注入跨日参数化抗噪训练 `P012`（`M029` IQR 饱和软降权 + `M030` 损失协方差自适应正则 MAML） + 重建主干 `P001`（`M001` 噪声瓶颈） / `P015`（`M038` 连续软挖掘）\n- **实验基础定位**：`需新建基线探索`（**跨范式研究方向**：把记忆库论文 `P020` 的非参数尾类几何统计，跨界迁入梯度训练式元学习框架 `P012`；未来也可反哺含 `0.333/0.666` 不确定标注与罕见晶粒批次的 ELPV 重建/监督分支）\n- **目标痛点与动机**：几乎所有抗噪异常检测论文（包括 `P012 CoMet`）都默认“训练集只有单一均匀分布的正常类”，因此用全局统一的 IQR 阈值 $t=Q_3+\\kappa(Q_3-Q_1)$ 给高异常分样本降权。**但在真实多类别或包含罕见正常纹理批次的脏数据集中，全局 IQR 会把“尾类/罕见正常样本”和“真缺陷噪声”一视同仁地降权压死**——让 `CoMet` 在长尾脏数据上遭遇和 `SoftPatch` 完全相同的“降噪即杀尾”悖论！\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    DATA[\"脏长尾训练集 (未知类别 + 10% 缺陷/噪声标注)\"] --> GAP[\"离线提取冻结全局嵌入 {e_i}\"]\n    GAP --> TS[\"TailSampler 估计每样本类规模 κ_i (跨界 P020 M047)\"]\n    TS --> BUCKET[\"按 κ_i 划分为头类密集桶 vs 尾类稀疏桶\"]\n    MODEL[\"重建/密度网络 (跨日 P001 M001 / P015 M038)\"] --> SCORE[\"实时异常分 a_θ(x_i)\"]\n    BUCKET --> IQR[\"桶内自适应 IQR 阈值 t(κ_i) 与尾类下界 w_min(κ_i)\"]\n    SCORE --> IQR\n    IQR --> WT[\"Tail-Aware 软置信权重 w_i (升级 P012 M029)\"]\n    WT --> MAML[\"损失协方差正则元学习外环 (跨日 P012 M030)\"]\n    MAML --> O[\"既抗噪声污染又保长尾类别的统一检测器\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P020 M047` 的无监督几何先验 $\\kappa_i$ 直接改造为 `P012 M029` 的**条件化阈值函数**：头类密集桶保持严格 IQR 降权（全力剿灭 10% 噪声缺陷），尾类稀疏桶自动抬高保护权重下界 $w_{\\min}(\\kappa_i)$ 并在 `M030` MAML 验证划分中实行**按 $\\kappa_i$ 分层抽样**（确保每轮外环验证既含头类也含尾类，防止元学习梯度只为头类优化）！\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec AD` 与 `VisA` 的 **Pareto / step(K=4) + 10% 污染**协议（对齐 `P020`），以及 `ELPV`（含罕见多晶批次与 `0.333/0.666` 不确定标注分组对照）。\n  - **对照基线**：原始 `CoMet-SN / CoMet-NF`（`P012`）、`Dinomaly`（`P001` 裸跑脏长尾）、`TailedCore`（`P020` 非参数记忆库参照）。\n  - **关键指标**：头类 `C_h` / 尾类 `C_t` / 总体 `I-AUROC` & `P-AUROC`、`Precision / Recall`（监控 `P012` Table 4 的精确率折损是否收敛）。\n  - **核心消融组**：① `CoMet` 全局 IQR 原版；② 仅加全局常数下界 `w_min`；③ **按 $\\kappa_i$ 分桶 IQR 与尾类保护下界**；④ 再叠加按 $\\kappa_i$ 分层 MAML 外环任务划分；⑤ 对比 `P012` Precision 折损变化。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（首次将非参数类规模估计耦合进置信元学习，系统性填补参数化长尾抗噪空白） | ⭐⭐⭐☆☆（需改动 `CoMet` 采样与损失脚本；`TailSampler` 本身仅离线跑一次） | 中（单卡 RTX 3090/4090，参考 `P012` `180 epochs`；可先在轻量 `SimpleNet` 头验证） | 风险：尾类本身若混有重度噪声会因高 `w_min` 损害收敛 → 先用 `P020` 干净尾类假设验证，再在尾类比例污染下测灵敏度 |"
        }
      ],
      "bodyMarkdown": "# 每日计算机论文 Idea 报告 · 2026-12-31（Day 7 · 异常检测专题 3/3）\n\n> **今日总览**：异常检测专题收官日的三篇论文全部直击**“真实工业参考库的三大顽疾”**——**P019（HETMM）** 解决“类内困难正常边界被简单样本淹没 + 缺件逻辑异常”，**P020（TailedCore）** 解决“脏库降噪误杀长尾稀有类”，**P021（ReMP-AD）** 解决“少样本参考图等权合并受类内变异噪声污染”。本期累计知识库正式突破 **21 篇论文 / 50 个乐高模块**！下面按 5-Idea 分层规则产出 5 个非硬凑、全部实现跨日复利联动的创新方案。\n\n---\n\n## 一、今日三篇论文速览与模块对比矩阵\n\n| ID | 论文标题 / 简题 | 会议/年份 | 核心领域 | 解决的核心痛点 | 提炼模块 ID | 信息完整度 | 详情笔记 |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n| P019 | HETMM（困难正常感知模板双向互匹配） | IJCV 2024 | 异常检测 / 工业质检 / 逻辑异常 | 简单正常主导边界致困难正常误报且漏缺件逻辑异常 | M045, M046 | Full PDF | [P019 笔记](../knowledge-base/papers/P019_2026-12-31_hetmm.md) |\n| P020 | TailedCore（长尾噪声少样本保护采样） | CVPR 2025 | 异常检测 / 抗噪学习 / 长尾分布 | 未知长尾+缺陷污染下“降噪即杀尾、采样即留噪” | M047, M048 | Full PDF | [P020 笔记](../knowledge-base/papers/P020_2026-12-31_tailedcore.md) |\n| P021 | ReMP-AD（检索增强多模态提示融合少样本 AD） | ICCV 2025 | 异常检测 / 少样本检测 / VLM | 参考图等权合并受变异噪声干扰且缺中间层先验聚焦 | M049, M050 | Full PDF | [P021 笔记](../knowledge-base/papers/P021_2026-12-31_remp-ad.md) |\n\n---\n\n## 二、今日三篇组合可行性诊断（Anti-Forcing 评估）\n\n- **总体判定**：`强互补（模块级可直接组合，痛点首尾相接；严禁把 WResNet101 256² + WRN-50 + CLIP ViT-L-14 518² 三套骨干硬堆串联）`\n- **逐对兼容性分析**：\n\n| 论文组合对 | 兼容性评级 | 真互补 / 假拼接说明 | 接口与假设冲突点 |\n| :--- | :--- | :--- | :--- |\n| P019 × P020 | `强互补（可直接组合）` | **P019 `M046` PTS 恰恰被 P020 击中死穴**：PTS 最远贪心在脏库下必选缺陷噪声！前置 P020 `M047`/`M048` 拆出干净头类与保护尾类后，PTS 再做边界压缩与热更新，首尾无缝衔接 | 需统一提取同一骨干的全局向量与多层局部特征 |\n| P019 × P021 | `局部模块可迁移` | 两者都在做检索抗干扰：P021 `M049` 在**参考图像级**用 `[CLS]` 动态降权不相关模板，P019 `M045` 在**空间局部窗**做双向互匹配；两者互补且均免训练 | 原生骨干不同（CNN vs CLIP），须在同一表征空间（如 DINOv2 或 Swin）执行 |\n| P020 × P021 | `局部模块可迁移` | P020 专注**建库期**长尾保护与清洗，P021 `M049` 专注**推理期**置信加权检索打分替代简单 1-NN | 建库/推理自然解耦，零架构冲突 |\n\n---\n\n## 三、核心创新 Idea 提案\n\n> 每日固定产出 **5 个分层 Idea 提案**，打破锚定、严守 Anti-Forcing 原则。本期 5 个 Idea **全部**显式跨日复用历史资产（覆盖 `P001, P002, P008, P012, P013, P015, P016, P017`），并主动绕开已在网页端标记 `rejected` 的方向。\n> - **Idea 1**：现有基线快验证 ｜ **Idea 2**：今日内核心耦合 + 跨日进阶 ｜ **Idea 3**：跳出导读·补强当前 `running` 主线 ｜ **Idea 4**：自由发散·顶会潜力 ｜ **Idea 5**：反直觉突破·范式跨界迁移\n\n### Idea 1（今日首推）：CTB-SparsePoly — 参考图像置信平衡 × 零阈值自适应稀疏原型检索的 AnomalyDINO `[现有基线快验证 | 跨日联动 | 模块重构]`\n\n- **来源血统**：主干 `AnomalyDINO`（现有 `DINOv2-S/14 224px` `[CLS]` + Patch 缓存） + 融入 `P021`（`M049` 免训练 `CTB` + 双残差 Eq. 6） + 跨日复用 `P016`（`M039` 零阈值 Sparsemax 替换 `P021` 硬阈值 `λ`） + `P013`（`M031` 跨图稀有度支持） + `P002`（`M006` 正常验证集 Z-Score 校准）\n- **实验基础定位**：`复用现有基线`（**零训练、无需新权重**，直接复用现有 `DINOv2-S/14` 的 `[CLS]` 与 Patch 特征缓存，CPU/单卡秒级跑通 MVP）\n- **目标痛点与动机**：多晶硅（Poly）正常参考库混有不同晶粒密度、亮度与拍摄批次的硅片；传统 `AnomalyDINO` 对所有参考图等权对待，异质参考会稀释最近邻精度。`P021` 的 `CTB` 提供了极简免训练的图像级置信赋权，但其 `GPR` 硬阈值 $\\lambda$ 在不同数据集间剧烈波动（VisA `0.72` vs MVTec `0.64`），直接照搬到 EL 数据集极难调参。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"待测图缓存 (CLS + Patch)\"] --> CTB[\"参考图置信平衡 CTB (P021 M049)\"]\n    REF[\"正常参考库缓存 (CLS + Patch)\"] --> CTB\n    CTB --> W[\"加权相似度矩阵 W_pro = W_cls * W_patch\"]\n    W --> SPM[\"零阈值 Sparsemax 自适应稀疏 (跨日 P016 M039)\"]\n    SPM --> PRO[\"融合原型 F_pro 与双残差分 M_mem\"]\n    PRO --> R[\"跨图 Top-X% 支持度核验 (跨日 P013 M031)\"]\n    R --> CAL[\"验证集 Z-Score 校准 (跨日 P002 M006)\"]\n    CAL --> O[\"输出低误报 Poly 异常图与图像分\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 用 `P016 M039`（概率单纯形 Sparsemax 投影）**原地替换** `P021 M049` 中域敏感的硬阈值 $\\lambda$（Eq. 4），让每个 Patch 根据 `CTB` 置信加权后的分布**自适应决定保留多少条对齐参考特征**（彻底消除 `0.64/0.72` 手工魔数）；\n  - 再借 `P021` Eq. (6) 的**“原型重建残差 + 1-NN 残差”双残差互补打分**，并叠加 `P013 M031` 跨图独立支持度，防止单张高权参考图偶发撞库压低真实微裂纹分数。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：固定 ELPV 组件 ID 分组协议（Image 指标）+ `UCF-EL`（Pixel 定位）；辅助冒烟用 `MVTec wood / cable` 4–16 shot。\n  - **对照基线**：原始 `AnomalyDINO`（1-NN）。\n  - **关键指标**：`I-AUROC`、`AP`、`FPR@95TPR`、细裂纹召回率、额外毫秒耗时。\n  - **核心消融组**：① 原版 1-NN；② `1-NN + CTB`；③ `ICTR` 硬阈值 $\\lambda\\in\\{0.6,0.65,0.7,0.75\\}$（展示敏感性）；④ `CTB + Sparsemax`（零阈值 `M039`）；⑤ 叠加 `M031 + M006`。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（零阈值 Sparsemax 彻底治愈 `ICTR` 硬阈值敏感痛点） | ⭐⭐⭐⭐⭐（纯矩阵运算，零训练零新权重，直接吃现有缓存） | 极低（CPU / 单卡秒级验证） | 风险：`CTB` 依赖 `[CLS]` 与晶粒风格相关性 → 在 1-shot 下先检查权重方差（Table 5 曾现微波动），必要时加温度阻尼 |\n\n---\n\n### Idea 2：CleanPTS-TailedBank — 长尾模式保护 × 抗污染困难正常压缩的工业热更新记忆库 `[今日内组合 | 跨日联动 | 模块重构]`\n\n- **来源血统**：主干 `P020`（`M047` TailSampler + `M048` 双路径抗噪记忆库） + 深度耦合 `P019`（`M046` OPTICS+最远困难正常压缩 PTS + `M045` ATMM 双向互匹配） + 跨日复用 `P012`（`M029` IQR 软置信审核）\n- **实验基础定位**：`需新建基线探索`（依托 `WResNet101 / WRN-50` 轻量免训练 CNN 特征；**无须训练神经网络**，只需离线跑一次压缩建库脚本）\n- **目标痛点与动机**：实际工业产线（如多型号光伏/PCB 混线且人工清洗不彻底）同时面临三大需求：**① 训练集混入少量缺陷噪声**、**② 稀有型号/罕见正常批次极少样本（长尾）**、**③ 产线需要极低延迟热更新与逻辑异常检出**。`P019` 的 `PTS` 能把库压缩至 60 张提速 5.5×（`26.1 FPS`），但其最远贪心策略遇脏库即崩溃；`P020` 的 `TailedCore` 能抗噪保尾，却缺少类内困难正常边界压缩和缺件逻辑互匹配。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    RAW[\"混杂脏库 + 长尾正常样本\"] --> TS[\"TailSampler 类规模预测 (P020 M047)\"]\n    TS --> HEAD[\"高频头类分区: LOF + IQR 软清洗 (P020 M048 / 跨日 P012 M029)\"]\n    TS --> TAIL[\"长尾稀有分区: 豁免清洗保护\"]\n    HEAD --> PTS[\"分桶 OPTICS + 困难正常边界压缩 PTS (P019 M046)\"]\n    TAIL --> AUD[\"二次置信核验防严重异常混入\"]\n    AUD --> MERGE[\"均衡洁净热更新记忆库\"]\n    PTS --> MERGE\n    MERGE --> ATMM[\"ATMM 局部窗双向互匹配 (P019 M045)\"]\n    ATMM --> O[\"实时低误报结构+逻辑异常图 (支持热更新)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 精准解除 `P019` 与 `P020` 的正面碰撞：先由 `TailSampler` 将未知混杂库拆分为“头类”与“尾类”——对头类用 `LOF` + `M029` IQR 清洗掉混入缺陷后再放心启用 `M046 PTS` 的**最远困难正常贪心**（此时选出的最远点不再是噪声，而是真正稀贵的困难正常边界！）；同时对尾类施加轻量二次审核，修正 `P020` Table 6 中因严重缺陷混入 `S_tail` 导致的头类掉点（`97.60→95.78`）。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec AD` 与 `VisA` 的 **Pareto / step(K=4) + 10% 噪声污染**协议（对齐 `P020`），外加 `MVTec SL / LOCO`（验证逻辑异常保留能力）。\n  - **对照基线**：`PatchCore`、`SoftPatch`、`TailedCore`（`P020`）、`HETMM-PTS`（`P019` 裸跑脏库）。\n  - **关键指标**：`I-AUC`（区分头类/尾类/全部）、`P-AUC`、`PRO`、模板库张数与 `FPS`。\n  - **核心消融组**：① `PTS` 裸跑脏库（证实最远贪心崩溃）；② `SoftPatch + PTS`（证实杀尾类）；③ `TailedCore` 全库（慢）；④ **`CleanPTS-TailedBank`**（快且保尾抗噪）；⑤ 推理期 1-NN vs `M045 ATMM`。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（精准化解两大顶刊模块“脏库 vs 边界压缩”正面冲突，兼得实时热更新） | ⭐⭐⭐⭐☆（全流程免训练，官方 `HETMM` 与 `TailedCore` 均已开源） | 低（单卡/CPU 离线建库，`60 sheets` 仅 `26.1 FPS` 级轻量推理） | 风险：极度异常的重度缺陷可能骗过全局向量进入尾类 → 限制尾类保护的 `M046` 配额上限并做 `M029` 软置信二次审核 |\n\n---\n\n### Idea 3：VPK-Guided-INP — 视觉显著先验反相门控的抗污染单图原型提取与区域精化 `[跳出导读 | 新基线探索 | 跨日联动]`\n\n- **来源血统**：直接补强用户当前 **`running`** 方案 `2026-12-29#idea-3`（`INP-SoftDinomaly`：`P015` `M036`、`M037`、`M038`） + **反相改写** `P021`（`M050` 免训练 `VPK` 视觉显著先验与连通域池化） + 跨日复用 `P017`（`M042` 正常置零正则思想）\n- **实验基础定位**：`需新建基线探索`（**跳出导读全新切口**：在 `INP-Former` 公开权重上零训练插入反相 `VPK` 掩膜作为前置探针，无需重新训 200 epochs；验证有收益后再考虑轻量微调）\n- **目标痛点与动机**：与 Day 6 Idea 2（从外部找锚点）正交，本方案思考另一个更本质的问题：**能不能完全不依赖外部正常参考库，在单图内部就把明显缺陷 Patch 挡在 `INP Extractor` 门外？** `P015` 的 `INP` 交叉注意力直接面向全图所有 Patch 提取正常原型，当缺陷面积稍大或对比极强时，原型查询 Query 仍会被吸引到异常区域。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    F[\"单图多层 Patch 特征 F_Q\"] --> VPK[\"图内 Top-m_k 自相似补值 VPK (P021 M050)\"]\n    VPK --> INV[\"反相软门控 W_norm = 1 - alpha * sigmoid(S_vpk)\"]\n    F --> INP[\"加权 INP 提取器 (跨日 P015 M036)\"]\n    INV --> INP\n    INP --> DEC[\"去残差 ReLU 解码器 (跨日 P015 M037)\"]\n    DEC --> MAP[\"逐点余弦重建误差图\"]\n    VPK --> REG[\"高响应连通域池化精化 (P021 M050)\"]\n    MAP --> REG\n    REG --> O[\"输出抗污染单图异常图与分数\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P021 M050` 原用于“**放大**异常区让 CLIP 关注”的 `VPK` 先验做**概念反相（inversion）**——在 `P015 M036` 提取单图正常原型的交叉注意力 Key 端施加负向软偏置（降低孤立可疑 Patch 成为“正常原型原料”的权重），而在解码后的异常定位端又正向复用连通区域池化（$m_\\alpha=0.2$）提升缺陷区域完整性！\n  - 一份零参数计算（单张 $N\\times N$ 余弦矩阵）同时承担**“提取端排异 + 输出端聚拢”**双重职责，完全无需外部记忆库。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec-AD`（重点监控 `Transistor`/`Cable`/大面积缺陷类）、`VisA` 与 `UCF-EL`。\n  - **对照基线**：原始 `INP-Former` 公开权重推理；Day 6 Idea 2 的外部 `M039` 体检对照。\n  - **关键指标**：`I-AUROC`、`P-AP`、`AUPRO`、中/大面积异常召回率、单图毫秒增量。\n  - **核心消融组**：① `INP-Former` 原版；② 仅加提取端反相 `VPK` 软掩膜（零训练）；③ 仅加输出端连通域池化；④ 两者联合；⑤ 对比不同 `m_k` 比例（`5%/15%/30%`）避免误屏蔽稀少正常纹理。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（巧妙反相复用 `VPK` 同时做提取端抗污染与输出端区域精化） | ⭐⭐⭐⭐☆（先挂载公开权重免训练探针，仅增一次单图矩阵乘法） | 低（单卡 batch=1，几乎无额外显存） | 风险：罕见正常边角/栅线在图内也很孤立，可能被 `VPK` 反相压低 → 改用温和软偏置并仅屏蔽 Top 极值区（与 `M036` 交叉对照） |\n\n---\n\n### Idea 4：MultiScale-ViT-ATMM — 高清多尺度特征上采样 × 稀疏字典双向互惠的通用结构与逻辑异常检测 `[自由发散 | 顶会潜力 | 跨日联动]`\n\n- **来源血统**：主干 `P019`（`M045` ATMM 双向互匹配） + 跨日复用 `P008`（`M018` JAFAR 0.7M 无 Value 高清上采样器） + `P016`（`M039` Sparsemax 自适应稀疏查询） + `P002`（`M006` 正常验证集 Z-Score 校准）\n- **实验基础定位**：`需新建基线探索`（**纯自由发散 / 顶会潜力主线**，跳出单一 ELPV 任务，直指统一**结构 + 逻辑异常检测**顶会基准 `MVTec LOCO` / `MVTec SL`；**全链条免训练**，直接加载公开 `DINOv2` + `JAFAR` 权重）\n- **目标痛点与动机**：`P019` Table 12 暴露了一个极有价值的反常现象——**`ATMM` 在 CNN（WResNet101）上 PRO 高达 `96.4%`，但一换成更强的 ViT 骨干 PRO 就暴跌至 `88.7%`（-7.7 点）**！根因是 ViT 的 `14×/16×` 粗下采样使 `n×m` 邻域搜索失去了像素级边缘精度，而传统 CNN 又缺乏基础视觉模型（VFM）的语义与少样本泛化能力。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图与少量正常模板 (DINOv2 + 原图)\"] --> J[\"JAFAR 0.7M 高清无失真上采样 (跨日 P008 M018)\"]\n    J --> F[\"多尺度高清特征图 (如 56x56 / 112x112)\"]\n    F --> FWD[\"前向稀疏窗口检索 Q->T (P019 M045 + P016 M039)\"]\n    F --> BWD[\"反向稀疏窗口检索 T->Q (P019 M045 + P016 M039)\"]\n    FWD --> CAL[\"验证集 Z-Score 双分支校准 (跨日 P002 M006)\"]\n    BWD --> CAL\n    CAL --> O[\"统一结构 + 逻辑异常检测图 (零训练)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - `P008 M018`（JAFAR）采用无 Value 投影凸组合，在恢复 `56²/112²` 高清空间边界的同时**严格保留原 VFM 的余弦度量几何**——这恰恰解开了 `P019 M045` 在 ViT 上 PRO 崩塌的枷锁；\n  - 再把 `ATMM` 内原先易受单点噪声影响的 `min(1-cos)` 升级为 `P016 M039` **局部窗口内 Sparsemax 稀疏凸组合残差**，令模型同时拥有 **VFM 的少样本泛化力 + CNN 级低 FPR 边界锐度 + 双向逻辑缺件检出能力**，且**零训练开销**！\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec LOCO`（核心验证逻辑异常）、`MVTec SL`、`MVTec AD` 与 `VisA`（4-shot 与全量双协议）。\n  - **对照基线**：`HETMM (WResNet101)`、`HETMM (ViT-B/16)`（复现 PRO 跌至 ~88.7%）、`LogSAD`（`P002`，全量 90.2%）。\n  - **关键指标**：结构 `I-AUC`、逻辑 `I-AUC`、总平均 `I-AUC`、**`PRO`**、`P-AP`、单图延迟/显存。\n  - **核心消融组**：① 原生 `DINOv2 + ATMM`（低分辨率）；② 双线性插值对照；③ **`+ JAFAR (M018)`**（核心验证是否救活 ViT PRO）；④ 将 `min` 替换为 **`Sparsemax (M039)`**；⑤ 叠加 `M006` 前/反向校准（对比硬相加 Eq. 6）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（精准定位并有望从机理上解决 `P019` Table 12 的 ViT PRO 崩塌悬案） | ⭐⭐⭐⭐☆（全部公开权重免训练，0.7M JAFAR 极轻） | 低至中（A100 下 `56²` 上采样仅 `4.0ms/0.6GB`，可先在 `56²` 测通） | 风险：局部窗双向 Sparsemax 算力随窗面积和模板数增长 → 搭配 `P019 M046` PTS 压缩模板至 30–60 张控耗时 |\n\n---\n\n### Idea 5：TailAware-CoMet — 全局类规模估计反哺置信元学习，破解参数化抗噪训练的“降噪即杀尾”悖论 `[反直觉突破 | 跨界迁移 | 跨日联动]`\n\n- **来源血统**：**反直觉跨界迁移** `P020`（`M047` 非参数几何类规模预测 TailSampler） → 注入跨日参数化抗噪训练 `P012`（`M029` IQR 饱和软降权 + `M030` 损失协方差自适应正则 MAML） + 重建主干 `P001`（`M001` 噪声瓶颈） / `P015`（`M038` 连续软挖掘）\n- **实验基础定位**：`需新建基线探索`（**跨范式研究方向**：把记忆库论文 `P020` 的非参数尾类几何统计，跨界迁入梯度训练式元学习框架 `P012`；未来也可反哺含 `0.333/0.666` 不确定标注与罕见晶粒批次的 ELPV 重建/监督分支）\n- **目标痛点与动机**：几乎所有抗噪异常检测论文（包括 `P012 CoMet`）都默认“训练集只有单一均匀分布的正常类”，因此用全局统一的 IQR 阈值 $t=Q_3+\\kappa(Q_3-Q_1)$ 给高异常分样本降权。**但在真实多类别或包含罕见正常纹理批次的脏数据集中，全局 IQR 会把“尾类/罕见正常样本”和“真缺陷噪声”一视同仁地降权压死**——让 `CoMet` 在长尾脏数据上遭遇和 `SoftPatch` 完全相同的“降噪即杀尾”悖论！\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    DATA[\"脏长尾训练集 (未知类别 + 10% 缺陷/噪声标注)\"] --> GAP[\"离线提取冻结全局嵌入 {e_i}\"]\n    GAP --> TS[\"TailSampler 估计每样本类规模 κ_i (跨界 P020 M047)\"]\n    TS --> BUCKET[\"按 κ_i 划分为头类密集桶 vs 尾类稀疏桶\"]\n    MODEL[\"重建/密度网络 (跨日 P001 M001 / P015 M038)\"] --> SCORE[\"实时异常分 a_θ(x_i)\"]\n    BUCKET --> IQR[\"桶内自适应 IQR 阈值 t(κ_i) 与尾类下界 w_min(κ_i)\"]\n    SCORE --> IQR\n    IQR --> WT[\"Tail-Aware 软置信权重 w_i (升级 P012 M029)\"]\n    WT --> MAML[\"损失协方差正则元学习外环 (跨日 P012 M030)\"]\n    MAML --> O[\"既抗噪声污染又保长尾类别的统一检测器\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P020 M047` 的无监督几何先验 $\\kappa_i$ 直接改造为 `P012 M029` 的**条件化阈值函数**：头类密集桶保持严格 IQR 降权（全力剿灭 10% 噪声缺陷），尾类稀疏桶自动抬高保护权重下界 $w_{\\min}(\\kappa_i)$ 并在 `M030` MAML 验证划分中实行**按 $\\kappa_i$ 分层抽样**（确保每轮外环验证既含头类也含尾类，防止元学习梯度只为头类优化）！\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec AD` 与 `VisA` 的 **Pareto / step(K=4) + 10% 污染**协议（对齐 `P020`），以及 `ELPV`（含罕见多晶批次与 `0.333/0.666` 不确定标注分组对照）。\n  - **对照基线**：原始 `CoMet-SN / CoMet-NF`（`P012`）、`Dinomaly`（`P001` 裸跑脏长尾）、`TailedCore`（`P020` 非参数记忆库参照）。\n  - **关键指标**：头类 `C_h` / 尾类 `C_t` / 总体 `I-AUROC` & `P-AUROC`、`Precision / Recall`（监控 `P012` Table 4 的精确率折损是否收敛）。\n  - **核心消融组**：① `CoMet` 全局 IQR 原版；② 仅加全局常数下界 `w_min`；③ **按 $\\kappa_i$ 分桶 IQR 与尾类保护下界**；④ 再叠加按 $\\kappa_i$ 分层 MAML 外环任务划分；⑤ 对比 `P012` Precision 折损变化。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（首次将非参数类规模估计耦合进置信元学习，系统性填补参数化长尾抗噪空白） | ⭐⭐⭐☆☆（需改动 `CoMet` 采样与损失脚本；`TailSampler` 本身仅离线跑一次） | 中（单卡 RTX 3090/4090，参考 `P012` `180 epochs`；可先在轻量 `SimpleNet` 头验证） | 风险：尾类本身若混有重度噪声会因高 `w_min` 损害收敛 → 先用 `P020` 干净尾类假设验证，再在尾类比例污染下测灵敏度 |\n\n---\n\n## 四、跨日知识库联动记录\n\n| 唤醒的历史资产 | 触发关联维度 | 如何在今日报告中被复用 / 为什么最终放弃 |\n| :--- | :--- | :--- |\n| `P016`（`M039` Sparsemax） | 接口替换 / 消除硬阈值 | 在 **Idea 1** 与 **Idea 4** 中分别替换 `P021 M049` 的敏感硬阈值 $\\lambda$ 和 `P019 M045` 的脆弱单点 `min` 匹配 |\n| `P015`（`M036`、`M037`、`M038`） | **用户当前 `running` 方向** `2026-12-29#idea-3` | 在 **Idea 3** 中引入 `P021 M050` 反相 `VPK` 掩膜，无需外部库即从源头抑制大面积缺陷污染 INP |\n| `P013`（`M031` 跨图稀有度） | **用户已收藏 `★`** `2026-12-29#idea-1` | 在 **Idea 1** 中叠加跨图独立支持度核验，防止高权重参考图单张偶发撞库压低裂纹分数 |\n| `P012`（`M029`、`M030` CoMet） | 抗噪软置信度互补 | 在 **Idea 2** 中二次审核 `S_tail`，在 **Idea 5** 中接受 `P020 M047` 类规模反哺以解决降噪杀尾 |\n| `P008`（`M018` JAFAR） | 修复 `P019` Table 12 ViT 瓶颈 | 在 **Idea 4** 中用 0.7M 无失真上采样器救活 ViT 特征上的 `ATMM` PRO 定位指标 |\n| `P001`（`M001`）、`P002`（`M006`）、`P017`（`M042`） | 重建主干、校准基础设施、正常置零思想 | 分别支撑 **Idea 1 / 3 / 4 / 5** 的校准、抗过泛化与正常先验正则 |\n| `2026-12-26#idea-2`（GrainEnv-AD）、`2026-12-27#idea-2`（DualSpace-AD / `M016`）、`2026-12-28#idea-1`（DualParadigm-EL / `M024`） | **网页端 `rejected` 主动避坑记录** | 今日 5 个 Idea **均已主动绕开**这 3 条已放弃路径（零边连入 `M016` / `M024`），不重复推荐 |\n\n---\n\n## 五、今日知识库增量日志\n\n- **新增论文**：`P019`（HETMM）、`P020`（TailedCore）、`P021`（ReMP-AD）→ 已追加至 [index.md](../knowledge-base/index.md)\n- **新增模块**：`M045`–`M050`（共 6 个，**里程碑突破 50 个模块！**）→ 已追加至 [module-bank.md](../knowledge-base/module-bank.md)\n- **本地 PDF 归档**：3 篇 Full PDF 已全部校验归档至 `pdfs/2026.12.31/`\n- **异常检测 3 日专题小结与下一步建议**：\n  1. **快验证首选（零训练）**：在现有 `DINOv2-S/14` 缓存上，将 **Day 6 Idea 1（`SparseSub-RareAD`）** 与 **Day 7 Idea 1（`CTB-SparsePoly`）** 放进同一张消融表对比（`1-NN` / `+CTB` / `+Sparsemax` / `+M031`）；\n  2. **跟进当前 `running` 方向**：为 `2026-12-29#idea-3`（`INP-SoftDinomaly`）平行对比 **Day 6 Idea 2（外部 6 原型 `M039` 体检）** vs **Day 7 Idea 3（内部反相 `VPK` 屏蔽）**；\n  3. **长尾抗噪/实时热更新独立线**：若关注真实混线脏数据部署，优先复现 **Idea 2（`CleanPTS-TailedBank`）**；若想冲通用逻辑异常顶会基准，优先验证 **Idea 4（`MultiScale-ViT-ATMM`）** 是否能把 ViT 的 PRO 从 `~88.7%` 拉回 `95%+`！\n"
    },
    {
      "id": "2026-12-30",
      "file": "daily-ideas/2026-12-30.md",
      "date": "2026-12-30",
      "dayIndex": 6,
      "title": "每日计算机论文 Idea 报告 · 2026-12-30（Day 6 · 异常检测专题 2/3）",
      "summary": "本期 3 篇 CCF-A 正式论文聚焦**“少样本字典查询重建 + 细粒度异常表征 + 提示空间概率流分布”**。其中 **P016（DictAS）** 与 **P018（Bayes-PFL）** 出自同一 CASIA 团队，**P017（FAPrompt）** 与 **P018** 共享 `CLIP ViT-L-14-336 @ 518px` 零样本框架（且 P017 直接包含 ELPV 光伏实验）。本期起正式启用 **5-Idea 分层发散规则**：既给出紧贴现有缓存的快验证与当前 `running` 方向补强，也主动跳出导读锚定，提供纯新基线组合、顶会级主动补拍研究与跨领域反直觉迁移。",
      "verdict": "`局部模块可迁移 + 底层思想高度互补（严禁把三个 CLIP ViT-L-14 模型机械堆叠推理）`",
      "newPapers": [
        "P016",
        "P017",
        "P018"
      ],
      "reusedPapers": [
        "P002",
        "P003",
        "P005",
        "P006",
        "P008",
        "P013",
        "P014",
        "P015"
      ],
      "ideasCount": 5,
      "ideas": [
        {
          "key": "2026-12-30#idea-1",
          "reportDate": "2026-12-30",
          "index": 1,
          "title": "SparseSub-RareAD — 温度校准稀疏字典重建 × 子集重采样不确定性门控的 AnomalyDINO",
          "badges": [
            "今日首推",
            "现有基线快验证",
            "今日内组合",
            "跨日联动"
          ],
          "lineage": "主干 `AnomalyDINO`（现有 `DINOv2-S/14 224px` 缓存基线） + 融入 `P016`（`M039` 概率单纯形稀疏查询 SPM） + 借鉴 `P018`（`M043` 多假设采样思想改造为子集重采样） + 跨日复用 `P013`（`M031` 跨图 Top-X% 支持稀有度） + `P002`（`M006` 验证集 Z-Score 校准）",
          "motivation": "单纯 1-NN（`AnomalyDINO`）遇到多晶硅正常晶粒的微小组合变体容易误报；直接套用稠密 Softmax 重建又容易把真实微裂纹“线性平滑”吞掉。若只做单次 `M039` 稀疏查询，当正常库包含高变异晶粒时，稀疏权重仍可能靠少量偶然 Patch 凑出低残差。同时用户导读提出“子集采样波动当不确定性”，但残差波动本身也可能源于正常纹理多样性——必须引入跨图独立支持度加以解耦。",
          "mermaid": "flowchart LR\n    I[\"待测图与缓存 Patch 特征 (DINOv2-S/14)\"] --> S[\"B 组固定大小子集采样 (借鉴 P018 M043)\"]\n    S --> D[\"温度校准 Sparsemax 稀疏重建 (P016 M039)\"]\n    D --> M1[\"中位残差 r_med 与活跃支持数 t*\"]\n    D --> M2[\"跨子集残差波动 IQR_r\"]\n    M1 --> R[\"跨图 Top-X% 独立支持度 (跨日 P013 M031)\"]\n    M2 --> G{\"波动高且需扩库复核?\"}\n    R --> C[\"正常验证集 Z-Score 校准 (跨日 P002 M006)\"]\n    G -->|\"是 (高不确定)\"| E[\"追加风格匹配子库复算 (可选 P014 M035)\"]\n    G -->|\"否 (高置信)\"| C\n    E --> C\n    C --> O[\"输出异常图与低误报图像分\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（把 Sparsemax 活跃支持熵、子集不确定性与跨图稀有度解耦耦合）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（纯矩阵运算，直接吃现有 DINOv2 缓存，无需训练）"
            },
            {
              "label": "算力/资源需求",
              "value": "极低（无需新权重，CPU/单卡可秒级跑通 MVP）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：`IQR_r` 波动可能主要反映正常晶粒多态而非错误 → 先做误差相关性检验，若不成立即砍掉门控只保留 `M039 + M031`"
            }
          ],
          "referencedPapers": [
            "P002",
            "P013",
            "P014",
            "P016",
            "P018"
          ],
          "referencedModules": [
            "M006",
            "M031",
            "M035",
            "M039",
            "M043"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `AnomalyDINO`（现有 `DINOv2-S/14 224px` 缓存基线） + 融入 `P016`（`M039` 概率单纯形稀疏查询 SPM） + 借鉴 `P018`（`M043` 多假设采样思想改造为子集重采样） + 跨日复用 `P013`（`M031` 跨图 Top-X% 支持稀有度） + `P002`（`M006` 验证集 Z-Score 校准）\n- **实验基础定位**：`复用现有基线`（**零训练、无需新权重**，直接跑在现有 `DINOv2-S/14` 特征缓存上；CPU/单卡均可秒级完成）\n- **目标痛点与动机**：单纯 1-NN（`AnomalyDINO`）遇到多晶硅正常晶粒的微小组合变体容易误报；直接套用稠密 Softmax 重建又容易把真实微裂纹“线性平滑”吞掉。若只做单次 `M039` 稀疏查询，当正常库包含高变异晶粒时，稀疏权重仍可能靠少量偶然 Patch 凑出低残差。同时用户导读提出“子集采样波动当不确定性”，但残差波动本身也可能源于正常纹理多样性——必须引入跨图独立支持度加以解耦。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图与缓存 Patch 特征 (DINOv2-S/14)\"] --> S[\"B 组固定大小子集采样 (借鉴 P018 M043)\"]\n    S --> D[\"温度校准 Sparsemax 稀疏重建 (P016 M039)\"]\n    D --> M1[\"中位残差 r_med 与活跃支持数 t*\"]\n    D --> M2[\"跨子集残差波动 IQR_r\"]\n    M1 --> R[\"跨图 Top-X% 独立支持度 (跨日 P013 M031)\"]\n    M2 --> G{\"波动高且需扩库复核?\"}\n    R --> C[\"正常验证集 Z-Score 校准 (跨日 P002 M006)\"]\n    G -->|\"是 (高不确定)\"| E[\"追加风格匹配子库复算 (可选 P014 M035)\"]\n    G -->|\"否 (高置信)\"| C\n    E --> C\n    C --> O[\"输出异常图与低误报图像分\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 不是把 `DictAS`、`Bayes-PFL`、`RareCLIP` 三套大模型堆在一起，而是利用 `M039` Sparsemax 的**天然副产物**（活跃原子数 $t^*$ 与加权支持分布）+ **多子集重采样残差离散度** $\\mathrm{IQR}_r$ + **跨图独立支持度** `M031` 构成三维正交诊断：\n    - *高 `IQR_r` + 高 `M031` 支持度* → 正常纹理多态（仅在个别子集缺样），安全扩库复核后降误报；\n    - *高残差 + 低 `M031` 支持度* → 真实缺陷（任何子集都难找多图共支持），保留高分不抑制！\n  - 此外引入温度缩放 $\\mathbf{z}/\\tau_s$ 修复 Sparsemax 在大正常库下退化为过稠密/单点的尺度敏感问题。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：① `MVTec cable / wood` 或 `VisA candle`（4-shot 快速冒烟）；② 固定 ELPV 组件 ID 分组协议（验证 Image 指标）+ `UCF-EL`（验证像素定位，严禁用旧 802 张反复调参）。\n  - **对照基线**：原始 `AnomalyDINO`（1-NN / Max Lookup）。\n  - **关键指标**：`I-AUROC`、`P-AUROC`、`AP`、`FPR@95TPR`、细裂纹召回率、单图耗时。\n  - **核心消融组**：① 1-NN 原版；② Dense Softmax；③ 单次 SPM（`M039`）；④ 温度校准 SPM；⑤ SPM + 子集重采样（**随机追加参考 vs 按 `IQR_r` 追加参考**，严格等计算预算）；⑥ 叠加 `M031` + `M006` 门控。重点验证“`IQR_r` 是否真的正相关于预测错误率”（AUROC of error detection）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把 Sparsemax 活跃支持熵、子集不确定性与跨图稀有度解耦耦合） | ⭐⭐⭐⭐⭐（纯矩阵运算，直接吃现有 DINOv2 缓存，无需训练） | 极低（无需新权重，CPU/单卡可秒级跑通 MVP） | 风险：`IQR_r` 波动可能主要反映正常晶粒多态而非错误 → 先做误差相关性检验，若不成立即砍掉门控只保留 `M039 + M031` |"
        },
        {
          "key": "2026-12-30#idea-2",
          "reportDate": "2026-12-30",
          "index": 2,
          "title": "SparseINP-CQC — 外部稀疏字典锚定与防过重建对比约束的 INP-Former 升级",
          "badges": [
            "跨日联动",
            "模块重构"
          ],
          "lineage": "直接补强用户当前 **`running`** 方案 `2026-12-29#idea-3`（`INP-SoftDinomaly`：`P015` `M036`、`M037`、`M038`） + 融入 `P016`（`M039` 外部稀疏字典 SPM + `M040` `L_CQC` 对比查询约束） + 跨日复用 `P014`（`M035` 网格码本 KL 对齐选样）",
          "motivation": "`P015`（INP-Former）Sec. 5 自陈的致命死穴是“**大面积/重复缺陷或与背景相似的逻辑异常会被 INP Extractor 吸入单图正常原型**”，导致整块漏检；用户目前正在推进 `2026-12-29#idea-3`（`INP-SoftDinomaly`），恰好需要一个**低成本且能防过重建的外部锚点**。",
          "mermaid": "flowchart LR\n    I[\"待测图特征 F_Q\"] --> INP[\"单图 INP 提取器 (跨日 P015 M036)\"]\n    REF[\"对齐外部正常参考图 (跨日 P014 M035)\"] --> EXT[\"外部稀疏字典 SPM (P016 M039)\"]\n    INP --> G{\"INP 原型是否被外部字典支持?\"}\n    EXT --> G\n    G -->|\"通过 (纯净正常)\"| DEC[\"去残差 ReLU 解码器 (跨日 P015 M037)\"]\n    G -->|\"污染警告 (疑似大面积缺陷)\"| REP[\"降权该原型并切换外部稀疏值重建\"]\n    REP --> DEC\n    DEC --> L[\"联合训练: L_sm (P015 M038) + L_CQC (P016 M040)\"]\n    L --> O[\"输出防漏检异常图与残差分数\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（仅体检 6 个原型以零级开销根治 INP 吸入异常盲区）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（阶段 1 无需重训，直接服务当前 `running` 方向）"
            },
            {
              "label": "算力/资源需求",
              "value": "低至中（单张 3090 batch=1 探针；阶段 2 仅微调少量步数）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：罕见正常晶粒可能被误判为“被污染原型” → 限制外部体检仅在多图对齐参考库（`M035`）匹配分较高时触发"
            }
          ],
          "referencedPapers": [
            "P014",
            "P015",
            "P016"
          ],
          "referencedModules": [
            "M035",
            "M036",
            "M037",
            "M038",
            "M039",
            "M040"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：直接补强用户当前 **`running`** 方案 `2026-12-29#idea-3`（`INP-SoftDinomaly`：`P015` `M036`、`M037`、`M038`） + 融入 `P016`（`M039` 外部稀疏字典 SPM + `M040` `L_CQC` 对比查询约束） + 跨日复用 `P014`（`M035` 网格码本 KL 对齐选样）\n- **实验基础定位**：`复用现有基线`（分两阶段：阶段 1 直接挂载 `INP-Former` 公开权重免训练加外部 `M039` 探针；阶段 2 仅微调轻量化解码/约束头，不从头重训 200 epochs）\n- **目标痛点与动机**：`P015`（INP-Former）Sec. 5 自陈的致命死穴是“**大面积/重复缺陷或与背景相似的逻辑异常会被 INP Extractor 吸入单图正常原型**”，导致整块漏检；用户目前正在推进 `2026-12-29#idea-3`（`INP-SoftDinomaly`），恰好需要一个**低成本且能防过重建的外部锚点**。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图特征 F_Q\"] --> INP[\"单图 INP 提取器 (跨日 P015 M036)\"]\n    REF[\"对齐外部正常参考图 (跨日 P014 M035)\"] --> EXT[\"外部稀疏字典 SPM (P016 M039)\"]\n    INP --> G{\"INP 原型是否被外部字典支持?\"}\n    EXT --> G\n    G -->|\"通过 (纯净正常)\"| DEC[\"去残差 ReLU 解码器 (跨日 P015 M037)\"]\n    G -->|\"污染警告 (疑似大面积缺陷)\"| REP[\"降权该原型并切换外部稀疏值重建\"]\n    REP --> DEC\n    DEC --> L[\"联合训练: L_sm (P015 M038) + L_CQC (P016 M040)\"]\n    L --> O[\"输出防漏检异常图与残差分数\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 并非把 `INP-Former` 和 `DictAS` 的两张热力图做平均，而是让外部正常字典 `M039` 直接介入**单图原型的纯洁度体检（INP Auditing）**：只对 $M=6$ 个单图原型做极轻量的 Sparsemax 查询（仅 6 次向量查询，几乎零开销！）。一旦某个原型无法被外部对齐字典稀疏解释（即大面积缺陷污染了该原型），立即降权并由外部稀疏重建值补位；同时在微调期用 `P016 M040` 的 $\\mathcal{L}_{CQC}$ 拉开合成异常与正常原型的重构间隔，协同 `P015 M038` 的连续软挖掘形成闭环。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：MVTec-AD（含 `Transistor` / `Cable` 等易触发 INP 吸收的类）+ `UCF-EL` 大面积暗斑/断栅子集。\n  - **对照基线**：原始 `INP-Former` 公开权重推理；`DictAS` 单图/4-shot 推理（先跑官方 `cable` 示例冒烟）。\n  - **关键指标**：`I-AUROC`、`P-AP`、`AUPRO`、**大面积缺陷召回率（Area > 5%）**、额外推理延迟。\n  - **核心消融组**：① `INP-Former` 原版；② 简单双图等权融合（对照拼接基线）；③ **仅对 6 个 INP 做外部 `M039` 体检**（无训练）；④ 叠加 `M035` 对齐选参考；⑤ 阶段 2 加入 `L_CQC`（`M040`）微调对比。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（仅体检 6 个原型以零级开销根治 INP 吸入异常盲区） | ⭐⭐⭐⭐☆（阶段 1 无需重训，直接服务当前 `running` 方向） | 低至中（单张 3090 batch=1 探针；阶段 2 仅微调少量步数） | 风险：罕见正常晶粒可能被误判为“被污染原型” → 限制外部体检仅在多图对齐参考库（`M035`）匹配分较高时触发 |"
        },
        {
          "key": "2026-12-30#idea-3",
          "reportDate": "2026-12-30",
          "index": 3,
          "title": "BayesFA-Prompt — 正常锚定复合细粒度提示的贝叶斯分布流化与零样本不确定性检测",
          "badges": [
            "跳出导读",
            "新基线探索",
            "今日内组合"
          ],
          "lineage": "主干 `P018`（`M043` ISD-IAD 平面流采样 + `M044` RCA 残差跨模态注意力） + 深度重构 `P017`（`M041` 正常锚定复合正交异常提示 CAP + `M042` 正常置零正则 Top-$M$ 异常先验 DAP & `L_prior`）",
          "motivation": "`P017`（FAPrompt）虽能学出 10 组细粒度异常提示并利用待测图 Top-$M$ 异常先验（在 ELPV 零样本达 `83.7/92.1%`），但仍是**无分布约束的点估计向量**，容易在长期训练后过拟合辅助类别，且缺乏跨模态视觉精化；而 `P018`（Bayes-PFL）拥有极佳的平面流分布正则（Fig. 4 训练全程单调不退化）和 `RCA` 模块，但它的异常状态分布 `IAD` 依然是**静态粗粒度自由向量**，看不见当前测试图自身的细微缺陷先验。",
          "mermaid": "flowchart LR\n    I[\"待测图 (518x518, CLIP ViT-L-14-336)\"] --> CAP[\"正常锚定复合正交提示库 (P017 M041)\"]\n    I --> DAP[\"Top-M 最可疑块异常先验与 L_prior (P017 M042)\"]\n    I --> ISD[\"上下文动态平面流 ISD (P018 M043)\"]\n    DAP --> IAD[\"先验条件化的细粒度异常状态流 cIAD (改造 P018 M043)\"]\n    CAP --> FUSE[\"MC R 次采样融合 (B*R 组细粒度动态提示)\"]\n    ISD --> FUSE\n    IAD --> FUSE\n    FUSE --> RCA[\"残差跨模态注意力对齐 (P018 M044)\"]\n    RCA --> O[\"均值异常图 + 采样方差图 (待验证)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（极具顶会潜力的零样本提示学习架构耦合，精准互填短板）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐☆☆（同构 `518px` CLIP 接口天然兼容，但需新建联合训练管线）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（单张 RTX 3090，参考 P018 约 20 epochs，`R=10` 推理约 400+ ms/图）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：流采样与 `L_prior` 双正则可能过度约束导致欠拟合 → 可逐步调低 KL 权重并用公开权重先验探针止损"
            }
          ],
          "referencedPapers": [
            "P017",
            "P018"
          ],
          "referencedModules": [
            "M041",
            "M042",
            "M043",
            "M044"
          ],
          "isCrossDay": false,
          "bodyMarkdown": "- **来源血统**：主干 `P018`（`M043` ISD-IAD 平面流采样 + `M044` RCA 残差跨模态注意力） + 深度重构 `P017`（`M041` 正常锚定复合正交异常提示 CAP + `M042` 正常置零正则 Top-$M$ 异常先验 DAP & `L_prior`）\n- **实验基础定位**：`需新建基线探索`（**刻意跳出导读思路**：用户尚未搭建过 `CLIP ViT-L-14-336 @ 518px` 零样本提示学习训练管线。最低起跑成本：先下载 `FAPrompt` 与 `Bayes-PFL` 官方公开权重做离线互补诊断，确认增益后再在单张 RTX 3090 联合微调 20 epochs）\n- **目标痛点与动机**：`P017`（FAPrompt）虽能学出 10 组细粒度异常提示并利用待测图 Top-$M$ 异常先验（在 ELPV 零样本达 `83.7/92.1%`），但仍是**无分布约束的点估计向量**，容易在长期训练后过拟合辅助类别，且缺乏跨模态视觉精化；而 `P018`（Bayes-PFL）拥有极佳的平面流分布正则（Fig. 4 训练全程单调不退化）和 `RCA` 模块，但它的异常状态分布 `IAD` 依然是**静态粗粒度自由向量**，看不见当前测试图自身的细微缺陷先验。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图 (518x518, CLIP ViT-L-14-336)\"] --> CAP[\"正常锚定复合正交提示库 (P017 M041)\"]\n    I --> DAP[\"Top-M 最可疑块异常先验与 L_prior (P017 M042)\"]\n    I --> ISD[\"上下文动态平面流 ISD (P018 M043)\"]\n    DAP --> IAD[\"先验条件化的细粒度异常状态流 cIAD (改造 P018 M043)\"]\n    CAP --> FUSE[\"MC R 次采样融合 (B*R 组细粒度动态提示)\"]\n    ISD --> FUSE\n    IAD --> FUSE\n    FUSE --> RCA[\"残差跨模态注意力对齐 (P018 M044)\"]\n    RCA --> O[\"均值异常图 + 采样方差图 (待验证)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `M042` 经 **`L_prior` 净化（正常图输出零向量）**后的样本异常先验 $\\Omega_x$ 注入 `M043` 异常状态流的初始高斯均值 $\\mu(\\mathbf{x}_f^a + \\Omega_x)$：\n    - 当输入为**正常图**时，$\\Omega_x \\to 0$，退化为稳健的静态 `IAD`（**根除 CoCoOp 式条件噪声污染正常提示**）；\n    - 当输入为**未知域异常图**（如新产线/医学/ELPV 缺陷）时，$\\Omega_x$ 精准把异常分布的采样中心推向该图真实的细微缺陷语义，再经 `RCA` 完成细粒度局部对齐！\n  - 这同时攻克了 `P017` “缺分布正则与 RCA” 和 `P018` “异常流盲目静态、颗粒度粗” 的两大核心短板。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：VisA ↔ MVTec-AD 互测零样本协议 + `ELPV` + `KSDD2` + `ISIC`（跨域泛化）。\n  - **对照基线**：`AnomalyCLIP`、`FAPrompt`（`P017` 原版）、`Bayes-PFL`（`P018` 原版）。\n  - **关键指标**：Image / Pixel `AUROC`、`AP`、`PRO`、跨 epoch 稳定性曲线（验证是否保留 Fig. 4 单调不退化）、采样方差与误差相关性（ECE / Error-AUROC）。\n  - **核心消融组**：① 公开权重离线得分互补探针（零训练先行止损）；② `Bayes-PFL` + `CAP`（`M041`）；③ `Bayes-PFL` + `DAP`（`M042` 无 `L_prior` vs 有 `L_prior`）；④ 完整 `BayesFA-Prompt`（`R=1/5/10` 耗时权衡）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（极具顶会潜力的零样本提示学习架构耦合，精准互填短板） | ⭐⭐⭐☆☆（同构 `518px` CLIP 接口天然兼容，但需新建联合训练管线） | 中（单张 RTX 3090，参考 P018 约 20 epochs，`R=10` 推理约 400+ ms/图） | 风险：流采样与 `L_prior` 双正则可能过度约束导致欠拟合 → 可逐步调低 KL 权重并用公开权重先验探针止损 |"
        },
        {
          "key": "2026-12-30#idea-4",
          "reportDate": "2026-12-30",
          "index": 4,
          "title": "ActIllum-UQ — 双源不确定性触发与跨光照互惠去反光的主动补拍异常检测",
          "badges": [
            "自由发散",
            "顶会潜力",
            "跨日联动"
          ],
          "lineage": "主干问题 `MVTec AD 2`（IJCV 2026）固定位置多光照场景 + 融合 `P016`（`M039` Sparsemax 活跃支持熵 $t^*$） + `P018`（`M043` 多假设采样波动） + 跨日复用 `P003`（`M007` Pre-Softmax 双向互惠跨图一致性） + `P002`（`M006` 正常验证集 Z-Score 校准）",
          "motivation": "真实工业质检最大的隐性痛点不是 backbone 不够大，而是**单帧成像的物理局限**（镜面反光遮蔽划痕或制造伪影）。现有主动检测与光照一致性文献已存在，但尚缺少一个系统验证：**在严格相同的额外拍摄预算（如 20%）下，无需额外训练决策网络，轻量双源不确定性触发 + 跨光照互惠去高光融合是否显著优于随机补拍？**",
          "mermaid": "flowchart LR\n    I1[\"第 1 次成像 I_1 (默认光照)\"] --> M[\"冻结检测器 + 稀疏字典/多假设 (P016 M039 / P018 M043)\"]\n    M --> S1[\"校准初始分 s_1 (跨日 P002 M006)\"]\n    M --> U[\"双源不确定性 u = 阈值接近度 + 采样波动 + 支持熵 t*\"]\n    U --> G{\"u 位于预算 top-20%?\"}\n    G -->|\"否 (高置信)\"| OUT1[\"直接输出 s_1 (拍摄次数 = 1)\"]\n    G -->|\"是 (拿不准)\"| I2[\"触发第 2 次补拍 I_2 (异光照同场景)\"]\n    I2 --> REC[\"跨光照 Pre-Softmax 互惠检验 (跨日 P003 M007)\"]\n    I1 --> REC\n    REC --> D[\"剥离随光照漂移的高光伪影, 增强物理稳定缺陷\"]\n    D --> OUT2[\"输出双帧融合判定 (拍摄次数 = 2)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（跳出“卷 AUROC +0.2%”内卷，直击工业物理成像与成本帕累托前沿）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（离线配对模拟，无需硬件与重训网络）"
            },
            {
              "label": "算力/资源需求",
              "value": "低（仅冻结推理 + 轻量统计触发，需先核查数据配对下载）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：独立场景样本数可能偏少、或全补拍无上界增益 → 第一步先查配对清单与全补拍上界，无收益立即止损"
            }
          ],
          "referencedPapers": [
            "P002",
            "P003",
            "P016",
            "P018"
          ],
          "referencedModules": [
            "M006",
            "M007",
            "M039",
            "M043"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干问题 `MVTec AD 2`（IJCV 2026）固定位置多光照场景 + 融合 `P016`（`M039` Sparsemax 活跃支持熵 $t^*$） + `P018`（`M043` 多假设采样波动） + 跨日复用 `P003`（`M007` Pre-Softmax 双向互惠跨图一致性） + `P002`（`M006` 正常验证集 Z-Score 校准）\n- **实验基础定位**：`需新建基线探索`（**纯自由发散 / 独立研究主线**，完全不受当前 ELPV/S3OD 基线限制；只需下载公开的 `MVTec AD 2` 透明瓶 `Vial` 等多光照配对子集，离线模拟补拍，**无需任何硬件设备**）\n- **目标痛点与动机**：真实工业质检最大的隐性痛点不是 backbone 不够大，而是**单帧成像的物理局限**（镜面反光遮蔽划痕或制造伪影）。现有主动检测与光照一致性文献已存在，但尚缺少一个系统验证：**在严格相同的额外拍摄预算（如 20%）下，无需额外训练决策网络，轻量双源不确定性触发 + 跨光照互惠去高光融合是否显著优于随机补拍？**\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I1[\"第 1 次成像 I_1 (默认光照)\"] --> M[\"冻结检测器 + 稀疏字典/多假设 (P016 M039 / P018 M043)\"]\n    M --> S1[\"校准初始分 s_1 (跨日 P002 M006)\"]\n    M --> U[\"双源不确定性 u = 阈值接近度 + 采样波动 + 支持熵 t*\"]\n    U --> G{\"u 位于预算 top-20%?\"}\n    G -->|\"否 (高置信)\"| OUT1[\"直接输出 s_1 (拍摄次数 = 1)\"]\n    G -->|\"是 (拿不准)\"| I2[\"触发第 2 次补拍 I_2 (异光照同场景)\"]\n    I2 --> REC[\"跨光照 Pre-Softmax 互惠检验 (跨日 P003 M007)\"]\n    I1 --> REC\n    REC --> D[\"剥离随光照漂移的高光伪影, 增强物理稳定缺陷\"]\n    D --> OUT2[\"输出双帧融合判定 (拍摄次数 = 2)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 相比单一“阈值附近补拍”基线，加入了两层物理/统计机制：① **触发端**结合决策边界距离与特征空间模糊度（`M039` 活跃支持熵 / `M043` 采样方差），区分“真的反光看不清”和“轻微但确定的异常”；② **融合端**利用 `P003 M007` 的未归一化双向互惠特性检查同一物理像素在两种光照下是否保持异常响应一致——**随光照移走/消失的是高光伪影，跨光照依然稳定互惠的是真实材质缺陷**。\n  - **严格止损与学术诚实**：绝不提前宣称首创；先验证“每次都补拍”本身是否有显著上界收益，若无则立刻停题。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec AD 2`（IJCV 2026）`Vial` 等含同场景多光照配对的测试集。**必做前置核验**：先脚本核查真实独立场景配对数与正负样本数（注：预印本表记 140 张测试图含 35 正常/105 异常，并非 140 独立场景；小样本仅作可行性验证，严格按**场景 ID** 分组，验证集定阈值、测试集只评价）。\n  - **对照基线**：① 只拍一次（下界）；② 每次都补拍（上界）；③ 随机补拍（固定 20% 预算）。\n  - **关键指标**：漏检数（FN）、正常件误报数（FP）、每件平均拍摄次数（Average Shots）、固定预算下的 `F1 / AP / 成本加权风险`。\n  - **核心消融组**：④ 仅阈值接近度触发；⑤ 双源不确定性触发（+`M039`/`M043`）；⑥ 简单双图平均/取最大融合 vs `M007` 跨光照互惠一致性融合。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（跳出“卷 AUROC +0.2%”内卷，直击工业物理成像与成本帕累托前沿） | ⭐⭐⭐⭐☆（离线配对模拟，无需硬件与重训网络） | 低（仅冻结推理 + 轻量统计触发，需先核查数据配对下载） | 风险：独立场景样本数可能偏少、或全补拍无上界增益 → 第一步先查配对清单与全补拍上界，无收益立即止损 |"
        },
        {
          "key": "2026-12-30#idea-5",
          "reportDate": "2026-12-30",
          "index": 5,
          "title": "ZeroTrain-SparseCut — 背景稀疏字典不可解释性驱动的无训练伪装与显著目标发现",
          "badges": [
            "反直觉突破",
            "跨界迁移",
            "跨日联动"
          ],
          "lineage": "**反直觉跨界迁移** `P016`（`M039` 概率单纯形稀疏字典查询 SPM） + 跨日联动用户已收藏方向 `2026-12-27#idea-3`（`JAFAR-DiffDual`）涉及的 `P006`（`M013` G2L 全局到局部背景检索） + `P008`（`M018` JAFAR 高清特征上采样） + `P005`（`M011` PC 特征一致性部件整合）",
          "motivation": "传统无监督伪装目标分割（如 `EASE`）通常用单个最近邻背景原型距离衡量“像不像背景”，但在复杂混合背景（例如“枯叶 + 树皮 + 阴影”交界处）中，正常背景 Patch 往往是**多种背景纹理的叠加**，1-NN 背景检索会把过渡区误判为前景目标！反直觉地翻转思路——**把异常检测中的“稀疏字典重建”搬过来当“混合背景可解释性模型”**：一个像素只要能被少数背景原子稀疏凸组合解释就是背景，只有“无法被任何背景组合解释”的残差区域才是真正的伪装目标！",
          "mermaid": "flowchart LR\n    I[\"输入图像 I\"] --> J[\"JAFAR 高清特征上采样 (跨日 P008 M018)\"]\n    ENV[\"预建环境背景库 (跨日 P006 M013 G2L)\"] --> SPM[\"背景稀疏字典查询 SPM (跨界 P016 M039)\"]\n    J --> SPM\n    SPM --> RES[\"不可解释残差图 E_bg (伪装前景概率)\"]\n    RES --> PC[\"特征一致性迭代部件整合 (跨日 P005 M011)\"]\n    PC --> O[\"零训练伪装前景 Mask (兼作 S3OD 独立背景证据)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（“异常检测稀疏字典 → 伪装分割混合背景可解释性”范式级跨界翻转）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（全链条免训练，可复用现有环境库与 JAFAR 权重）"
            },
            {
              "label": "算力/资源需求",
              "value": "低（无扩散生成与大模型推理，单卡/轻卡甚至 CPU 缓存可跑）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "风险：极强伪装物体局部可能被多样背景库线性拼出 → 限制 Sparsemax 温度 $\\tau_s$ 与最大支持数（Top-$K$ 预剪枝）防止过解释前景"
            }
          ],
          "referencedPapers": [
            "P005",
            "P006",
            "P008",
            "P016"
          ],
          "referencedModules": [
            "M011",
            "M013",
            "M018",
            "M039"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：**反直觉跨界迁移** `P016`（`M039` 概率单纯形稀疏字典查询 SPM） + 跨日联动用户已收藏方向 `2026-12-27#idea-3`（`JAFAR-DiffDual`）涉及的 `P006`（`M013` G2L 全局到局部背景检索） + `P008`（`M018` JAFAR 高清特征上采样） + `P005`（`M011` PC 特征一致性部件整合）\n- **实验基础定位**：`需新建基线探索`（**跨领域反直觉迁移**：脱离异常检测语境，直接服务于无监督伪装目标检测 `COD10K/CAMO` 与 `S3OD` 独立背景证据生成；全部组件均可**免训练复用公开权重/背景库**，CPU/轻卡友好）\n- **目标痛点与动机**：传统无监督伪装目标分割（如 `EASE`）通常用单个最近邻背景原型距离衡量“像不像背景”，但在复杂混合背景（例如“枯叶 + 树皮 + 阴影”交界处）中，正常背景 Patch 往往是**多种背景纹理的叠加**，1-NN 背景检索会把过渡区误判为前景目标！反直觉地翻转思路——**把异常检测中的“稀疏字典重建”搬过来当“混合背景可解释性模型”**：一个像素只要能被少数背景原子稀疏凸组合解释就是背景，只有“无法被任何背景组合解释”的残差区域才是真正的伪装目标！\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"输入图像 I\"] --> J[\"JAFAR 高清特征上采样 (跨日 P008 M018)\"]\n    ENV[\"预建环境背景库 (跨日 P006 M013 G2L)\"] --> SPM[\"背景稀疏字典查询 SPM (跨界 P016 M039)\"]\n    J --> SPM\n    SPM --> RES[\"不可解释残差图 E_bg (伪装前景概率)\"]\n    RES --> PC[\"特征一致性迭代部件整合 (跨日 P005 M011)\"]\n    PC --> O[\"零训练伪装前景 Mask (兼作 S3OD 独立背景证据)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P016 M039` 从“同类别工业正常库”反转迁入“异质混合自然背景库”：相比 `EASE`（`P006`）的硬阈值/单近邻背景减除，Sparsemax 的概率单纯形约束允许过渡区（阴影+草叶）用 2–3 个不同环境原型自然凸组合消解误报，而伪装目标虽在颜色上接近背景，在 `JAFAR` 高清纹理/边缘几何维度上仍会产生清晰的不可解释残差；再接 `P005 M011` 无训练部件整合自动合并碎裂的前景区域。\n  - 同时，这张残差图 $E_{\\text{bg}}$ 还能作为**即插即用的独立背景证据**反哺用户已收藏的 `S3OD` `DiffDual-Select` / `JAFAR-DiffDual` 原型！\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`COD10K` / `CAMO` / `CHAMELEON`（零样本/无监督伪装分割）；同时可在本地 `prototypes/s3od_diffdual` 管线上替换单背景证据做小规模验证。\n  - **对照基线**：`EASE`（仅 G2L 检索版，不用 48GB DiffPro）。\n  - **关键指标**：`S_m`、`E_m`、`wF`、`MAE`（伪装分割）；`Top-1 / Regret`（S3OD 候选纠错）。\n  - **核心消融组**：① `G2L` 1-NN 背景距离；② `G2L` + Dense Softmax 重建；③ `G2L` + `M039` 稀疏重建；④ 叠加 `M018` JAFAR 高清特征；⑤ 叠加 `M011` PC 部件整合。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（“异常检测稀疏字典 → 伪装分割混合背景可解释性”范式级跨界翻转） | ⭐⭐⭐⭐☆（全链条免训练，可复用现有环境库与 JAFAR 权重） | 低（无扩散生成与大模型推理，单卡/轻卡甚至 CPU 缓存可跑） | 风险：极强伪装物体局部可能被多样背景库线性拼出 → 限制 Sparsemax 温度 $\\tau_s$ 与最大支持数（Top-$K$ 预剪枝）防止过解释前景 |"
        }
      ],
      "bodyMarkdown": "# 每日计算机论文 Idea 报告 · 2026-12-30（Day 6 · 异常检测专题 2/3）\n\n> **今日总览**：本期 3 篇 CCF-A 正式论文聚焦**“少样本字典查询重建 + 细粒度异常表征 + 提示空间概率流分布”**。其中 **P016（DictAS）** 与 **P018（Bayes-PFL）** 出自同一 CASIA 团队，**P017（FAPrompt）** 与 **P018** 共享 `CLIP ViT-L-14-336 @ 518px` 零样本框架（且 P017 直接包含 ELPV 光伏实验）。本期起正式启用 **5-Idea 分层发散规则**：既给出紧贴现有缓存的快验证与当前 `running` 方向补强，也主动跳出导读锚定，提供纯新基线组合、顶会级主动补拍研究与跨领域反直觉迁移。\n\n---\n\n## 一、今日三篇论文速览与模块对比矩阵\n\n| ID | 论文标题 / 简题 | 会议/年份 | 核心领域 | 解决的核心痛点 | 提炼模块 ID | 信息完整度 | 详情笔记 |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n| P016 | DictAS（稀疏字典查询少样本异常分割） | ICCV 2025 | 异常检测 / 少样本分割 | 跨类 FSAS 依赖已见真实异常且稠密重建易过重建 | M039, M040 | Full PDF | [P016 笔记](../knowledge-base/papers/P016_2026-12-30_dictas.md) |\n| P017 | FAPrompt（细粒度异常提示学习零样本 AD） | ICCV 2025 | 异常检测 / 零样本 / ELPV | 单一粗提示难覆盖多样异常且图像级条件污染正常图 | M041, M042 | Full PDF | [P017 笔记](../knowledge-base/papers/P017_2026-12-30_faprompt.md) |\n| P018 | Bayes-PFL（贝叶斯提示流零样本 AD） | CVPR 2025 | 异常检测 / 零样本 / 贝叶斯 | 确定性单一提示缺乏分布正则易过拟合辅助类 | M043, M044 | Full PDF | [P018 笔记](../knowledge-base/papers/P018_2026-12-30_bayes-pfl.md) |\n\n> **核实说明（已读 Full PDF）**：\n> - `P016` Table 2 已报告单张 RTX 3090 4-shot 实测 `3.4 GB / 73.5 ms / AP 66.8±0.4%`；另外原文 p.8 正文将 `L_TAC` 与 `L_CQC` 的 AP 增益（`2.2% vs 1.8%`）写反，以 Table 3 为准（`w/o L_CQC` `-2.2`、`w/o L_TAC` `-1.8`）。\n> - `P017` Table 1 实测 **ELPV 零样本 `83.7 / 92.1%`（I-AUROC / AP）**，但为 MVTec 预训练后跨数据集零样本协议，**不可**与使用 Poly 正常库的 `AnomalyDINO 94.05%` 直接比数字。\n> - `P018` Table 3 在 RTX 3090 实测 `R=10` 约 `388.5 ms/图`（Image Ensemble `443.4 ms`），**但原文并未证明采样波动可以预测误判**——将其作为不确定性信号属于待验证研究假设。\n\n---\n\n## 二、今日三篇组合可行性诊断（Anti-Forcing 评估）\n\n- **总体判定**：`局部模块可迁移 + 底层思想高度互补（严禁把三个 CLIP ViT-L-14 模型机械堆叠推理）`\n- **逐对兼容性分析**：\n\n| 论文组合对 | 兼容性评级 | 真互补 / 假拼接说明 | 接口与假设冲突点 |\n| :--- | :--- | :--- | :--- |\n| P016 × P018 | `局部模块可迁移` | 同团队作品：P016 提供**正常侧稀疏组合重建**（`M039`），P018 提供**多假设分布采样思想**（`M043`）；迁移到同一冻结 DINOv2 特征空间做“多子集稀疏重建”零冲突 | 若强行拼完整网络：分辨率（`336²` vs `518²`）与协议（Few-shot 视觉字典 vs Zero-shot 文本流）均不一致 |\n| P017 × P018 | `强互补（可直接组合）` | 两者均采用 `CLIP ViT-L-14-336 @ 518px` 零样本协议：P017 解决**异常提示细粒度分解 + 正常置零先验**（`M041`/`M042`），P018 解决**提示分布正则防过拟合 + RCA 跨模态精化**（`M043`/`M044`） | 均需在辅助集（VisA/MVTec）联合重新训练轻量提示模块，不可直接拼两个已训好的 `.pth` |\n| P016 × P017 | `局部模块可迁移` | P016 的 `L_TAC`（`M040`）目前只用粗粒度 WinCLIP 手工提示，可直接替换为 P017 的复合细粒度提示（`M041`）以增强防过重建判别力 | 完整推理协议不同（FSAS vs ZSAD），仅适合训练阶段正则项替换 |\n\n---\n\n## 三、核心创新 Idea 提案\n\n> 每日固定产出 **5 个分层 Idea 提案**，打破输入导读的思维锚定，严守 Anti-Forcing 原则（绝不硬拼凑数）。本期显式跨日复用 **8 篇历史论文**，并主动绕开已在网页端标记 `rejected` 的方向。\n> - **Idea 1**：现有基线快验证 ｜ **Idea 2**：跨日联动进阶（补强当前 `running` 主线） ｜ **Idea 3**：跳出导读·新基线探索 ｜ **Idea 4**：自由发散·顶会潜力 ｜ **Idea 5**：反直觉突破·跨界迁移\n\n### Idea 1（今日首推）：SparseSub-RareAD — 温度校准稀疏字典重建 × 子集重采样不确定性门控的 AnomalyDINO `[现有基线快验证 | 今日内组合 | 跨日联动]`\n\n- **来源血统**：主干 `AnomalyDINO`（现有 `DINOv2-S/14 224px` 缓存基线） + 融入 `P016`（`M039` 概率单纯形稀疏查询 SPM） + 借鉴 `P018`（`M043` 多假设采样思想改造为子集重采样） + 跨日复用 `P013`（`M031` 跨图 Top-X% 支持稀有度） + `P002`（`M006` 验证集 Z-Score 校准）\n- **实验基础定位**：`复用现有基线`（**零训练、无需新权重**，直接跑在现有 `DINOv2-S/14` 特征缓存上；CPU/单卡均可秒级完成）\n- **目标痛点与动机**：单纯 1-NN（`AnomalyDINO`）遇到多晶硅正常晶粒的微小组合变体容易误报；直接套用稠密 Softmax 重建又容易把真实微裂纹“线性平滑”吞掉。若只做单次 `M039` 稀疏查询，当正常库包含高变异晶粒时，稀疏权重仍可能靠少量偶然 Patch 凑出低残差。同时用户导读提出“子集采样波动当不确定性”，但残差波动本身也可能源于正常纹理多样性——必须引入跨图独立支持度加以解耦。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图与缓存 Patch 特征 (DINOv2-S/14)\"] --> S[\"B 组固定大小子集采样 (借鉴 P018 M043)\"]\n    S --> D[\"温度校准 Sparsemax 稀疏重建 (P016 M039)\"]\n    D --> M1[\"中位残差 r_med 与活跃支持数 t*\"]\n    D --> M2[\"跨子集残差波动 IQR_r\"]\n    M1 --> R[\"跨图 Top-X% 独立支持度 (跨日 P013 M031)\"]\n    M2 --> G{\"波动高且需扩库复核?\"}\n    R --> C[\"正常验证集 Z-Score 校准 (跨日 P002 M006)\"]\n    G -->|\"是 (高不确定)\"| E[\"追加风格匹配子库复算 (可选 P014 M035)\"]\n    G -->|\"否 (高置信)\"| C\n    E --> C\n    C --> O[\"输出异常图与低误报图像分\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 不是把 `DictAS`、`Bayes-PFL`、`RareCLIP` 三套大模型堆在一起，而是利用 `M039` Sparsemax 的**天然副产物**（活跃原子数 $t^*$ 与加权支持分布）+ **多子集重采样残差离散度** $\\mathrm{IQR}_r$ + **跨图独立支持度** `M031` 构成三维正交诊断：\n    - *高 `IQR_r` + 高 `M031` 支持度* → 正常纹理多态（仅在个别子集缺样），安全扩库复核后降误报；\n    - *高残差 + 低 `M031` 支持度* → 真实缺陷（任何子集都难找多图共支持），保留高分不抑制！\n  - 此外引入温度缩放 $\\mathbf{z}/\\tau_s$ 修复 Sparsemax 在大正常库下退化为过稠密/单点的尺度敏感问题。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：① `MVTec cable / wood` 或 `VisA candle`（4-shot 快速冒烟）；② 固定 ELPV 组件 ID 分组协议（验证 Image 指标）+ `UCF-EL`（验证像素定位，严禁用旧 802 张反复调参）。\n  - **对照基线**：原始 `AnomalyDINO`（1-NN / Max Lookup）。\n  - **关键指标**：`I-AUROC`、`P-AUROC`、`AP`、`FPR@95TPR`、细裂纹召回率、单图耗时。\n  - **核心消融组**：① 1-NN 原版；② Dense Softmax；③ 单次 SPM（`M039`）；④ 温度校准 SPM；⑤ SPM + 子集重采样（**随机追加参考 vs 按 `IQR_r` 追加参考**，严格等计算预算）；⑥ 叠加 `M031` + `M006` 门控。重点验证“`IQR_r` 是否真的正相关于预测错误率”（AUROC of error detection）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把 Sparsemax 活跃支持熵、子集不确定性与跨图稀有度解耦耦合） | ⭐⭐⭐⭐⭐（纯矩阵运算，直接吃现有 DINOv2 缓存，无需训练） | 极低（无需新权重，CPU/单卡可秒级跑通 MVP） | 风险：`IQR_r` 波动可能主要反映正常晶粒多态而非错误 → 先做误差相关性检验，若不成立即砍掉门控只保留 `M039 + M031` |\n\n---\n\n### Idea 2：SparseINP-CQC — 外部稀疏字典锚定与防过重建对比约束的 INP-Former 升级 `[跨日联动 | 模块重构]`\n\n- **来源血统**：直接补强用户当前 **`running`** 方案 `2026-12-29#idea-3`（`INP-SoftDinomaly`：`P015` `M036`、`M037`、`M038`） + 融入 `P016`（`M039` 外部稀疏字典 SPM + `M040` `L_CQC` 对比查询约束） + 跨日复用 `P014`（`M035` 网格码本 KL 对齐选样）\n- **实验基础定位**：`复用现有基线`（分两阶段：阶段 1 直接挂载 `INP-Former` 公开权重免训练加外部 `M039` 探针；阶段 2 仅微调轻量化解码/约束头，不从头重训 200 epochs）\n- **目标痛点与动机**：`P015`（INP-Former）Sec. 5 自陈的致命死穴是“**大面积/重复缺陷或与背景相似的逻辑异常会被 INP Extractor 吸入单图正常原型**”，导致整块漏检；用户目前正在推进 `2026-12-29#idea-3`（`INP-SoftDinomaly`），恰好需要一个**低成本且能防过重建的外部锚点**。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图特征 F_Q\"] --> INP[\"单图 INP 提取器 (跨日 P015 M036)\"]\n    REF[\"对齐外部正常参考图 (跨日 P014 M035)\"] --> EXT[\"外部稀疏字典 SPM (P016 M039)\"]\n    INP --> G{\"INP 原型是否被外部字典支持?\"}\n    EXT --> G\n    G -->|\"通过 (纯净正常)\"| DEC[\"去残差 ReLU 解码器 (跨日 P015 M037)\"]\n    G -->|\"污染警告 (疑似大面积缺陷)\"| REP[\"降权该原型并切换外部稀疏值重建\"]\n    REP --> DEC\n    DEC --> L[\"联合训练: L_sm (P015 M038) + L_CQC (P016 M040)\"]\n    L --> O[\"输出防漏检异常图与残差分数\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 并非把 `INP-Former` 和 `DictAS` 的两张热力图做平均，而是让外部正常字典 `M039` 直接介入**单图原型的纯洁度体检（INP Auditing）**：只对 $M=6$ 个单图原型做极轻量的 Sparsemax 查询（仅 6 次向量查询，几乎零开销！）。一旦某个原型无法被外部对齐字典稀疏解释（即大面积缺陷污染了该原型），立即降权并由外部稀疏重建值补位；同时在微调期用 `P016 M040` 的 $\\mathcal{L}_{CQC}$ 拉开合成异常与正常原型的重构间隔，协同 `P015 M038` 的连续软挖掘形成闭环。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：MVTec-AD（含 `Transistor` / `Cable` 等易触发 INP 吸收的类）+ `UCF-EL` 大面积暗斑/断栅子集。\n  - **对照基线**：原始 `INP-Former` 公开权重推理；`DictAS` 单图/4-shot 推理（先跑官方 `cable` 示例冒烟）。\n  - **关键指标**：`I-AUROC`、`P-AP`、`AUPRO`、**大面积缺陷召回率（Area > 5%）**、额外推理延迟。\n  - **核心消融组**：① `INP-Former` 原版；② 简单双图等权融合（对照拼接基线）；③ **仅对 6 个 INP 做外部 `M039` 体检**（无训练）；④ 叠加 `M035` 对齐选参考；⑤ 阶段 2 加入 `L_CQC`（`M040`）微调对比。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（仅体检 6 个原型以零级开销根治 INP 吸入异常盲区） | ⭐⭐⭐⭐☆（阶段 1 无需重训，直接服务当前 `running` 方向） | 低至中（单张 3090 batch=1 探针；阶段 2 仅微调少量步数） | 风险：罕见正常晶粒可能被误判为“被污染原型” → 限制外部体检仅在多图对齐参考库（`M035`）匹配分较高时触发 |\n\n---\n\n### Idea 3：BayesFA-Prompt — 正常锚定复合细粒度提示的贝叶斯分布流化与零样本不确定性检测 `[跳出导读 | 新基线探索 | 今日内组合]`\n\n- **来源血统**：主干 `P018`（`M043` ISD-IAD 平面流采样 + `M044` RCA 残差跨模态注意力） + 深度重构 `P017`（`M041` 正常锚定复合正交异常提示 CAP + `M042` 正常置零正则 Top-$M$ 异常先验 DAP & `L_prior`）\n- **实验基础定位**：`需新建基线探索`（**刻意跳出导读思路**：用户尚未搭建过 `CLIP ViT-L-14-336 @ 518px` 零样本提示学习训练管线。最低起跑成本：先下载 `FAPrompt` 与 `Bayes-PFL` 官方公开权重做离线互补诊断，确认增益后再在单张 RTX 3090 联合微调 20 epochs）\n- **目标痛点与动机**：`P017`（FAPrompt）虽能学出 10 组细粒度异常提示并利用待测图 Top-$M$ 异常先验（在 ELPV 零样本达 `83.7/92.1%`），但仍是**无分布约束的点估计向量**，容易在长期训练后过拟合辅助类别，且缺乏跨模态视觉精化；而 `P018`（Bayes-PFL）拥有极佳的平面流分布正则（Fig. 4 训练全程单调不退化）和 `RCA` 模块，但它的异常状态分布 `IAD` 依然是**静态粗粒度自由向量**，看不见当前测试图自身的细微缺陷先验。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测图 (518x518, CLIP ViT-L-14-336)\"] --> CAP[\"正常锚定复合正交提示库 (P017 M041)\"]\n    I --> DAP[\"Top-M 最可疑块异常先验与 L_prior (P017 M042)\"]\n    I --> ISD[\"上下文动态平面流 ISD (P018 M043)\"]\n    DAP --> IAD[\"先验条件化的细粒度异常状态流 cIAD (改造 P018 M043)\"]\n    CAP --> FUSE[\"MC R 次采样融合 (B*R 组细粒度动态提示)\"]\n    ISD --> FUSE\n    IAD --> FUSE\n    FUSE --> RCA[\"残差跨模态注意力对齐 (P018 M044)\"]\n    RCA --> O[\"均值异常图 + 采样方差图 (待验证)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `M042` 经 **`L_prior` 净化（正常图输出零向量）**后的样本异常先验 $\\Omega_x$ 注入 `M043` 异常状态流的初始高斯均值 $\\mu(\\mathbf{x}_f^a + \\Omega_x)$：\n    - 当输入为**正常图**时，$\\Omega_x \\to 0$，退化为稳健的静态 `IAD`（**根除 CoCoOp 式条件噪声污染正常提示**）；\n    - 当输入为**未知域异常图**（如新产线/医学/ELPV 缺陷）时，$\\Omega_x$ 精准把异常分布的采样中心推向该图真实的细微缺陷语义，再经 `RCA` 完成细粒度局部对齐！\n  - 这同时攻克了 `P017` “缺分布正则与 RCA” 和 `P018` “异常流盲目静态、颗粒度粗” 的两大核心短板。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：VisA ↔ MVTec-AD 互测零样本协议 + `ELPV` + `KSDD2` + `ISIC`（跨域泛化）。\n  - **对照基线**：`AnomalyCLIP`、`FAPrompt`（`P017` 原版）、`Bayes-PFL`（`P018` 原版）。\n  - **关键指标**：Image / Pixel `AUROC`、`AP`、`PRO`、跨 epoch 稳定性曲线（验证是否保留 Fig. 4 单调不退化）、采样方差与误差相关性（ECE / Error-AUROC）。\n  - **核心消融组**：① 公开权重离线得分互补探针（零训练先行止损）；② `Bayes-PFL` + `CAP`（`M041`）；③ `Bayes-PFL` + `DAP`（`M042` 无 `L_prior` vs 有 `L_prior`）；④ 完整 `BayesFA-Prompt`（`R=1/5/10` 耗时权衡）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（极具顶会潜力的零样本提示学习架构耦合，精准互填短板） | ⭐⭐⭐☆☆（同构 `518px` CLIP 接口天然兼容，但需新建联合训练管线） | 中（单张 RTX 3090，参考 P018 约 20 epochs，`R=10` 推理约 400+ ms/图） | 风险：流采样与 `L_prior` 双正则可能过度约束导致欠拟合 → 可逐步调低 KL 权重并用公开权重先验探针止损 |\n\n---\n\n### Idea 4：ActIllum-UQ — 双源不确定性触发与跨光照互惠去反光的主动补拍异常检测 `[自由发散 | 顶会潜力 | 跨日联动]`\n\n- **来源血统**：主干问题 `MVTec AD 2`（IJCV 2026）固定位置多光照场景 + 融合 `P016`（`M039` Sparsemax 活跃支持熵 $t^*$） + `P018`（`M043` 多假设采样波动） + 跨日复用 `P003`（`M007` Pre-Softmax 双向互惠跨图一致性） + `P002`（`M006` 正常验证集 Z-Score 校准）\n- **实验基础定位**：`需新建基线探索`（**纯自由发散 / 独立研究主线**，完全不受当前 ELPV/S3OD 基线限制；只需下载公开的 `MVTec AD 2` 透明瓶 `Vial` 等多光照配对子集，离线模拟补拍，**无需任何硬件设备**）\n- **目标痛点与动机**：真实工业质检最大的隐性痛点不是 backbone 不够大，而是**单帧成像的物理局限**（镜面反光遮蔽划痕或制造伪影）。现有主动检测与光照一致性文献已存在，但尚缺少一个系统验证：**在严格相同的额外拍摄预算（如 20%）下，无需额外训练决策网络，轻量双源不确定性触发 + 跨光照互惠去高光融合是否显著优于随机补拍？**\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I1[\"第 1 次成像 I_1 (默认光照)\"] --> M[\"冻结检测器 + 稀疏字典/多假设 (P016 M039 / P018 M043)\"]\n    M --> S1[\"校准初始分 s_1 (跨日 P002 M006)\"]\n    M --> U[\"双源不确定性 u = 阈值接近度 + 采样波动 + 支持熵 t*\"]\n    U --> G{\"u 位于预算 top-20%?\"}\n    G -->|\"否 (高置信)\"| OUT1[\"直接输出 s_1 (拍摄次数 = 1)\"]\n    G -->|\"是 (拿不准)\"| I2[\"触发第 2 次补拍 I_2 (异光照同场景)\"]\n    I2 --> REC[\"跨光照 Pre-Softmax 互惠检验 (跨日 P003 M007)\"]\n    I1 --> REC\n    REC --> D[\"剥离随光照漂移的高光伪影, 增强物理稳定缺陷\"]\n    D --> OUT2[\"输出双帧融合判定 (拍摄次数 = 2)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 相比单一“阈值附近补拍”基线，加入了两层物理/统计机制：① **触发端**结合决策边界距离与特征空间模糊度（`M039` 活跃支持熵 / `M043` 采样方差），区分“真的反光看不清”和“轻微但确定的异常”；② **融合端**利用 `P003 M007` 的未归一化双向互惠特性检查同一物理像素在两种光照下是否保持异常响应一致——**随光照移走/消失的是高光伪影，跨光照依然稳定互惠的是真实材质缺陷**。\n  - **严格止损与学术诚实**：绝不提前宣称首创；先验证“每次都补拍”本身是否有显著上界收益，若无则立刻停题。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`MVTec AD 2`（IJCV 2026）`Vial` 等含同场景多光照配对的测试集。**必做前置核验**：先脚本核查真实独立场景配对数与正负样本数（注：预印本表记 140 张测试图含 35 正常/105 异常，并非 140 独立场景；小样本仅作可行性验证，严格按**场景 ID** 分组，验证集定阈值、测试集只评价）。\n  - **对照基线**：① 只拍一次（下界）；② 每次都补拍（上界）；③ 随机补拍（固定 20% 预算）。\n  - **关键指标**：漏检数（FN）、正常件误报数（FP）、每件平均拍摄次数（Average Shots）、固定预算下的 `F1 / AP / 成本加权风险`。\n  - **核心消融组**：④ 仅阈值接近度触发；⑤ 双源不确定性触发（+`M039`/`M043`）；⑥ 简单双图平均/取最大融合 vs `M007` 跨光照互惠一致性融合。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（跳出“卷 AUROC +0.2%”内卷，直击工业物理成像与成本帕累托前沿） | ⭐⭐⭐⭐☆（离线配对模拟，无需硬件与重训网络） | 低（仅冻结推理 + 轻量统计触发，需先核查数据配对下载） | 风险：独立场景样本数可能偏少、或全补拍无上界增益 → 第一步先查配对清单与全补拍上界，无收益立即止损 |\n\n---\n\n### Idea 5：ZeroTrain-SparseCut — 背景稀疏字典不可解释性驱动的无训练伪装与显著目标发现 `[反直觉突破 | 跨界迁移 | 跨日联动]`\n\n- **来源血统**：**反直觉跨界迁移** `P016`（`M039` 概率单纯形稀疏字典查询 SPM） + 跨日联动用户已收藏方向 `2026-12-27#idea-3`（`JAFAR-DiffDual`）涉及的 `P006`（`M013` G2L 全局到局部背景检索） + `P008`（`M018` JAFAR 高清特征上采样） + `P005`（`M011` PC 特征一致性部件整合）\n- **实验基础定位**：`需新建基线探索`（**跨领域反直觉迁移**：脱离异常检测语境，直接服务于无监督伪装目标检测 `COD10K/CAMO` 与 `S3OD` 独立背景证据生成；全部组件均可**免训练复用公开权重/背景库**，CPU/轻卡友好）\n- **目标痛点与动机**：传统无监督伪装目标分割（如 `EASE`）通常用单个最近邻背景原型距离衡量“像不像背景”，但在复杂混合背景（例如“枯叶 + 树皮 + 阴影”交界处）中，正常背景 Patch 往往是**多种背景纹理的叠加**，1-NN 背景检索会把过渡区误判为前景目标！反直觉地翻转思路——**把异常检测中的“稀疏字典重建”搬过来当“混合背景可解释性模型”**：一个像素只要能被少数背景原子稀疏凸组合解释就是背景，只有“无法被任何背景组合解释”的残差区域才是真正的伪装目标！\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"输入图像 I\"] --> J[\"JAFAR 高清特征上采样 (跨日 P008 M018)\"]\n    ENV[\"预建环境背景库 (跨日 P006 M013 G2L)\"] --> SPM[\"背景稀疏字典查询 SPM (跨界 P016 M039)\"]\n    J --> SPM\n    SPM --> RES[\"不可解释残差图 E_bg (伪装前景概率)\"]\n    RES --> PC[\"特征一致性迭代部件整合 (跨日 P005 M011)\"]\n    PC --> O[\"零训练伪装前景 Mask (兼作 S3OD 独立背景证据)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P016 M039` 从“同类别工业正常库”反转迁入“异质混合自然背景库”：相比 `EASE`（`P006`）的硬阈值/单近邻背景减除，Sparsemax 的概率单纯形约束允许过渡区（阴影+草叶）用 2–3 个不同环境原型自然凸组合消解误报，而伪装目标虽在颜色上接近背景，在 `JAFAR` 高清纹理/边缘几何维度上仍会产生清晰的不可解释残差；再接 `P005 M011` 无训练部件整合自动合并碎裂的前景区域。\n  - 同时，这张残差图 $E_{\\text{bg}}$ 还能作为**即插即用的独立背景证据**反哺用户已收藏的 `S3OD` `DiffDual-Select` / `JAFAR-DiffDual` 原型！\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：`COD10K` / `CAMO` / `CHAMELEON`（零样本/无监督伪装分割）；同时可在本地 `prototypes/s3od_diffdual` 管线上替换单背景证据做小规模验证。\n  - **对照基线**：`EASE`（仅 G2L 检索版，不用 48GB DiffPro）。\n  - **关键指标**：`S_m`、`E_m`、`wF`、`MAE`（伪装分割）；`Top-1 / Regret`（S3OD 候选纠错）。\n  - **核心消融组**：① `G2L` 1-NN 背景距离；② `G2L` + Dense Softmax 重建；③ `G2L` + `M039` 稀疏重建；④ 叠加 `M018` JAFAR 高清特征；⑤ 叠加 `M011` PC 部件整合。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（“异常检测稀疏字典 → 伪装分割混合背景可解释性”范式级跨界翻转） | ⭐⭐⭐⭐☆（全链条免训练，可复用现有环境库与 JAFAR 权重） | 低（无扩散生成与大模型推理，单卡/轻卡甚至 CPU 缓存可跑） | 风险：极强伪装物体局部可能被多样背景库线性拼出 → 限制 Sparsemax 温度 $\\tau_s$ 与最大支持数（Top-$K$ 预剪枝）防止过解释前景 |\n\n---\n\n## 四、跨日知识库联动记录\n\n| 唤醒的历史资产 | 触发关联维度 | 如何在今日报告中被复用 / 为什么最终放弃 |\n| :--- | :--- | :--- |\n| `P015`（`M036`、`M037`、`M038`） | **用户当前 `running` 方向** `2026-12-29#idea-3` + 痛点互补 | 在 **Idea 2** 中用 `P016` `M039` 外部字典体检 6 个单图 INP 原型纯洁度并叠加 `M040` `L_CQC`，直击 P015 Sec. 5 大面积缺陷被吸入原型的局限 |\n| `P013`（`M031` 跨图稀有度） | **用户已收藏 `★`** `2026-12-29#idea-1` + 接口兼容 | 在 **Idea 1** 中与 `M039` 稀疏残差和子集波动解耦正常晶粒多态与真实缺陷 |\n| `P014`（`M035` 网格码本 KL 对齐） | 接口兼容 / 参考选样补强 | 在 **Idea 1 / Idea 2** 中用于构建风格对齐参考子库，防止稀缺正常晶粒批次被误判 |\n| `P002`（`M006` Z-Score 校准） | 通用异构分数校准基础设施 | 在 **Idea 1 / Idea 4** 中对齐稀疏残差、稀有度与多光照触发分数尺度 |\n| `P003`（`M007` Pre-Softmax 双向互惠） | 跨视图几何/物理一致性迁移 | 在 **Idea 4** 中迁移至 `MVTec AD 2` 跨光照同场景配对，剥离随光照漂移的高光伪影 |\n| `P005`（`M011` PC）、`P006`（`M013` G2L）、`P008`（`M018` JAFAR） | **用户已收藏 `★`** `2026-12-27#idea-3` + 跨领域迁移 | 在 **Idea 5** 中与反直觉翻转的 `P016 M039` 组成零训练“混合背景可解释性”伪装分割与 S3OD 背景证据升级 |\n| `2026-12-26#idea-2`（GrainEnv-AD）、`2026-12-27#idea-2`（DualSpace-AD / `M016`）、`2026-12-28#idea-1`（DualParadigm-EL / `M024`） | **网页端 `rejected` 主动避坑记录** | 今日 5 个 Idea **均已主动绕开**这 3 条已放弃路径（零边连入 `M016` / `M024`），不重复推荐 |\n\n---\n\n## 五、今日知识库增量日志\n\n- **新增论文**：`P016`（DictAS）、`P017`（FAPrompt）、`P018`（Bayes-PFL）→ 已追加至 [index.md](../knowledge-base/index.md)\n- **新增模块**：`M039`–`M044`（共 6 个，累计 **44 个**）→ 已追加至 [module-bank.md](../knowledge-base/module-bank.md)\n- **本地 PDF 归档**：3 篇 Full PDF 已全部校验归档至 `pdfs/2026.12.30/`\n- **待跟进事项 / 下一步建议**：\n  1. **最低成本冒烟**：按导读提示先跑 `DictAS` 官方 `test_single_image.py`（VisA 权重 + 自带 `cable` 示例，**务必换全新输出目录**），同时在现有 `DINOv2-S/14` 缓存上试写 **Idea 1（`SparseSub-RareAD`）** 验证 `IQR_r` 误差预测相关性；\n  2. **跟进当前 `running` 方向**：为 `2026-12-29#idea-3`（`INP-SoftDinomaly`）追加 **Idea 2** 的 6 原型外部稀疏体检对比；\n  3. **独立高潜力探针**：核查 `MVTec AD 2` `Vial` 多光照真实场景配对清单，先测“全补拍 vs 只拍一次”上界（**Idea 4**）；\n  4. **小提示**：你标记放弃的 3 个 Idea 备注目前仍为空，顺手在网页「已放弃 Idea」栏补写一句放弃原因，后续避坑会更精准。\n"
    },
    {
      "id": "2026-12-29",
      "file": "daily-ideas/2026-12-29.md",
      "date": "2026-12-29",
      "dayIndex": 5,
      "title": "每日计算机论文 Idea 报告 · 2026-12-29（Day 5）",
      "summary": "异常检测专题第 1/3 天聚焦“**如何减少正常纹理误报**”，三篇正式 CCF-A 论文恰好覆盖**跨图统计支持度（RareCLIP）× 异常判别特征空间（ADPretrain）× 单图内在正常原型（INP-Former）**三个正交维度；其中最值得零训练当天落地的首选方案是 **Idea 1 `DualRef-RareINP`**——直接复用现有 `DINOv2-S/14 (224px)` Poly 缓存，并延续已收藏主线 `GrainEnv-AD`（`P006 M013` + `P002 M006`），严守单卡低算力预算，同时主动避开了你已放弃的 `DualSpace-AD (M016)` 与 `DualParadigm-EL (M024)` 路线。",
      "verdict": "`局部模块可迁移 + 底层机制强互补（按骨干与算力分层落地，切忌强拼三套异构权重）`",
      "newPapers": [
        "P013",
        "P014",
        "P015"
      ],
      "reusedPapers": [
        "P001",
        "P002",
        "P003",
        "P006",
        "P012"
      ],
      "ideasCount": 3,
      "ideas": [
        {
          "key": "2026-12-29#idea-1",
          "reportDate": "2026-12-29",
          "index": 1,
          "title": "DualRef-RareINP — 跨图稀有度支持与图内正常原型双参照门控 AnomalyDINO",
          "badges": [
            "今日首推",
            "今日内组合",
            "跨日联动"
          ],
          "lineage": "主干 `AnomalyDINO`（现有 `DINOv2-S/14`, `224px` Poly 缓存，零训练零新网络） + 融入 `P013`（`M031` 跨图独立支持度 Top-$X\\%$ 稀有度评分） + 融入 `P015`（`M036` 图内内在正常原型思想的免训练低分锚定版） + 跨日复用 `P006`（`M013` G2L 风格匹配正常子库，延续已收藏 `GrainEnv-AD`） + 跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准） + 可选叠加 `P003`（`M007` Pre-Softmax 双向互惠核验）",
          "motivation": "多晶硅（Poly）正常晶粒纹理高度随机且跨批次漂移，原始 `AnomalyDINO` 仅凭最近邻距离 `s_base` 极易把“仅在少数正常硅片出现的罕见晶粒交界”判成异常；但若无脑降低高分区域又会导致重复裂纹或大面积暗斑漏检。**`P015` Sec. 5 作者明确提出未来工作应将单图 INP 与外部原型结合**——本方案以零训练纯矩阵方式抢先闭环验证这一双参照机制。",
          "mermaid": "flowchart LR\n    Q[\"待测图 DINOv2-S/14 缓存 (224px)\"] --> G0[\"G0: AnomalyDINO 最近邻距离 s_base\"]\n    Bank[\"正常参考库 (按图像ID分桶)\"] --> G2L[\"风格子库检索 (跨日 P006 / M013)\"]\n    G2L --> B[\"分支 B: 跨图 Top-X% 支持度稀有度 (P013 / M031)\"]\n    Q --> B\n    G0 --> Anch[\"筛选低异常分区域提取 K=6 图内正常原型 (P015 / M036 免训练版)\"]\n    Q --> Anch\n    Anch --> C[\"分支 C: 图内原型最近余弦偏差 s_inp\"]\n    B --> Cal[\"正常验证集 Z-Score 尺度校准 (跨日 P002 / M006)\"]\n    C --> Cal\n    G0 --> Gate{\"非强缺陷红线 且 双参照一致判正常?\"}\n    Cal --> Gate\n    Gate -->|\"是 (双证据共认晶粒误报)\"| Damp[\"有限度降分修正 (受最大抑制上限约束)\"]\n    Gate -->|\"否 (证据冲突或强裂纹)\"| Keep[\"保留原始 s_base\"]\n    Damp --> Out[\"输出校准后异常图与图像分数\"]\n    Keep --> Out",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（直接落地 `P015` Sec. 5 作者指明的单图+外部双参照方向，且零训练解决误报/漏检拉锯）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（复用现有 `S/14` 缓存，纯 NumPy/Torch 矩阵运算当天可出消融）"
            },
            {
              "label": "算力/资源需求",
              "value": "极低（无需 GPU 重训，CPU/单卡毫秒级附加计算）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "① 重复裂纹/大面积缺陷压低召回 → 强制设高分缺陷红线 + 跨图 AND 门控并单列切片监控；② 全局 `X%` 误杀罕见正常批次 → 结合 `M013` G2L 风格子库并扫描 `X ∈ (10%, 20%, 30%)`（仅在开发集选）。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P003",
            "P006",
            "P013",
            "P015"
          ],
          "referencedModules": [
            "M006",
            "M007",
            "M013",
            "M031",
            "M036"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `AnomalyDINO`（现有 `DINOv2-S/14`, `224px` Poly 缓存，零训练零新网络） + 融入 `P013`（`M031` 跨图独立支持度 Top-$X\\%$ 稀有度评分） + 融入 `P015`（`M036` 图内内在正常原型思想的免训练低分锚定版） + 跨日复用 `P006`（`M013` G2L 风格匹配正常子库，延续已收藏 `GrainEnv-AD`） + 跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准） + 可选叠加 `P003`（`M007` Pre-Softmax 双向互惠核验）\n- **目标痛点与动机**：多晶硅（Poly）正常晶粒纹理高度随机且跨批次漂移，原始 `AnomalyDINO` 仅凭最近邻距离 `s_base` 极易把“仅在少数正常硅片出现的罕见晶粒交界”判成异常；但若无脑降低高分区域又会导致重复裂纹或大面积暗斑漏检。**`P015` Sec. 5 作者明确提出未来工作应将单图 INP 与外部原型结合**——本方案以零训练纯矩阵方式抢先闭环验证这一双参照机制。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"待测图 DINOv2-S/14 缓存 (224px)\"] --> G0[\"G0: AnomalyDINO 最近邻距离 s_base\"]\n    Bank[\"正常参考库 (按图像ID分桶)\"] --> G2L[\"风格子库检索 (跨日 P006 / M013)\"]\n    G2L --> B[\"分支 B: 跨图 Top-X% 支持度稀有度 (P013 / M031)\"]\n    Q --> B\n    G0 --> Anch[\"筛选低异常分区域提取 K=6 图内正常原型 (P015 / M036 免训练版)\"]\n    Q --> Anch\n    Anch --> C[\"分支 C: 图内原型最近余弦偏差 s_inp\"]\n    B --> Cal[\"正常验证集 Z-Score 尺度校准 (跨日 P002 / M006)\"]\n    C --> Cal\n    G0 --> Gate{\"非强缺陷红线 且 双参照一致判正常?\"}\n    Cal --> Gate\n    Gate -->|\"是 (双证据共认晶粒误报)\"| Damp[\"有限度降分修正 (受最大抑制上限约束)\"]\n    Gate -->|\"否 (证据冲突或强裂纹)\"| Keep[\"保留原始 s_base\"]\n    Damp --> Out[\"输出校准后异常图与图像分数\"]\n    Keep --> Out\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 不是把 `s_base`、`s_rarity`、`s_inp` 简单加权求和（传统 OR/平均融合无法防止单侧失效），而是构造**非对称“强缺陷红线 + 双参照 AND 抑噪门控”**：\n    1. **跨图支持度（`M031`）兜底图内原型（`M036`）**：若图像存在大面积暗斑或重复裂纹，低分锚定原型可能被轻微污染导致 `s_inp` 偏低，但这些缺陷在外部多张独立正常硅片上缺乏 Top-$X\\%$ 支持，门控立即拒绝降分；\n    2. **图内原型（`M036`）兜底跨图支持度（`M031`）**：若当前硅片处于极端批次（全局外观偏离参考库），但某个晶粒边缘在当前图自身多个低分区域反复出现（`s_inp` 低），同时经 `M013` G2L 匹配到风格相近子库后支持度回升，门控可精准抑制晶粒误报；\n    3. **可选 `P003 M007` 互惠核验**：在计算 `M031` 逐图最大相似度前检查 Pre-Softmax 互惠性，进一步剔除单向“枢纽 Patch”凑数。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集与协议**：严格遵守**旧 Poly 划分仅作历史对照**，新泛化结论采用 **ELPV 组件 ID 分组协议**（开发集定参数，测试集零接触调参）；像素级细裂纹定位使用 **UCF-EL**（有像素 GT）。\n  - **对照基线与消融组**：\n    - `G0`：原始 AnomalyDINO（固定现有 `DINOv2-S/14` 缓存）；\n    - `G0+B`：叠加 `M031` 跨图独立支持度（验证核心假设：多图共支持是否优于单最近邻）；\n    - `G0+C`：叠加免训练版 `M036` 低分锚定 6 原型图内偏差；\n    - `G0+B+C`：双参照 AND 门控 + `M006` 校准（无风格子库）；\n    - `G0+B(G2L)+C`：接入 `P006 M013` 同风格子库（完整 `DualRef-RareINP`）；\n    - `Ctrl-Rand`：同等参考规模的随机参考对照，排除单纯参考量差异。\n  - **关键指标**：Image AUROC、AP、**Q95 阈值误报率**、缺陷召回率（**必须单列“重复裂纹 / 大面积暗斑”困难切片检查漏检**）、额外推理耗时（ms/图）；UCF-EL 另报 Pixel AUROC / AUPRO / IoU。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（直接落地 `P015` Sec. 5 作者指明的单图+外部双参照方向，且零训练解决误报/漏检拉锯） | ⭐⭐⭐⭐⭐（复用现有 `S/14` 缓存，纯 NumPy/Torch 矩阵运算当天可出消融） | 极低（无需 GPU 重训，CPU/单卡毫秒级附加计算） | ① 重复裂纹/大面积缺陷压低召回 → 强制设高分缺陷红线 + 跨图 AND 门控并单列切片监控；② 全局 `X%` 误杀罕见正常批次 → 结合 `M013` G2L 风格子库并扫描 `X ∈ (10%, 20%, 30%)`（仅在开发集选）。 |"
        },
        {
          "key": "2026-12-29#idea-2",
          "reportDate": "2026-12-29",
          "index": 2,
          "title": "Aligned-ADPretrain — 语义对齐参考引导的残差对比特征空间与跨图稀有度检索",
          "badges": [
            "今日内组合",
            "跨日联动"
          ],
          "lineage": "主干 `P014`（`M033` 公开 83.5 MB `DINOv2-B` 投影器 + `M034` 中心平移角度/范数表征与 `FeatureNorm`） + 融入 `P014`（`M035` 网格码本 KL 语义对齐参考检索，对照 `P006 M013`） + 融入 `P013`（`M031` 跨图独立支持度替换传统 PaDiM） + 跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准）",
          "motivation": "单纯换用更大的 backbone 容易混淆“模型容量红利”与“异常表征红利”。`P014` 虽在 DINOv2-B + PatchCore 上大幅提点，但 **Table 1 明确暴露 PaDiM 在 BTAD/MVTec3D 出现掉点**，且 **Appendix C 警告随机 8-shot 参考面对高变异纹理会保留大量残差噪声**。本方案在**不训练 RealIAD** 的前提下，验证“残差投影空间升级 + 语义对齐选参考 + 跨图稀有度检索”的联合收益。",
          "mermaid": "flowchart LR\n    Img[\"待测 EL 图 (224px, batch=1)\"] --> Matcher[\"轻量对齐选参考 (P014 / M035 网格 KL 或 P006 / M013)\"]\n    Ref[\"EL 正常参考池 (离线缓存直方图)\"] --> Matcher\n    Matcher --> Res[\"提取 DINOv2-B 4层残差特征 r^l = x^l - x* (P014)\"]\n    Img --> Res\n    Res --> Proj[\"冻结公开 LKV-Attn 投影器 (P014 / M033, 21.3M)\"]\n    Proj --> FN[\"无参 FeatureNorm 分数 (P014 / M034)\"]\n    Proj --> Rare[\"跨图 Top-X% 稀有度检索 (P013 / M031)\"]\n    FN --> Fuse[\"验证集 Z-Score 校准融合 (跨日 P002 / M006)\"]\n    Rare --> Fuse\n    Fuse --> Out[\"输出 EL 缺陷分数与热力图\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（把残差表征对参考覆盖敏感的盲点与语义对齐检索/稀有度决策闭环）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（直接加载公开 83.5 MB 投影器，无需重训 RealIAD）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（单卡 3090 / 24GB 首选，需独立 Torch 1.13.1 环境，峰值显存待实测）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "① 公开投影器仅针对角度/RealIAD 分布，对灰度 EL 可能域偏移 → 严格与原生 DINOv2-B 控变量比对，若无净收益立即止损；② 不可直接加载至现有 S/14 缓存。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P006",
            "P013",
            "P014"
          ],
          "referencedModules": [
            "M006",
            "M013",
            "M031",
            "M033",
            "M034",
            "M035"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `P014`（`M033` 公开 83.5 MB `DINOv2-B` 投影器 + `M034` 中心平移角度/范数表征与 `FeatureNorm`） + 融入 `P014`（`M035` 网格码本 KL 语义对齐参考检索，对照 `P006 M013`） + 融入 `P013`（`M031` 跨图独立支持度替换传统 PaDiM） + 跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准）\n- **目标痛点与动机**：单纯换用更大的 backbone 容易混淆“模型容量红利”与“异常表征红利”。`P014` 虽在 DINOv2-B + PatchCore 上大幅提点，但 **Table 1 明确暴露 PaDiM 在 BTAD/MVTec3D 出现掉点**，且 **Appendix C 警告随机 8-shot 参考面对高变异纹理会保留大量残差噪声**。本方案在**不训练 RealIAD** 的前提下，验证“残差投影空间升级 + 语义对齐选参考 + 跨图稀有度检索”的联合收益。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Img[\"待测 EL 图 (224px, batch=1)\"] --> Matcher[\"轻量对齐选参考 (P014 / M035 网格 KL 或 P006 / M013)\"]\n    Ref[\"EL 正常参考池 (离线缓存直方图)\"] --> Matcher\n    Matcher --> Res[\"提取 DINOv2-B 4层残差特征 r^l = x^l - x* (P014)\"]\n    Img --> Res\n    Res --> Proj[\"冻结公开 LKV-Attn 投影器 (P014 / M033, 21.3M)\"]\n    Proj --> FN[\"无参 FeatureNorm 分数 (P014 / M034)\"]\n    Proj --> Rare[\"跨图 Top-X% 稀有度检索 (P013 / M031)\"]\n    FN --> Fuse[\"验证集 Z-Score 校准融合 (跨日 P002 / M006)\"]\n    Rare --> Fuse\n    Fuse --> Out[\"输出 EL 缺陷分数与热力图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - `M035` 语义对齐选出的 Top-K 正常图直接决定 `r^l` 减法的“底噪水平”：先对齐晶粒/栅线空间分布再做残差投影，避免正常晶粒差被 `M033` 投影器错误放大成高范数离群点；\n  - 下游弃用易掉点的 PaDiM 高斯协方差，改用 `FeatureNorm`（全局判别范数）与 `M031`（多图共支持度）在 `M006` 校准后互补融合，同时评估特征空间与决策规则两层收益。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集与协议**：ELPV 组件 ID 分组划分（`224px`, `batch=1`, 独立 Torch 环境）；严格**固定同一 `DINOv2-B/14` 骨干**，排除“增大模型参数”混淆因素。\n  - **核心消融组**：① 原生 `DINOv2-B` + 最近邻（控变量基线）；② `DINOv2-B` + `M033`（随机 8-shot 参考）；③ `DINOv2-B` + `M033` + `M035`（语义对齐 8-shot 参考，另对照 `P006 M013`）；④ ③ + `FeatureNorm` 单独 vs + `M031` 单独 vs `M006` 校准融合。\n  - **关键指标**：Image AUROC、AP、FPR@95TPR、Q95 误报率；**务必实测并记录单卡 3090 峰值显存与单图耗时（ms/图）**（论文未报峰值显存）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把残差表征对参考覆盖敏感的盲点与语义对齐检索/稀有度决策闭环） | ⭐⭐⭐⭐☆（直接加载公开 83.5 MB 投影器，无需重训 RealIAD） | 中（单卡 3090 / 24GB 首选，需独立 Torch 1.13.1 环境，峰值显存待实测） | ① 公开投影器仅针对角度/RealIAD 分布，对灰度 EL 可能域偏移 → 严格与原生 DINOv2-B 控变量比对，若无净收益立即止损；② 不可直接加载至现有 S/14 缓存。 |"
        },
        {
          "key": "2026-12-29#idea-3",
          "reportDate": "2026-12-29",
          "index": 3,
          "title": "INP-SoftDinomaly — 公开权重探针与外部锚定抗噪原型重建路线",
          "badges": [
            "跨日联动",
            "模块重构"
          ],
          "lineage": "主干 `P001`（Dinomaly `M001` 噪声瓶颈 + `M002` / `M003` 基线演进） + 升级为 `P015`（`M036` 6-INP 内在原型 + `M037` 去残差 ReLU 原型引导解码器 + `M038` 相对误差连续软挖掘） + 跨日复用 `P013`（`M031` 跨图支持度锚定防异常吸入原型） + 跨日复用 `P012`（`M029` 带下界 $w_{\\min}$ 的 IQR 软降权应对 ELPV `0.333/0.666` 不确定标注）",
          "motivation": "Day 1 引入的 `P001` Dinomaly 虽简洁强悍，但仍需较大自注意力/线性注意力解码开销且存在硬阈值挖掘（0.1×）；`P015` 用仅 $M=6$ 个内在原型把解码注意力 MACs 压低 130×、全面刷新 MVTec/VisA/Real-IAD 多类 SOTA。但直接在 EL 上从头训 200 epochs 成本过高，且必须警惕 `P015` 在**大面积缺陷与不确定标注训练集**下的退化。",
          "mermaid": "flowchart LR\n    S1[\"Stage 1 (零训练探针): 公开 VisA / 4-shot INP-Former 权重\"] --> Probe[\"EL 单图推理提取 INP 距离图 (区分附录 S8 零样本基线)\"]\n    Probe --> Judge{\"探针能否抑制部分晶粒误报?\"}\n    Judge -->|\"否\"| Stop[\"及时止损: 保留 Idea 1 主线\"]\n    Judge -->|\"是\"| S2[\"Stage 2 (轻量微调): 冻结 DINOv2-R + M036/M037 (MACs 降 130x)\"]\n    Data[\"EL 训练集 (含 0.333/0.666 不确定样本)\"] --> W[\"IQR 软降权加权重下界 (跨日 P012 / M029)\"]\n    W --> Loss[\"M038 连续软挖掘 + L_c 一致性损失\"]\n    S2 --> Loss\n    Ext[\"外部正常库 M031 支持度核验 (P013)\"] --> S2\n    Loss --> Out[\"输出低开销抗噪重建异常图\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（打通 P001→P015→P012→P013 完整重建抗噪演进链）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐☆☆（Stage 1 极易，Stage 2 需独立环境与微调调参）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（Stage 1 推理 3090 batch=1 可行；Stage 2 轻量微调）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "① 零样本探针在 EL 域偏移严重 → 以 Stage 1 为硬止损闸门；② `M029` 过度收缩正常晶粒分布 → 强制设定权重下界 $w_{\\min}$ 并仅针对不确定/噪声样本。"
            }
          ],
          "referencedPapers": [
            "P001",
            "P012",
            "P013",
            "P015"
          ],
          "referencedModules": [
            "M001",
            "M002",
            "M003",
            "M029",
            "M031",
            "M036",
            "M037",
            "M038"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `P001`（Dinomaly `M001` 噪声瓶颈 + `M002` / `M003` 基线演进） + 升级为 `P015`（`M036` 6-INP 内在原型 + `M037` 去残差 ReLU 原型引导解码器 + `M038` 相对误差连续软挖掘） + 跨日复用 `P013`（`M031` 跨图支持度锚定防异常吸入原型） + 跨日复用 `P012`（`M029` 带下界 $w_{\\min}$ 的 IQR 软降权应对 ELPV `0.333/0.666` 不确定标注）\n- **目标痛点与动机**：Day 1 引入的 `P001` Dinomaly 虽简洁强悍，但仍需较大自注意力/线性注意力解码开销且存在硬阈值挖掘（0.1×）；`P015` 用仅 $M=6$ 个内在原型把解码注意力 MACs 压低 130×、全面刷新 MVTec/VisA/Real-IAD 多类 SOTA。但直接在 EL 上从头训 200 epochs 成本过高，且必须警惕 `P015` 在**大面积缺陷与不确定标注训练集**下的退化。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    S1[\"Stage 1 (零训练探针): 公开 VisA / 4-shot INP-Former 权重\"] --> Probe[\"EL 单图推理提取 INP 距离图 (区分附录 S8 零样本基线)\"]\n    Probe --> Judge{\"探针能否抑制部分晶粒误报?\"}\n    Judge -->|\"否\"| Stop[\"及时止损: 保留 Idea 1 主线\"]\n    Judge -->|\"是\"| S2[\"Stage 2 (轻量微调): 冻结 DINOv2-R + M036/M037 (MACs 降 130x)\"]\n    Data[\"EL 训练集 (含 0.333/0.666 不确定样本)\"] --> W[\"IQR 软降权加权重下界 (跨日 P012 / M029)\"]\n    W --> Loss[\"M038 连续软挖掘 + L_c 一致性损失\"]\n    S2 --> Loss\n    Ext[\"外部正常库 M031 支持度核验 (P013)\"] --> S2\n    Loss --> Out[\"输出低开销抗噪重建异常图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P001` 演进为 `M037 + M038` 的同时，在训练期以 `P012 M029`（设权重下界 $w_{\\min}\\in[0.2,0.5]$）专门压低 ELPV `0.333/0.666` 模糊样本的权重，防止 INP Extractor 将可疑微缺陷学进正常原型；推理期以 `P013 M031` 核验提取出的 6 个原型是否在外部正常库有支持，阻断异常污染。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **两阶段纪律**：\n    - **Stage 1（必做，零训练）**：直接加载官方公开 VisA / 4-shot 权重，`batch=1` 在 ELPV 开发集与 UCF-EL 上做前向探针（显式记录附录 S8 零样本基准 80.8%/88.0%，绝不与多类 99.7% 混淆），并注意作者已修正 GT mask 评估 bug。\n    - **Stage 2（仅 Stage 1 有效时启动）**：轻量微调对比 `P001`（`M002+M003`）vs `P015`（`M037+M038`）vs `+ M029(带 w_min 下界)`；严禁直接照搬 200 epochs 重训。\n  - **关键指标**：Image AUROC / AP / Q95 误报率、Recall（含模糊标签切片与细裂纹切片）、单图显存峰值与延迟。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（打通 P001→P015→P012→P013 完整重建抗噪演进链） | ⭐⭐⭐☆☆（Stage 1 极易，Stage 2 需独立环境与微调调参） | 中（Stage 1 推理 3090 batch=1 可行；Stage 2 轻量微调） | ① 零样本探针在 EL 域偏移严重 → 以 Stage 1 为硬止损闸门；② `M029` 过度收缩正常晶粒分布 → 强制设定权重下界 $w_{\\min}$ 并仅针对不确定/噪声样本。 |"
        }
      ],
      "bodyMarkdown": "# 每日计算机论文 Idea 报告 · 2026-12-29（Day 5）\n\n> **今日总览**：异常检测专题第 1/3 天聚焦“**如何减少正常纹理误报**”，三篇正式 CCF-A 论文恰好覆盖**跨图统计支持度（RareCLIP）× 异常判别特征空间（ADPretrain）× 单图内在正常原型（INP-Former）**三个正交维度；其中最值得零训练当天落地的首选方案是 **Idea 1 `DualRef-RareINP`**——直接复用现有 `DINOv2-S/14 (224px)` Poly 缓存，并延续已收藏主线 `GrainEnv-AD`（`P006 M013` + `P002 M006`），严守单卡低算力预算，同时主动避开了你已放弃的 `DualSpace-AD (M016)` 与 `DualParadigm-EL (M024)` 路线。\n\n---\n\n## 一、今日三篇论文速览与模块对比矩阵\n\n| ID | 论文标题 / 简题 | 会议/年份 | 核心领域 | 解决的核心痛点 | 提炼模块 ID | 信息完整度 | 详情笔记 |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n| P013 | RareCLIP: Rarity-aware Online Zero-shot Industrial Anomaly Detection | ICCV 2025 | 在线零样本 / 异常检测 / VLM | 离线零样本忽视异常稀疏性，批处理零样本显存耗时失控 | M031, M032 | Full PDF | [P013 笔记](../knowledge-base/papers/P013_2026-12-29_rareclip.md) |\n| P014 | ADPretrain: Advancing Industrial Anomaly Detection via Anomaly Representation Pretraining | NeurIPS 2025 | 表征预训练 / 对比学习 / 异常检测 | ImageNet 预训练无正常/异常概念且与工业图域偏移 | M033, M034, M035 | Full PDF | [P014 笔记](../knowledge-base/papers/P014_2026-12-29_adpretrain.md) |\n| P015 | Exploring Intrinsic Normal Prototypes within a Single Image for Universal Anomaly Detection | CVPR 2025 | 通用异常检测 / DINOv2-R | 外部训练集原型与待测图存在正常性错位导致误报/漏检 | M036, M037, M038 | Full PDF | [P015 笔记](../knowledge-base/papers/P015_2026-12-29_inp-former.md) |\n\n> 本期 3 篇均已完成 `Full PDF` 核对；仓库环境版本、权重文件体积（如 ADPretrain 83.5 MB 投影器、INP-Former 139.8M/98 GFLOPs）、以及“INP-Former 附录 S8 零样本 MVTec 为 80.8%/88.0% 而非多类 99.7%/98.5%”等工程提示已在各论文卡内与 PDF 正文分开标注。\n\n---\n\n## 二、今日三篇组合可行性诊断（Anti-Forcing 评估）\n\n- **总体判定**：`局部模块可迁移 + 底层机制强互补（按骨干与算力分层落地，切忌强拼三套异构权重）`\n- **逐对兼容性分析**：\n\n| 论文组合对 | 兼容性评级 | 真互补 / 假拼接说明 | 接口与假设冲突点 |\n| :--- | :--- | :--- | :--- |\n| P013 × P015 | 强互补（机制层可直接耦合） | 跨图统计支持度（`M031`）与单图内在原型（`M036`）精准互填死穴：`M031` 兜底 `P015` Sec. 5 自陈的大面积/重复缺陷漏检，`M036` 兜底 `P013` 全局 $X\\%$ 对罕见晶粒批次误伤 | 原文骨干不同（CLIP-L `518px` vs DINOv2-R-B `392px`），**不可直接拼权重**；须统一抽离算法落回同一 `DINOv2-S/14` 缓存 |\n| P013 × P014 | 强互补（上下游串联） | `P014` 升级特征判别空间，`P013 M031` 将检索决策从单近邻升级为跨图共支持度；两者可共同压低随机晶粒误报 | `P014` 公开投影器绑死 `DINOv2-B/14 (224px)`，须与原生 `DINOv2-B` 做严格控变量对照，不能混入现有 `S/14` 缓存 |\n| P014 × P015 | 局部模块可迁移 | 均利用参考剥离正常模式（残差减法 vs INP 引导重建）；`P014 M035` 语义对齐检索可辅助核验参考分布 | 输入尺寸（`224²` vs `392²`）、层位与训练目标不同，同时叠加两套训练头收益不明且违背单卡轻量原则 |\n\n---\n\n## 三、核心创新 Idea 提案\n\n### Idea 1（今日首推）：DualRef-RareINP — 跨图稀有度支持与图内正常原型双参照门控 AnomalyDINO `[今日内组合 | 跨日联动]`\n\n- **来源血统**：主干 `AnomalyDINO`（现有 `DINOv2-S/14`, `224px` Poly 缓存，零训练零新网络） + 融入 `P013`（`M031` 跨图独立支持度 Top-$X\\%$ 稀有度评分） + 融入 `P015`（`M036` 图内内在正常原型思想的免训练低分锚定版） + 跨日复用 `P006`（`M013` G2L 风格匹配正常子库，延续已收藏 `GrainEnv-AD`） + 跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准） + 可选叠加 `P003`（`M007` Pre-Softmax 双向互惠核验）\n- **目标痛点与动机**：多晶硅（Poly）正常晶粒纹理高度随机且跨批次漂移，原始 `AnomalyDINO` 仅凭最近邻距离 `s_base` 极易把“仅在少数正常硅片出现的罕见晶粒交界”判成异常；但若无脑降低高分区域又会导致重复裂纹或大面积暗斑漏检。**`P015` Sec. 5 作者明确提出未来工作应将单图 INP 与外部原型结合**——本方案以零训练纯矩阵方式抢先闭环验证这一双参照机制。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"待测图 DINOv2-S/14 缓存 (224px)\"] --> G0[\"G0: AnomalyDINO 最近邻距离 s_base\"]\n    Bank[\"正常参考库 (按图像ID分桶)\"] --> G2L[\"风格子库检索 (跨日 P006 / M013)\"]\n    G2L --> B[\"分支 B: 跨图 Top-X% 支持度稀有度 (P013 / M031)\"]\n    Q --> B\n    G0 --> Anch[\"筛选低异常分区域提取 K=6 图内正常原型 (P015 / M036 免训练版)\"]\n    Q --> Anch\n    Anch --> C[\"分支 C: 图内原型最近余弦偏差 s_inp\"]\n    B --> Cal[\"正常验证集 Z-Score 尺度校准 (跨日 P002 / M006)\"]\n    C --> Cal\n    G0 --> Gate{\"非强缺陷红线 且 双参照一致判正常?\"}\n    Cal --> Gate\n    Gate -->|\"是 (双证据共认晶粒误报)\"| Damp[\"有限度降分修正 (受最大抑制上限约束)\"]\n    Gate -->|\"否 (证据冲突或强裂纹)\"| Keep[\"保留原始 s_base\"]\n    Damp --> Out[\"输出校准后异常图与图像分数\"]\n    Keep --> Out\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 不是把 `s_base`、`s_rarity`、`s_inp` 简单加权求和（传统 OR/平均融合无法防止单侧失效），而是构造**非对称“强缺陷红线 + 双参照 AND 抑噪门控”**：\n    1. **跨图支持度（`M031`）兜底图内原型（`M036`）**：若图像存在大面积暗斑或重复裂纹，低分锚定原型可能被轻微污染导致 `s_inp` 偏低，但这些缺陷在外部多张独立正常硅片上缺乏 Top-$X\\%$ 支持，门控立即拒绝降分；\n    2. **图内原型（`M036`）兜底跨图支持度（`M031`）**：若当前硅片处于极端批次（全局外观偏离参考库），但某个晶粒边缘在当前图自身多个低分区域反复出现（`s_inp` 低），同时经 `M013` G2L 匹配到风格相近子库后支持度回升，门控可精准抑制晶粒误报；\n    3. **可选 `P003 M007` 互惠核验**：在计算 `M031` 逐图最大相似度前检查 Pre-Softmax 互惠性，进一步剔除单向“枢纽 Patch”凑数。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集与协议**：严格遵守**旧 Poly 划分仅作历史对照**，新泛化结论采用 **ELPV 组件 ID 分组协议**（开发集定参数，测试集零接触调参）；像素级细裂纹定位使用 **UCF-EL**（有像素 GT）。\n  - **对照基线与消融组**：\n    - `G0`：原始 AnomalyDINO（固定现有 `DINOv2-S/14` 缓存）；\n    - `G0+B`：叠加 `M031` 跨图独立支持度（验证核心假设：多图共支持是否优于单最近邻）；\n    - `G0+C`：叠加免训练版 `M036` 低分锚定 6 原型图内偏差；\n    - `G0+B+C`：双参照 AND 门控 + `M006` 校准（无风格子库）；\n    - `G0+B(G2L)+C`：接入 `P006 M013` 同风格子库（完整 `DualRef-RareINP`）；\n    - `Ctrl-Rand`：同等参考规模的随机参考对照，排除单纯参考量差异。\n  - **关键指标**：Image AUROC、AP、**Q95 阈值误报率**、缺陷召回率（**必须单列“重复裂纹 / 大面积暗斑”困难切片检查漏检**）、额外推理耗时（ms/图）；UCF-EL 另报 Pixel AUROC / AUPRO / IoU。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（直接落地 `P015` Sec. 5 作者指明的单图+外部双参照方向，且零训练解决误报/漏检拉锯） | ⭐⭐⭐⭐⭐（复用现有 `S/14` 缓存，纯 NumPy/Torch 矩阵运算当天可出消融） | 极低（无需 GPU 重训，CPU/单卡毫秒级附加计算） | ① 重复裂纹/大面积缺陷压低召回 → 强制设高分缺陷红线 + 跨图 AND 门控并单列切片监控；② 全局 `X%` 误杀罕见正常批次 → 结合 `M013` G2L 风格子库并扫描 `X ∈ (10%, 20%, 30%)`（仅在开发集选）。 |\n\n---\n\n### Idea 2：Aligned-ADPretrain — 语义对齐参考引导的残差对比特征空间与跨图稀有度检索 `[今日内组合 | 跨日联动]`\n\n- **来源血统**：主干 `P014`（`M033` 公开 83.5 MB `DINOv2-B` 投影器 + `M034` 中心平移角度/范数表征与 `FeatureNorm`） + 融入 `P014`（`M035` 网格码本 KL 语义对齐参考检索，对照 `P006 M013`） + 融入 `P013`（`M031` 跨图独立支持度替换传统 PaDiM） + 跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准）\n- **目标痛点与动机**：单纯换用更大的 backbone 容易混淆“模型容量红利”与“异常表征红利”。`P014` 虽在 DINOv2-B + PatchCore 上大幅提点，但 **Table 1 明确暴露 PaDiM 在 BTAD/MVTec3D 出现掉点**，且 **Appendix C 警告随机 8-shot 参考面对高变异纹理会保留大量残差噪声**。本方案在**不训练 RealIAD** 的前提下，验证“残差投影空间升级 + 语义对齐选参考 + 跨图稀有度检索”的联合收益。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Img[\"待测 EL 图 (224px, batch=1)\"] --> Matcher[\"轻量对齐选参考 (P014 / M035 网格 KL 或 P006 / M013)\"]\n    Ref[\"EL 正常参考池 (离线缓存直方图)\"] --> Matcher\n    Matcher --> Res[\"提取 DINOv2-B 4层残差特征 r^l = x^l - x* (P014)\"]\n    Img --> Res\n    Res --> Proj[\"冻结公开 LKV-Attn 投影器 (P014 / M033, 21.3M)\"]\n    Proj --> FN[\"无参 FeatureNorm 分数 (P014 / M034)\"]\n    Proj --> Rare[\"跨图 Top-X% 稀有度检索 (P013 / M031)\"]\n    FN --> Fuse[\"验证集 Z-Score 校准融合 (跨日 P002 / M006)\"]\n    Rare --> Fuse\n    Fuse --> Out[\"输出 EL 缺陷分数与热力图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - `M035` 语义对齐选出的 Top-K 正常图直接决定 `r^l` 减法的“底噪水平”：先对齐晶粒/栅线空间分布再做残差投影，避免正常晶粒差被 `M033` 投影器错误放大成高范数离群点；\n  - 下游弃用易掉点的 PaDiM 高斯协方差，改用 `FeatureNorm`（全局判别范数）与 `M031`（多图共支持度）在 `M006` 校准后互补融合，同时评估特征空间与决策规则两层收益。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集与协议**：ELPV 组件 ID 分组划分（`224px`, `batch=1`, 独立 Torch 环境）；严格**固定同一 `DINOv2-B/14` 骨干**，排除“增大模型参数”混淆因素。\n  - **核心消融组**：① 原生 `DINOv2-B` + 最近邻（控变量基线）；② `DINOv2-B` + `M033`（随机 8-shot 参考）；③ `DINOv2-B` + `M033` + `M035`（语义对齐 8-shot 参考，另对照 `P006 M013`）；④ ③ + `FeatureNorm` 单独 vs + `M031` 单独 vs `M006` 校准融合。\n  - **关键指标**：Image AUROC、AP、FPR@95TPR、Q95 误报率；**务必实测并记录单卡 3090 峰值显存与单图耗时（ms/图）**（论文未报峰值显存）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把残差表征对参考覆盖敏感的盲点与语义对齐检索/稀有度决策闭环） | ⭐⭐⭐⭐☆（直接加载公开 83.5 MB 投影器，无需重训 RealIAD） | 中（单卡 3090 / 24GB 首选，需独立 Torch 1.13.1 环境，峰值显存待实测） | ① 公开投影器仅针对角度/RealIAD 分布，对灰度 EL 可能域偏移 → 严格与原生 DINOv2-B 控变量比对，若无净收益立即止损；② 不可直接加载至现有 S/14 缓存。 |\n\n---\n\n### Idea 3：INP-SoftDinomaly — 公开权重探针与外部锚定抗噪原型重建路线 `[跨日联动 | 模块重构]`\n\n- **来源血统**：主干 `P001`（Dinomaly `M001` 噪声瓶颈 + `M002` / `M003` 基线演进） + 升级为 `P015`（`M036` 6-INP 内在原型 + `M037` 去残差 ReLU 原型引导解码器 + `M038` 相对误差连续软挖掘） + 跨日复用 `P013`（`M031` 跨图支持度锚定防异常吸入原型） + 跨日复用 `P012`（`M029` 带下界 $w_{\\min}$ 的 IQR 软降权应对 ELPV `0.333/0.666` 不确定标注）\n- **目标痛点与动机**：Day 1 引入的 `P001` Dinomaly 虽简洁强悍，但仍需较大自注意力/线性注意力解码开销且存在硬阈值挖掘（0.1×）；`P015` 用仅 $M=6$ 个内在原型把解码注意力 MACs 压低 130×、全面刷新 MVTec/VisA/Real-IAD 多类 SOTA。但直接在 EL 上从头训 200 epochs 成本过高，且必须警惕 `P015` 在**大面积缺陷与不确定标注训练集**下的退化。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    S1[\"Stage 1 (零训练探针): 公开 VisA / 4-shot INP-Former 权重\"] --> Probe[\"EL 单图推理提取 INP 距离图 (区分附录 S8 零样本基线)\"]\n    Probe --> Judge{\"探针能否抑制部分晶粒误报?\"}\n    Judge -->|\"否\"| Stop[\"及时止损: 保留 Idea 1 主线\"]\n    Judge -->|\"是\"| S2[\"Stage 2 (轻量微调): 冻结 DINOv2-R + M036/M037 (MACs 降 130x)\"]\n    Data[\"EL 训练集 (含 0.333/0.666 不确定样本)\"] --> W[\"IQR 软降权加权重下界 (跨日 P012 / M029)\"]\n    W --> Loss[\"M038 连续软挖掘 + L_c 一致性损失\"]\n    S2 --> Loss\n    Ext[\"外部正常库 M031 支持度核验 (P013)\"] --> S2\n    Loss --> Out[\"输出低开销抗噪重建异常图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将 `P001` 演进为 `M037 + M038` 的同时，在训练期以 `P012 M029`（设权重下界 $w_{\\min}\\in[0.2,0.5]$）专门压低 ELPV `0.333/0.666` 模糊样本的权重，防止 INP Extractor 将可疑微缺陷学进正常原型；推理期以 `P013 M031` 核验提取出的 6 个原型是否在外部正常库有支持，阻断异常污染。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **两阶段纪律**：\n    - **Stage 1（必做，零训练）**：直接加载官方公开 VisA / 4-shot 权重，`batch=1` 在 ELPV 开发集与 UCF-EL 上做前向探针（显式记录附录 S8 零样本基准 80.8%/88.0%，绝不与多类 99.7% 混淆），并注意作者已修正 GT mask 评估 bug。\n    - **Stage 2（仅 Stage 1 有效时启动）**：轻量微调对比 `P001`（`M002+M003`）vs `P015`（`M037+M038`）vs `+ M029(带 w_min 下界)`；严禁直接照搬 200 epochs 重训。\n  - **关键指标**：Image AUROC / AP / Q95 误报率、Recall（含模糊标签切片与细裂纹切片）、单图显存峰值与延迟。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（打通 P001→P015→P012→P013 完整重建抗噪演进链） | ⭐⭐⭐☆☆（Stage 1 极易，Stage 2 需独立环境与微调调参） | 中（Stage 1 推理 3090 batch=1 可行；Stage 2 轻量微调） | ① 零样本探针在 EL 域偏移严重 → 以 Stage 1 为硬止损闸门；② `M029` 过度收缩正常晶粒分布 → 强制设定权重下界 $w_{\\min}$ 并仅针对不确定/噪声样本。 |\n\n---\n\n## 四、跨日知识库联动记录\n\n| 唤醒的历史资产 | 触发关联维度 | 如何在今日报告中被复用 / 为什么最终放弃 |\n| :--- | :--- | :--- |\n| `P006` (`M013` G2L 风格子库) | 已收藏主线 `GrainEnv-AD` 延续 / 痛点互补 | 复用至 **Idea 1** 与 **Idea 2** 对照：为 `P013 M031` 提供同风格正常晶粒子库，规避全球固定 $X=30\\%$ 误伤罕见正常批次 |\n| `P002` (`M006` 正常验证集 Z-Score 校准) | 接口兼容 / 尺度对齐 | 复用至 **Idea 1** 与 **Idea 2**：对齐最近邻距离、稀有度分、图内原型偏差与 `FeatureNorm` 的量纲，并替代单峰失效的 `M015` |\n| `P003` (`M007` Pre-Softmax 双向互惠) | 痛点互补 | 作为 **Idea 1** 的可选增强项，过滤单向枢纽 Patch 假支持 |\n| `P001` (`M001`–`M003` Dinomaly) | 架构演进对比 | 在 **Idea 3** 中作为 `P015`（`M037`+`M038`）的直接前身与消融基线 |\n| `P012` (`M029` IQR 软降权) | 痛点互补（ELPV `0.333/0.666` 噪声） | 复用至 **Idea 3** Stage 2（强制带 $w_{\\min}$ 下界），防止不确定标注污染原型提取 |\n| **`P007` (`M016` DINOv3 位置去偏)** | **用户状态约束（`rejected`）** | **主动规避未复用**：用户已标记 `2026-12-27#idea-2`（`DualSpace-AD`）为 `rejected`，今日不重启该路径 |\n| **`P010` (`M024` AnomalyVFM 零样本)** | **用户状态约束（`rejected`）** | **主动规避未复用**：用户已标记 `2026-12-28#idea-1`（`DualParadigm-EL`）为 `rejected`，今日不接入 `AnomalyVFM` 零样本权重 |\n| `P006` (`M015` KDE-AT 双峰阈值) | 前置假设冲突 | **明确排除**：纯正常硅片呈单峰分布，强求双峰谷底阈值会致误报激增 |\n\n---\n\n## 五、今日知识库增量日志\n\n- **新增论文**：`P013`（RareCLIP）、`P014`（ADPretrain）、`P015`（INP-Former） → 已追加至 [index.md](../knowledge-base/index.md)\n- **新增模块**：`M031`–`M038`（共 8 个） → 已按分类追加至 [module-bank.md](../knowledge-base/module-bank.md)\n- **待跟进事项 / 优先行动建议**：\n  1. **最优先（当天零训练出结果）**：在现有 `DINOv2-S/14 (224px)` Poly 特征缓存上先实现 **Idea 1** 的 **`G0+B`（`M031` 跨图独立支持度）**，直接检验“多图共支持”是否比单最近邻更压低正常晶粒误报，同时保留强缺陷红线与重复裂纹切片检查。\n  2. **次优先（有独立环境与 3090 时）**：做 **Idea 2** 的控变量实验（固定 `DINOv2-B/14`，对比有无 `M033` 83.5 MB 投影器 + `M035` 对齐参考），实测峰值显存与单图耗时。\n  3. **低优先级探针**：仅在有余力时按 **Idea 3** Stage 1 用 `INP-Former` 公开权重做单图推理探针，暂不重训 200 epochs。\n"
    },
    {
      "id": "2026-12-28",
      "file": "daily-ideas/2026-12-28.md",
      "date": "2026-12-28",
      "dayIndex": 4,
      "title": "每日计算机论文 Idea 报告 · 2026-12-28（Day 4）",
      "summary": "今日三篇围绕**「缺陷样本不足、高质量合成与噪声鲁棒性」**构成了完整的**“合成（`TF-IDG`）→ 质检过滤与通用表征适配（`AnomalyVFM`）→ 抗噪稳健学习（`CoMet`）”**数据闭环。整体评级为**强互补（但全量串联 FLUX + AnyDoor + MAML 算力过重，须分阶段拆解落地）**；最优先推荐**无需训练、即刻可跑的 `DualParadigm-EL`**：直接用公开预训练 `AnomalyVFM` 权重提供独立通用缺陷证据，与你已有的 `AnomalyDINO` 基线及**已收藏的 `GrainEnv-AD`（`M013`）**经 `M006` 校准融合。同时严格响应你在网页端的反馈：**避开已标记 `rejected` 的 `2026-12-27#idea-2`（`DualSpace-AD` / `M016`）**。",
      "verdict": "`强互补（“合成 → 质检 → 抗噪学习”数据闭环成立，但须拆解掉重型扩散/MAML 全量开销）`",
      "newPapers": [
        "P010",
        "P011",
        "P012"
      ],
      "reusedPapers": [
        "P001",
        "P002",
        "P006",
        "P008"
      ],
      "ideasCount": 3,
      "ideas": [
        {
          "key": "2026-12-28#idea-1",
          "reportDate": "2026-12-28",
          "index": 1,
          "title": "DualParadigm-EL（通用缺陷先验与正常晶粒检索的双范式门控协同）",
          "badges": [
            "今日单篇复用",
            "跨日联动"
          ],
          "lineage": "主干 `AnomalyDINO` + 今日 `P010`（`M024` 预训练 `AnomalyVFM` 通用缺陷头及自预测置信度图 $c$）+ **跨日复用你已收藏的 `2026-12-26#idea-2`（`GrainEnv-AD`：`P006` `M013` G2L 多晶晶粒原型库）** + 历史 `P002`（`M006` 正常验证集 Z-Score / 分位数校准）+ 可选历史 `P008`（`M018` JAFAR 用于像素级对齐验证）。",
          "motivation": "- 你现有的 `AnomalyDINO`（94.05% 基线）本质是**单范式正常记忆库检索**——只知道“像不像正常晶粒”，不具备“通用裂纹/损伤长什么样”的判别先验，面对微弱或罕见裂纹容易漏检。",
          "mermaid": "flowchart LR\n    I[\"待测光伏 EL 图 (按组件 ID 严格划分)\"] --> AD[\"AnomalyDINO 正常检索分支 (可选接 P008 M018 JAFAR)\"]\n    I --> VFM[\"预训练 AnomalyVFM M024 (P010, 公开权重零训练)\"]\n    I --> G2L[\"正常晶粒 G2L 原型库 M013 (P006, 收藏方向 GrainEnv-AD)\"]\n    AD --> CAL[\"独立开发集分位数 / Z-Score 校准 M006 (P002)\"]\n    VFM --> CAL\n    VFM --> CONF[\"置信度图 c (M024 自预测不确定性)\"]\n    G2L --> GATE[\"置信度门控融合 (晶粒高相似区抑制伪告警)\"]\n    CONF --> GATE\n    CAL --> GATE\n    GATE --> OUT[\"图像与像素双范式异常分 + 漏检/误报归因\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（把“正常记忆检索”与“通用合成缺陷先验”两类正交证据通过置信度与晶粒守门协同融合）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（无需训练新模型，可直接加载公开 `AnomalyVFM` 权重快速对比）"
            },
            {
              "label": "算力/资源需求",
              "value": "低（单图前向 `20.5 ms` @ A100；无扩散、无 MAML）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "KSDD 警示低 `P-F1` 风险及灰度 EL 域偏移 → 严格用独立开发组件 ID 校准并重点盯 `FPR@95TPR` 与 FN/FP 变化"
            }
          ],
          "referencedPapers": [
            "P002",
            "P006",
            "P008",
            "P010"
          ],
          "referencedModules": [
            "M006",
            "M013",
            "M018",
            "M024"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `AnomalyDINO` + 今日 `P010`（`M024` 预训练 `AnomalyVFM` 通用缺陷头及自预测置信度图 $c$）+ **跨日复用你已收藏的 `2026-12-26#idea-2`（`GrainEnv-AD`：`P006` `M013` G2L 多晶晶粒原型库）** + 历史 `P002`（`M006` 正常验证集 Z-Score / 分位数校准）+ 可选历史 `P008`（`M018` JAFAR 用于像素级对齐验证）。\n- **目标痛点与动机**：\n  - 你现有的 `AnomalyDINO`（94.05% 基线）本质是**单范式正常记忆库检索**——只知道“像不像正常晶粒”，不具备“通用裂纹/损伤长什么样”的判别先验，面对微弱或罕见裂纹容易漏检。\n  - `AnomalyVFM` 则代表完全正交的第二范式——经过多样化合成缺陷微调后的**通用缺陷先验检测器**（DINOv2 版平均 I/P-AUROC 达 `90.2/93.4%`，A100 仅 `20.5 ms/图`）。但它存在明确预警：**Table 2 中 KSDD 表面裂纹虽达 `99.0%` P-AUROC，但 `P-F1-Max` 仅 `10.1%`**，说明单独使用它很容易在复杂表面纹理上产生大量阈值敏感假阳性。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测光伏 EL 图 (按组件 ID 严格划分)\"] --> AD[\"AnomalyDINO 正常检索分支 (可选接 P008 M018 JAFAR)\"]\n    I --> VFM[\"预训练 AnomalyVFM M024 (P010, 公开权重零训练)\"]\n    I --> G2L[\"正常晶粒 G2L 原型库 M013 (P006, 收藏方向 GrainEnv-AD)\"]\n    AD --> CAL[\"独立开发集分位数 / Z-Score 校准 M006 (P002)\"]\n    VFM --> CAL\n    VFM --> CONF[\"置信度图 c (M024 自预测不确定性)\"]\n    G2L --> GATE[\"置信度门控融合 (晶粒高相似区抑制伪告警)\"]\n    CONF --> GATE\n    CAL --> GATE\n    GATE --> OUT[\"图像与像素双范式异常分 + 漏检/误报归因\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 两类检测器的失效模式**高度正交**：正常检索擅长识别“正常晶粒高频纹理”（低误报底盘），却可能把与正常晶粒局部相似的微裂纹漏掉；`AnomalyVFM` 擅长捕获“跨类通用裂纹形状”（高排序召回），却容易在罕见正常晶粒处误告警。\n  - 通过**独立开发集分位数校准（`M006`）+ 自预测置信度图 $c$ 与 `M013` 正常晶粒相似度的门控融合**，仅在 `AnomalyVFM` 置信度高且非典型正常晶粒区放大其缺陷证据，从而在**尽量不推高正常晶粒误报**的前提下补齐 `AnomalyDINO` 的漏检。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **版本纪律**：直接加载 `MaticFuc/anomalyvfm_dinov2`（TorchHub 单图推理，无需训练）；因当前仓库配置与原文略有差异，实验记录中**务必固定并登记仓库 commit/版本**。\n  - **数据集与防泄露划分**：\n    - **图像级**：严格固定**已核验的 ELPV 组件 ID 划分**（**禁止**在旧 802 张验证集上反复挑选融合参数！）；\n    - **像素级**：在 `UCF-EL` 上核验细裂纹定位收益。\n  - **对照消融组**：\n    1. `AnomalyDINO` 单独使用\n    2. `AnomalyVFM` 单独使用（观察其在 EL 灰度域的独立迁移基线与误报特征）\n    3. `分位数校准后等权融合`\n    4. `置信度门控融合（利用 M024 置信度图 c）`\n    5. `置信度门控融合 + M013 G2L 正常晶粒守门`\n  - **关键指标**：`Image AUROC`、`AP`、`FPR@95TPR`、**漏检数（FN）与正常晶粒误报数（FP）**；`UCF-EL` 报告 `Pixel AUROC` / `AUPRO`。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把“正常记忆检索”与“通用合成缺陷先验”两类正交证据通过置信度与晶粒守门协同融合） | ⭐⭐⭐⭐⭐（无需训练新模型，可直接加载公开 `AnomalyVFM` 权重快速对比） | 低（单图前向 `20.5 ms` @ A100；无扩散、无 MAML） | KSDD 警示低 `P-F1` 风险及灰度 EL 域偏移 → 严格用独立开发组件 ID 校准并重点盯 `FPR@95TPR` 与 FN/FP 变化 |"
        },
        {
          "key": "2026-12-28#idea-2",
          "reportDate": "2026-12-28",
          "index": 2,
          "title": "CleanSynth-CoMet（纹理保真、特征质检与双层置信降权的轻量裂纹学习分支）",
          "badges": [
            "今日内组合",
            "跨日联动"
          ],
          "lineage": "冻结 `DINOv2`（可选 `P008` `M018` JAFAR 高清化）+ 轻量分类/分割头（借鉴 `P010` `M024` 置信度输出头 + `M025` 像素级置信度损失）+ 今日 `P011`（`M028` 局部纹理/背景保真思想，第一轮**不引入扩散模型**）+ 今日 `P010`（`M023` DINOv2 特征差分过滤 $D>T$）+ 今日 `P012`（`M029` IQR 样本级软降权，同时适配 ELPV `0.333/0.666` 不确定标注）。",
          "motivation": "- 当真实缺陷样本极少（且包含 ELPV `0.333/0.666` 模糊置信标注）时，直接用普通合成裂纹训练监督头容易出现两个灾难：**（1）模型学到的是“合成贴片边缘痕迹”而非真裂纹**；**（2）低质失败合成图或模糊人工标注扭曲梯度边界**。",
          "mermaid": "flowchart LR\n    TR[\"训练/开发组件缺陷与正常背景 (严禁测试组件)\"] --> SYN[\"轻量裂纹合成 + 纹理保真融合 M028 思想 (P011, 首轮无扩散)\"]\n    SYN --> FLT[\"DINOv2 特征差分质检过滤器 M023 (P010, D > T)\"]\n    ELPV[\"ELPV 0.333/0.666 不确定标注样本\"] --> W[\"样本级 IQR/置信软权重 M029 (P012)\"]\n    FLT --> W\n    W --> HEAD[\"冻结 DINOv2 + 轻量置信度头 (M024/M025, P010)\"]\n    HEAD --> OUT[\"轻量裂纹识别分支 (与正常检索基线正交验证)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（打通像素置信 `M025` + 样本软权 `M029` + 特征差分质检 `M023`，零扩散落地）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（复用已有合成管线与冻结 DINOv2，轻量头训练快）"
            },
            {
              "label": "算力/资源需求",
              "value": "低（仅训练小型分类/分割头，无需 SD/FLUX）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "合成与真实微裂纹仍可能存在域差距 → 必须固定等数量对比并先与 Idea 1 零训练基线对齐"
            }
          ],
          "referencedPapers": [
            "P008",
            "P010",
            "P011",
            "P012"
          ],
          "referencedModules": [
            "M018",
            "M023",
            "M024",
            "M025",
            "M028",
            "M029"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：冻结 `DINOv2`（可选 `P008` `M018` JAFAR 高清化）+ 轻量分类/分割头（借鉴 `P010` `M024` 置信度输出头 + `M025` 像素级置信度损失）+ 今日 `P011`（`M028` 局部纹理/背景保真思想，第一轮**不引入扩散模型**）+ 今日 `P010`（`M023` DINOv2 特征差分过滤 $D>T$）+ 今日 `P012`（`M029` IQR 样本级软降权，同时适配 ELPV `0.333/0.666` 不确定标注）。\n- **目标痛点与动机**：\n  - 当真实缺陷样本极少（且包含 ELPV `0.333/0.666` 模糊置信标注）时，直接用普通合成裂纹训练监督头容易出现两个灾难：**（1）模型学到的是“合成贴片边缘痕迹”而非真裂纹**；**（2）低质失败合成图或模糊人工标注扭曲梯度边界**。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    TR[\"训练/开发组件缺陷与正常背景 (严禁测试组件)\"] --> SYN[\"轻量裂纹合成 + 纹理保真融合 M028 思想 (P011, 首轮无扩散)\"]\n    SYN --> FLT[\"DINOv2 特征差分质检过滤器 M023 (P010, D > T)\"]\n    ELPV[\"ELPV 0.333/0.666 不确定标注样本\"] --> W[\"样本级 IQR/置信软权重 M029 (P012)\"]\n    FLT --> W\n    W --> HEAD[\"冻结 DINOv2 + 轻量置信度头 (M024/M025, P010)\"]\n    HEAD --> OUT[\"轻量裂纹识别分支 (与正常检索基线正交验证)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将今日三篇各自最轻量、ROI 最高的“数据工程模块”拧成一条**无需跑 FLUX/AnyDoor 大模型的实用流水线**：\n    - `M028` 思想保护多晶晶粒背景不被涂抹失真；\n    - `M023` 过滤器自动踢出“改了跟没改一样”的伪缺陷并抽出更干净的 Mask；\n    - `M025`（像素级）+ `M029`（样本级）分别吸收掩膜边缘模糊与 `0.333/0.666` 图像标注不确定性，避免非黑即白硬标签逼迫模型过拟合。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **严格防泄露原则**：**所有真实缺陷模板只允许来自训练/开发组件 ID，严禁使用任何测试组件图像生成新样本**。\n  - **等数量公平消融（第一轮不引扩散模型）**：\n    1. `无合成基线`（仅用开发组件样本）\n    2. `普通合成`（等数量）\n    3. `纹理保真 + M023 特征差分质量筛选`（等数量）\n    4. `质量筛选 + M029 样本软权重 + M025 像素置信损失`（对比将 ELPV `0.333/0.666` 硬标 0/1）\n  - **关键指标**：测试组件 `Image AUROC`、`AP`、`FPR@95TPR` 及 `UCF-EL` 像素定位指标；**额外做一项“合成痕迹检验”**——检查模型对仅含背景色调微扰的无裂纹图是否误触发。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（打通像素置信 `M025` + 样本软权 `M029` + 特征差分质检 `M023`，零扩散落地） | ⭐⭐⭐⭐☆（复用已有合成管线与冻结 DINOv2，轻量头训练快） | 低（仅训练小型分类/分割头，无需 SD/FLUX） | 合成与真实微裂纹仍可能存在域差距 → 必须固定等数量对比并先与 Idea 1 零训练基线对齐 |"
        },
        {
          "key": "2026-12-28#idea-3",
          "reportDate": "2026-12-28",
          "index": 3,
          "title": "CoMet-Dinomaly（抗噪声污染的多晶正常库稳健特征重建）",
          "badges": [
            "跨日联动"
          ],
          "lineage": "历史 Day 1 `P001`（`M001`–`M003` Dinomaly 重建框架）+ 今日 `P012`（`M029` IQR 饱和反比软降权 + 轻量化 `M030` 损失协方差自适应正则）+ 历史 `P002`（`M006` 正常验证集校准）。",
          "motivation": "- 真实产线收集的“正常光伏片/工业品库”往往难以保证 100% 纯净，偶尔混入微弱裂纹或临界标注（如 ELPV `0.333`）样品。`P001`（Dinomaly）虽靠 `NB + LA + LC + LL` 抑制了过泛化，但仍假设训练集全部为正常样本；一旦混入污染样本，解码器可能学会把微裂纹也“正常恢复”。",
          "mermaid": "flowchart LR\n    U[\"未完全清洗的产线正常库 (含少量异常/0.333 边界片)\"] --> D[\"Dinomaly 冻结 DINOv2-R + NB + 线性注意力解码器 (P001 M001-M003)\"]\n    D --> LOSS[\"每样本重建余弦误差 (作为代理异常分 a_i)\"]\n    LOSS --> IQR[\"带下界保护的 IQR 软权重 M029 (P012, w_min 保护罕见正常晶粒)\"]\n    IQR --> REG[\"周期性 Train-Val 损失协方差自适应 L2 正则 M030 轻量版\"]\n    REG --> D\n    D --> CAL[\"正常验证集 Z-Score 校准 M006 (P002)\"]\n    CAL --> OUT[\"抗污染多晶重建异常检测器\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐☆（针对真实产线脏正常库痛点，把 CoMet 轻量化迁入 Dinomaly）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（只需改动损失加权与周期正则，无需重构架构）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（需训练 Dinomaly 解码器，建议放在 Idea 1 验证之后）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "罕见正常晶粒被误判低权导致 FP 上升 → 加权重下界 $w_{\\min}$ 并严格跟踪 Precision/FPR"
            }
          ],
          "referencedPapers": [
            "P001",
            "P002",
            "P012"
          ],
          "referencedModules": [
            "M001",
            "M003",
            "M006",
            "M029",
            "M030"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：历史 Day 1 `P001`（`M001`–`M003` Dinomaly 重建框架）+ 今日 `P012`（`M029` IQR 饱和反比软降权 + 轻量化 `M030` 损失协方差自适应正则）+ 历史 `P002`（`M006` 正常验证集校准）。\n- **目标痛点与动机**：\n  - 真实产线收集的“正常光伏片/工业品库”往往难以保证 100% 纯净，偶尔混入微弱裂纹或临界标注（如 ELPV `0.333`）样品。`P001`（Dinomaly）虽靠 `NB + LA + LC + LL` 抑制了过泛化，但仍假设训练集全部为正常样本；一旦混入污染样本，解码器可能学会把微裂纹也“正常恢复”。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    U[\"未完全清洗的产线正常库 (含少量异常/0.333 边界片)\"] --> D[\"Dinomaly 冻结 DINOv2-R + NB + 线性注意力解码器 (P001 M001-M003)\"]\n    D --> LOSS[\"每样本重建余弦误差 (作为代理异常分 a_i)\"]\n    LOSS --> IQR[\"带下界保护的 IQR 软权重 M029 (P012, w_min 保护罕见正常晶粒)\"]\n    IQR --> REG[\"周期性 Train-Val 损失协方差自适应 L2 正则 M030 轻量版\"]\n    REG --> D\n    D --> CAL[\"正常验证集 Z-Score 校准 M006 (P002)\"]\n    CAL --> OUT[\"抗污染多晶重建异常检测器\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 利用 Dinomaly 自身天然具备的每样本重建误差作为 `M029` 的零额外开销代理分 $a_i$，并在权重函数中显式加入**多晶防误报下界** $w_i = \\max(w_{\\min}, \\min(1, t/a_i))$（$w_{\\min}\\in[0.2, 0.5]$），防止 `P012` Table 4 揭示的“精确率下滑”在宽分布正常晶粒上被放大。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集与污染协议**：在干净正常训练集上人为注入 `0% / 5% / 10%` 真实异常（或将 ELPV `0.333` 混入），对照：原版 `Dinomaly` / `Dinomaly + M029` / `Dinomaly + M029(带 w_min 下界) + 轻量 M030`；同步监控 `AUROC`、**漏检率（FN）与罕见正常晶粒误报率（FP）**。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐☆（针对真实产线脏正常库痛点，把 CoMet 轻量化迁入 Dinomaly） | ⭐⭐⭐⭐☆（只需改动损失加权与周期正则，无需重构架构） | 中（需训练 Dinomaly 解码器，建议放在 Idea 1 验证之后） | 罕见正常晶粒被误判低权导致 FP 上升 → 加权重下界 $w_{\\min}$ 并严格跟踪 Precision/FPR |"
        }
      ],
      "bodyMarkdown": "# 每日计算机论文 Idea 报告 · 2026-12-28（Day 4）\n\n> **今日总览**：今日三篇围绕**「缺陷样本不足、高质量合成与噪声鲁棒性」**构成了完整的**“合成（`TF-IDG`）→ 质检过滤与通用表征适配（`AnomalyVFM`）→ 抗噪稳健学习（`CoMet`）”**数据闭环。整体评级为**强互补（但全量串联 FLUX + AnyDoor + MAML 算力过重，须分阶段拆解落地）**；最优先推荐**无需训练、即刻可跑的 `DualParadigm-EL`**：直接用公开预训练 `AnomalyVFM` 权重提供独立通用缺陷证据，与你已有的 `AnomalyDINO` 基线及**已收藏的 `GrainEnv-AD`（`M013`）**经 `M006` 校准融合。同时严格响应你在网页端的反馈：**避开已标记 `rejected` 的 `2026-12-27#idea-2`（`DualSpace-AD` / `M016`）**。\n\n---\n\n## 一、今日三篇论文速览与模块对比矩阵\n\n| ID | 论文标题 / 简题 | 会议/年份 | 核心领域 | 解决的核心痛点 | 提炼模块 ID | 信息完整度 | 详情笔记 |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n| P010 | AnomalyVFM – Transforming Vision Foundation Models into Zero-Shot Anomaly Detectors | CVPR 2026 | 零样本异常检测 / 合成数据 | 纯 VFM 缺乏多样化辅助数据且只微调浅层输出头 | M023, M024, M025 | Full PDF | [P010 笔记](../knowledge-base/papers/P010_2026-12-28_anomalyvfm.md) |\n| P011 | Training-Free Industrial Defect Generation with Diffusion Models | ICCV 2025 | 缺陷生成 / 扩散模型 | 少样本/单样本下复杂与微小缺陷合成失真且背景纹理割裂 | M026, M027, M028 | Full PDF | [P011 笔记](../knowledge-base/papers/P011_2026-12-28_tf-idg.md) |\n| P012 | Towards Real Unsupervised Anomaly Detection Via Confident Meta-Learning | ICCV 2025 | 抗噪异常检测 / 元学习 | 未清洗训练集混有异常或边界噪声会高估正常协方差致漏检 | M029, M030 | Full PDF | [P012 笔记](../knowledge-base/papers/P012_2026-12-28_comet.md) |\n\n> 本期 3 篇均已读取 **Full PDF 原文**（`P010` 含 7 页补充材料，共 19 页）并核对全部核心公式与实验表。注：`P010` 属于**基于合成数据的零样本迁移协议**，而非纯无训练方法；`P011` 生成阶段免训练，但下游检测器需训练。\n\n---\n\n## 二、今日三篇组合可行性诊断（Anti-Forcing 评估）\n\n- **总体判定**：`强互补（“合成 → 质检 → 抗噪学习”数据闭环成立，但须拆解掉重型扩散/MAML 全量开销）`\n- **逐对兼容性分析**：\n\n| 论文组合对 | 兼容性评级 | 真互补 / 假拼接说明 | 接口与假设冲突点 |\n| :--- | :--- | :--- | :--- |\n| P010 × P011 | 强互补（可直接组合） | `TF-IDG` 专注**少样本保真与背景纹理无缝融合（`M028`）**，`AnomalyVFM` 提供**DINOv2 特征差分自动过滤门（`M023`，Table 5 移除掉点 14.6 P-AUC）**与 LoRA 置信度学习头（`M024`/`M025`），首尾无缝对接。 | 完整 FLUX + AnyDoor/SD2.1 + DINOv2-G/14 显存与耗时门槛高；且 `P010` Supp Sec. A 提醒通用生成模型在灰度强域偏移影像（如医疗/光伏 EL）上易失真。 |\n| P010 × P012 | 局部模块可迁移 | 形成**像素级置信度（`M025`）× 图像/样本级置信度（`M029`）**双层抗噪，恰可同时处理“合成掩膜边界模糊”与“ELPV `0.333/0.666` 不确定标注”。 | `P010` 公开权重推理态无需 `M029`，仅在训练/微调阶段结合；须留意 `P010` KSDD 的低 `P-F1-Max`（10.1%）及 `P012` Table 4 的精确率小幅下降权衡。 |\n| P011 × P012 | 局部模块可迁移 | `M029` 可自动压低 `TF-IDG` 少样本合成中残留的低质量/偏离分布样本（Table 4 揭示 1-shot 明显存在参考偏移）对下游检测器的误导。 | 不能把测试组件真实缺陷图用于 `TF-IDG` 生成新样本（严守防泄露红线）；第一轮无需完整扩散模型。 |\n\n---\n\n## 三、核心创新 Idea 提案\n\n### Idea 1：DualParadigm-EL（通用缺陷先验与正常晶粒检索的双范式门控协同） `[今日单篇复用 | 跨日联动]`\n\n- **来源血统**：主干 `AnomalyDINO` + 今日 `P010`（`M024` 预训练 `AnomalyVFM` 通用缺陷头及自预测置信度图 $c$）+ **跨日复用你已收藏的 `2026-12-26#idea-2`（`GrainEnv-AD`：`P006` `M013` G2L 多晶晶粒原型库）** + 历史 `P002`（`M006` 正常验证集 Z-Score / 分位数校准）+ 可选历史 `P008`（`M018` JAFAR 用于像素级对齐验证）。\n- **目标痛点与动机**：\n  - 你现有的 `AnomalyDINO`（94.05% 基线）本质是**单范式正常记忆库检索**——只知道“像不像正常晶粒”，不具备“通用裂纹/损伤长什么样”的判别先验，面对微弱或罕见裂纹容易漏检。\n  - `AnomalyVFM` 则代表完全正交的第二范式——经过多样化合成缺陷微调后的**通用缺陷先验检测器**（DINOv2 版平均 I/P-AUROC 达 `90.2/93.4%`，A100 仅 `20.5 ms/图`）。但它存在明确预警：**Table 2 中 KSDD 表面裂纹虽达 `99.0%` P-AUROC，但 `P-F1-Max` 仅 `10.1%`**，说明单独使用它很容易在复杂表面纹理上产生大量阈值敏感假阳性。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测光伏 EL 图 (按组件 ID 严格划分)\"] --> AD[\"AnomalyDINO 正常检索分支 (可选接 P008 M018 JAFAR)\"]\n    I --> VFM[\"预训练 AnomalyVFM M024 (P010, 公开权重零训练)\"]\n    I --> G2L[\"正常晶粒 G2L 原型库 M013 (P006, 收藏方向 GrainEnv-AD)\"]\n    AD --> CAL[\"独立开发集分位数 / Z-Score 校准 M006 (P002)\"]\n    VFM --> CAL\n    VFM --> CONF[\"置信度图 c (M024 自预测不确定性)\"]\n    G2L --> GATE[\"置信度门控融合 (晶粒高相似区抑制伪告警)\"]\n    CONF --> GATE\n    CAL --> GATE\n    GATE --> OUT[\"图像与像素双范式异常分 + 漏检/误报归因\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 两类检测器的失效模式**高度正交**：正常检索擅长识别“正常晶粒高频纹理”（低误报底盘），却可能把与正常晶粒局部相似的微裂纹漏掉；`AnomalyVFM` 擅长捕获“跨类通用裂纹形状”（高排序召回），却容易在罕见正常晶粒处误告警。\n  - 通过**独立开发集分位数校准（`M006`）+ 自预测置信度图 $c$ 与 `M013` 正常晶粒相似度的门控融合**，仅在 `AnomalyVFM` 置信度高且非典型正常晶粒区放大其缺陷证据，从而在**尽量不推高正常晶粒误报**的前提下补齐 `AnomalyDINO` 的漏检。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **版本纪律**：直接加载 `MaticFuc/anomalyvfm_dinov2`（TorchHub 单图推理，无需训练）；因当前仓库配置与原文略有差异，实验记录中**务必固定并登记仓库 commit/版本**。\n  - **数据集与防泄露划分**：\n    - **图像级**：严格固定**已核验的 ELPV 组件 ID 划分**（**禁止**在旧 802 张验证集上反复挑选融合参数！）；\n    - **像素级**：在 `UCF-EL` 上核验细裂纹定位收益。\n  - **对照消融组**：\n    1. `AnomalyDINO` 单独使用\n    2. `AnomalyVFM` 单独使用（观察其在 EL 灰度域的独立迁移基线与误报特征）\n    3. `分位数校准后等权融合`\n    4. `置信度门控融合（利用 M024 置信度图 c）`\n    5. `置信度门控融合 + M013 G2L 正常晶粒守门`\n  - **关键指标**：`Image AUROC`、`AP`、`FPR@95TPR`、**漏检数（FN）与正常晶粒误报数（FP）**；`UCF-EL` 报告 `Pixel AUROC` / `AUPRO`。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把“正常记忆检索”与“通用合成缺陷先验”两类正交证据通过置信度与晶粒守门协同融合） | ⭐⭐⭐⭐⭐（无需训练新模型，可直接加载公开 `AnomalyVFM` 权重快速对比） | 低（单图前向 `20.5 ms` @ A100；无扩散、无 MAML） | KSDD 警示低 `P-F1` 风险及灰度 EL 域偏移 → 严格用独立开发组件 ID 校准并重点盯 `FPR@95TPR` 与 FN/FP 变化 |\n\n---\n\n### Idea 2：CleanSynth-CoMet（纹理保真、特征质检与双层置信降权的轻量裂纹学习分支） `[今日内组合 | 跨日联动]`\n\n- **来源血统**：冻结 `DINOv2`（可选 `P008` `M018` JAFAR 高清化）+ 轻量分类/分割头（借鉴 `P010` `M024` 置信度输出头 + `M025` 像素级置信度损失）+ 今日 `P011`（`M028` 局部纹理/背景保真思想，第一轮**不引入扩散模型**）+ 今日 `P010`（`M023` DINOv2 特征差分过滤 $D>T$）+ 今日 `P012`（`M029` IQR 样本级软降权，同时适配 ELPV `0.333/0.666` 不确定标注）。\n- **目标痛点与动机**：\n  - 当真实缺陷样本极少（且包含 ELPV `0.333/0.666` 模糊置信标注）时，直接用普通合成裂纹训练监督头容易出现两个灾难：**（1）模型学到的是“合成贴片边缘痕迹”而非真裂纹**；**（2）低质失败合成图或模糊人工标注扭曲梯度边界**。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    TR[\"训练/开发组件缺陷与正常背景 (严禁测试组件)\"] --> SYN[\"轻量裂纹合成 + 纹理保真融合 M028 思想 (P011, 首轮无扩散)\"]\n    SYN --> FLT[\"DINOv2 特征差分质检过滤器 M023 (P010, D > T)\"]\n    ELPV[\"ELPV 0.333/0.666 不确定标注样本\"] --> W[\"样本级 IQR/置信软权重 M029 (P012)\"]\n    FLT --> W\n    W --> HEAD[\"冻结 DINOv2 + 轻量置信度头 (M024/M025, P010)\"]\n    HEAD --> OUT[\"轻量裂纹识别分支 (与正常检索基线正交验证)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 将今日三篇各自最轻量、ROI 最高的“数据工程模块”拧成一条**无需跑 FLUX/AnyDoor 大模型的实用流水线**：\n    - `M028` 思想保护多晶晶粒背景不被涂抹失真；\n    - `M023` 过滤器自动踢出“改了跟没改一样”的伪缺陷并抽出更干净的 Mask；\n    - `M025`（像素级）+ `M029`（样本级）分别吸收掩膜边缘模糊与 `0.333/0.666` 图像标注不确定性，避免非黑即白硬标签逼迫模型过拟合。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **严格防泄露原则**：**所有真实缺陷模板只允许来自训练/开发组件 ID，严禁使用任何测试组件图像生成新样本**。\n  - **等数量公平消融（第一轮不引扩散模型）**：\n    1. `无合成基线`（仅用开发组件样本）\n    2. `普通合成`（等数量）\n    3. `纹理保真 + M023 特征差分质量筛选`（等数量）\n    4. `质量筛选 + M029 样本软权重 + M025 像素置信损失`（对比将 ELPV `0.333/0.666` 硬标 0/1）\n  - **关键指标**：测试组件 `Image AUROC`、`AP`、`FPR@95TPR` 及 `UCF-EL` 像素定位指标；**额外做一项“合成痕迹检验”**——检查模型对仅含背景色调微扰的无裂纹图是否误触发。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（打通像素置信 `M025` + 样本软权 `M029` + 特征差分质检 `M023`，零扩散落地） | ⭐⭐⭐⭐☆（复用已有合成管线与冻结 DINOv2，轻量头训练快） | 低（仅训练小型分类/分割头，无需 SD/FLUX） | 合成与真实微裂纹仍可能存在域差距 → 必须固定等数量对比并先与 Idea 1 零训练基线对齐 |\n\n---\n\n### Idea 3：CoMet-Dinomaly（抗噪声污染的多晶正常库稳健特征重建） `[跨日联动]`\n\n- **来源血统**：历史 Day 1 `P001`（`M001`–`M003` Dinomaly 重建框架）+ 今日 `P012`（`M029` IQR 饱和反比软降权 + 轻量化 `M030` 损失协方差自适应正则）+ 历史 `P002`（`M006` 正常验证集校准）。\n- **目标痛点与动机**：\n  - 真实产线收集的“正常光伏片/工业品库”往往难以保证 100% 纯净，偶尔混入微弱裂纹或临界标注（如 ELPV `0.333`）样品。`P001`（Dinomaly）虽靠 `NB + LA + LC + LL` 抑制了过泛化，但仍假设训练集全部为正常样本；一旦混入污染样本，解码器可能学会把微裂纹也“正常恢复”。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    U[\"未完全清洗的产线正常库 (含少量异常/0.333 边界片)\"] --> D[\"Dinomaly 冻结 DINOv2-R + NB + 线性注意力解码器 (P001 M001-M003)\"]\n    D --> LOSS[\"每样本重建余弦误差 (作为代理异常分 a_i)\"]\n    LOSS --> IQR[\"带下界保护的 IQR 软权重 M029 (P012, w_min 保护罕见正常晶粒)\"]\n    IQR --> REG[\"周期性 Train-Val 损失协方差自适应 L2 正则 M030 轻量版\"]\n    REG --> D\n    D --> CAL[\"正常验证集 Z-Score 校准 M006 (P002)\"]\n    CAL --> OUT[\"抗污染多晶重建异常检测器\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 利用 Dinomaly 自身天然具备的每样本重建误差作为 `M029` 的零额外开销代理分 $a_i$，并在权重函数中显式加入**多晶防误报下界** $w_i = \\max(w_{\\min}, \\min(1, t/a_i))$（$w_{\\min}\\in[0.2, 0.5]$），防止 `P012` Table 4 揭示的“精确率下滑”在宽分布正常晶粒上被放大。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集与污染协议**：在干净正常训练集上人为注入 `0% / 5% / 10%` 真实异常（或将 ELPV `0.333` 混入），对照：原版 `Dinomaly` / `Dinomaly + M029` / `Dinomaly + M029(带 w_min 下界) + 轻量 M030`；同步监控 `AUROC`、**漏检率（FN）与罕见正常晶粒误报率（FP）**。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐☆（针对真实产线脏正常库痛点，把 CoMet 轻量化迁入 Dinomaly） | ⭐⭐⭐⭐☆（只需改动损失加权与周期正则，无需重构架构） | 中（需训练 Dinomaly 解码器，建议放在 Idea 1 验证之后） | 罕见正常晶粒被误判低权导致 FP 上升 → 加权重下界 $w_{\\min}$ 并严格跟踪 Precision/FPR |\n\n---\n\n## 四、跨日知识库联动记录\n\n| 唤醒的历史资产 | 触发关联维度 | 如何在今日报告中被复用 / 为什么最终放弃 |\n| :--- | :--- | :--- |\n| **`2026-12-26#idea-2`（用户已收藏 `GrainEnv-AD`）** + `P006` `M013`（G2L 背景原型库） | 痛点互补 / 用户重点关注 | **持续深化**：在今日首推 **Idea 1（`DualParadigm-EL`）** 中作为正常晶粒守门分支，缓解 `AnomalyVFM` 在表面纹理上的假阳性（KSDD `P-F1` 仅 `10.1%`）。 |\n| `P002` `M006`（正常验证集 Z-Score / 分位数校准） | 接口兼容 / 通用基座 | 在 Idea 1 与 Idea 3 中负责对齐 `AnomalyDINO` / `AnomalyVFM` / 重建误差的跨范式量纲。 |\n| `P008` `M018`（JAFAR `0.7M` 特征上采样器） | 痛点互补 / 像素定位 | 作为 Idea 1 与 Idea 2 中的可选细粒度特征增强组件（`UCF-EL` 像素定位阶段对比）。 |\n| `P001` `M001`–`M003`（Dinomaly 重建框架） | 痛点互补 | 在 **Idea 3（`CoMet-Dinomaly`）** 中首次唤醒，补齐其对“未清洗脏训练集”的鲁棒短板。 |\n| **`2026-12-27#idea-2`（`DualSpace-AD` / `P007 M016`）** | **用户反馈 `rejected`（主动避开）** | 用户已在网页端标记为 `rejected`，遵循 `daily-paper-idea` 阶段 1 记忆法则，**今日全部 Idea 主动避开 DINOv3 去偏投影路径**。 |\n| `P004`（`M009`–`M010`）/ `P005`（`M011`–`M012`） | **Anti-Forcing 排除记录** | 属于 S3OD 候选 Mask 纠错支线（另见用户收藏的 `2026-12-26#idea-1` 与 `2026-12-27#idea-3`），与今日“缺陷合成与抗噪 AD”主题域不同，不强行缝合。 |\n| `P009` `M022`（硬众数投票） / `P006` `M015`（KDE-AT） | **Anti-Forcing 延续禁用** | 继续严守工业微缺陷与单峰正常硅片分布边界，不使用硬众数投票与双峰谷底阈值。 |\n\n---\n\n## 五、今日知识库增量日志\n\n- **新增论文**：`P010`（AnomalyVFM）、`P011`（TF-IDG）、`P012`（CoMet） → 已追加至 [index.md](../knowledge-base/index.md)\n- **新增模块**：`M023`–`M030` → 已追加至 [module-bank.md](../knowledge-base/module-bank.md)（累计 `M001`–`M030` 共 30 个可复用模块）\n- **PDF 归档**：三篇均已本地归档至 `pdfs/2026.12.28/`\n- **下一步优先级建议**：\n  1. **立刻可跑（最高性价比）**：用公开预训练权重 `MaticFuc/anomalyvfm_dinov2`（记录仓库精确版本），在**已核验的 ELPV 组件 ID 划分**上执行 **Idea 1（`DualParadigm-EL`）** 对照实验，重点检查它是否能挽救 `AnomalyDINO` 漏检的裂纹而不增加正常晶粒误报（并在 `UCF-EL` 核验像素定位）。\n  2. **二阶段（若需补强小样本监督）**：不搭建 FLUX/AnyDoor 大模型，先在现有合成管线上按等数量跑 **Idea 2（`CleanSynth-CoMet`）** 消融（严格锁定真实缺陷仅来自训练/开发组件）。\n  3. **三阶段（若后续面对脏正常库）**：再验证 **Idea 3（`CoMet-Dinomaly`）**。\n"
    },
    {
      "id": "2026-12-27",
      "file": "daily-ideas/2026-12-27.md",
      "date": "2026-12-27",
      "dayIndex": 3,
      "title": "每日计算机论文 Idea 报告 · 2026-12-27（Day 3）",
      "summary": "今日三篇围绕**「DINO 特征的空间偏差、分辨率增强与区域相关性约束」**形成高度清晰的分工互补（`INSID3` 治跨图位置偏差，`JAFAR` 治粗网格混叠，`CorrCLIP` 治跨区域乱注意）。整体诊断为**强互补（局部模块可直接组合，但须严控接口先后顺序与工业 AD 假设边界）**；最推荐优先落地的是直接承接你**已收藏的 Day 2 Idea 2（`GrainEnv-AD`）**的 **`FineGrainEnv-AD`（先独立验证 `JAFAR 24²→48²` 无训练消融，再按需接入区域软约束与晶粒原型库）**。",
      "verdict": "`强互补（局部模块可直接组合，但须严控假设边界与执行顺序）`",
      "newPapers": [
        "P007",
        "P008",
        "P009"
      ],
      "reusedPapers": [
        "P002",
        "P003",
        "P004",
        "P005",
        "P006"
      ],
      "ideasCount": 3,
      "ideas": [
        {
          "key": "2026-12-27#idea-1",
          "reportDate": "2026-12-27",
          "index": 1,
          "title": "FineGrainEnv-AD（高清特征引导与区域软约束的光伏微裂纹无训练定位）",
          "badges": [
            "今日内组合",
            "跨日联动"
          ],
          "lineage": "主干 `AnomalyDINO` + 融入今日 `P008`（`M018` JAFAR 上采样器）+ 今日 `P009`（`M020`/`M021` 软化改写，禁用 `M022`）+ **跨日复用你已收藏的 `2026-12-26#idea-2 GrainEnv-AD`**（`P006` `M013` G2L 多晶晶粒原型库 + `P002` `M006` 验证集 Z-Score 校准）+ 可选 `P003`（`M007` 未归一化双向互惠核验）。",
          "motivation": "- 你当前的 Poly 光伏基线为 **94.05% AnomalyDINO**（DINOv2-S/14 在 `336×336` 下仅输出 `24×24` 粗网格）。极细微裂纹往往横跨少数像素，在 `24×24` Token 中容易被周围大面积正常晶粒纹理**边界混叠（boundary contamination）**淹没；而简单双线性插值无法恢复边缘几何。",
          "mermaid": "flowchart LR\n    I[\"待测光伏 EL 图与正常参考图 (高分辨率)\"] --> DINO[\"冻结 DINOv2-S/14 (粗特征 24x24)\"]\n    I --> J[\"JAFAR 上采样器 M018 (P008, 0.7M 权重)\"]\n    DINO --> J\n    J --> FHR[\"高清对齐特征 F_HR (起步 48x48, 严守原度量空间)\"]\n    FHR --> RET[\"AnomalyDINO 检索误差 S_raw\"]\n    FHR --> G2L[\"正常晶粒 G2L 原型检索 M013 (P006)\"]\n    FHR --> SR[\"无-SAM 凝聚聚类或轻区域掩膜 (P007 M017 / P009 M020)\"]\n    SR --> SOFT[\"异常门控软化区域一致修正 (禁用硬众数 M022)\"]\n    RET --> SOFT\n    G2L --> CAL[\"正常验证集 Z-Score 校准与非对称融合 M006 (P002)\"]\n    SOFT --> CAL\n    CAL --> OUT[\"像素级缺陷热图与误报抑制结果\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（把 JAFAR 凸组合去混合特性与 CorrCLIP 量化瓶颈及异常门控软约束耦合，直接服务微裂纹检测）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（免训练，直接复用现有 DINOv2-S/14 权重与 JAFAR 公开 `0.7M` 权重，无需等待 DINOv3 权限）"
            },
            {
              "label": "算力/资源需求",
              "value": "低至中（`48²/56²` 仅上采样器前向约 `0.6 GB / 4.0 ms` @ A100，整体显存视检索库大小而定）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "1. 凸组合上限导致极细裂纹未增益 → 严格对比高分输入基线；2. 多晶晶粒高频纹理诱发伪边界 → 仅在验证集调门控并搭配 `M013`/`M006`"
            }
          ],
          "referencedPapers": [
            "P002",
            "P003",
            "P006",
            "P007",
            "P008",
            "P009"
          ],
          "referencedModules": [
            "M006",
            "M007",
            "M013",
            "M017",
            "M018",
            "M020",
            "M021",
            "M022"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `AnomalyDINO` + 融入今日 `P008`（`M018` JAFAR 上采样器）+ 今日 `P009`（`M020`/`M021` 软化改写，禁用 `M022`）+ **跨日复用你已收藏的 `2026-12-26#idea-2 GrainEnv-AD`**（`P006` `M013` G2L 多晶晶粒原型库 + `P002` `M006` 验证集 Z-Score 校准）+ 可选 `P003`（`M007` 未归一化双向互惠核验）。\n- **目标痛点与动机**：\n  - 你当前的 Poly 光伏基线为 **94.05% AnomalyDINO**（DINOv2-S/14 在 `336×336` 下仅输出 `24×24` 粗网格）。极细微裂纹往往横跨少数像素，在 `24×24` Token 中容易被周围大面积正常晶粒纹理**边界混叠（boundary contamination）**淹没；而简单双线性插值无法恢复边缘几何。\n  - 与此同时，已收藏的 `GrainEnv-AD` 聚焦用 `M013` G2L 正常晶粒原型库压制正常晶粒误报——如果引入高清化特征并配合**保护裂纹峰值的软化区域作用域约束**，就能同步打通“细裂纹召回”与“正常晶粒降误报”两端。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测光伏 EL 图与正常参考图 (高分辨率)\"] --> DINO[\"冻结 DINOv2-S/14 (粗特征 24x24)\"]\n    I --> J[\"JAFAR 上采样器 M018 (P008, 0.7M 权重)\"]\n    DINO --> J\n    J --> FHR[\"高清对齐特征 F_HR (起步 48x48, 严守原度量空间)\"]\n    FHR --> RET[\"AnomalyDINO 检索误差 S_raw\"]\n    FHR --> G2L[\"正常晶粒 G2L 原型检索 M013 (P006)\"]\n    FHR --> SR[\"无-SAM 凝聚聚类或轻区域掩膜 (P007 M017 / P009 M020)\"]\n    SR --> SOFT[\"异常门控软化区域一致修正 (禁用硬众数 M022)\"]\n    RET --> SOFT\n    G2L --> CAL[\"正常验证集 Z-Score 校准与非对称融合 M006 (P002)\"]\n    SOFT --> CAL\n    CAL --> OUT[\"像素级缺陷热图与误报抑制结果\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  1. **凸组合去混合边界优势与诚实上限**：JAFAR（Eq. 1）是 $\\hat{F}_{HR} = A \\cdot F_{lr}$ 的**无 Value 投影凸组合**，它零域偏移地保留了 DINOv2 原生检索度量空间，能够利用高分辨率原图边缘把混在粗 Patch 里的裂纹特征与正常背景**去混合分离（de-mix）**；但也正因它是凸组合，如果 `24×24` 粗特征中没有任何 Patch 对某条极细裂纹产生响应，JAFAR 无法“无中生有”，因此**必须通过消融验证而非假设其必涨**。\n  2. **解决 CorrCLIP Table 4 量化死结并避开 MC 漏检陷阱**：JAFAR 以 `0.7M` 参数直接突破 CorrCLIP `42²` 的效率瓶颈；同时我们明确**删除**硬众数投票 `M022`（MC），将 `M020`（SR）改写为**异常分门控软平滑**：仅在低原始异常分的正常晶粒区域内加强一致性，高分疑似微裂纹 Patch 保留独立响应不被周边正常像素拉平。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **两阶段推进策略（严格遵循先单模块、后组合）**：\n    - **阶段 A（零训练、最快验证）**：仅将 `M018`（JAFAR 预训练 DINOv2-S/14 权重）接在现有 AnomalyDINO 特征提取之后、正常特征检索之前。参考图与待测图走完全相同的 `24×24 → 48×48` 上采样流程，固定 Backbone、参考库、评分方式与数据划分。\n    - **阶段 B（有明确收益后再叠加）**：接入异常门控软作用域 `M020`（替换重型 SAM2）及 Day 2 收藏的 `M013` G2L 晶粒原型库 + `M006` Z-Score 校准（必要时叠加 `M007` 双向互惠核验）。\n  - **数据集 / 基准**：`UCF-EL`（或含像素级标注的光伏/工业缺陷数据集）评估细粒度定位；`ELPV` 评估图像级误报与整体 AUROC。\n  - **对照基线与核心消融组**：\n    1. 原始 `AnomalyDINO (24×24)`\n    2. `特征双线性上采样 (48×48)`（验证是否只是插值平滑效果）\n    3. `AnomalyDINO + JAFAR (48×48)`（验证核心去混合收益）\n    4. `直接增大 DINOv2 输入分辨率`（对比精度/显存/耗时性价比）\n    5. `JAFAR + 软化区域约束 M020`（vs 硬 `M022` 众数投票对照组，证实保护细裂纹）\n    6. `JAFAR + 软化区域约束 + M013 G2L + M006`（完整联动 `GrainEnv-AD`）\n  - **关键指标**：`Pixel AUROC`、`AUPRO`、`IoU`、**细裂纹 Recall**、**正常晶粒区域误报率（FPR）**、**全流程显存与推理耗时**（ELPV 验证 `Image AUROC`）。**切勿把特征可视化变锐利直接当作检测性能提升！**\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把 JAFAR 凸组合去混合特性与 CorrCLIP 量化瓶颈及异常门控软约束耦合，直接服务微裂纹检测） | ⭐⭐⭐⭐⭐（免训练，直接复用现有 DINOv2-S/14 权重与 JAFAR 公开 `0.7M` 权重，无需等待 DINOv3 权限） | 低至中（`48²/56²` 仅上采样器前向约 `0.6 GB / 4.0 ms` @ A100，整体显存视检索库大小而定） | 1. 凸组合上限导致极细裂纹未增益 → 严格对比高分输入基线；2. 多晶晶粒高频纹理诱发伪边界 → 仅在验证集调门控并搭配 `M013`/`M006` |"
        },
        {
          "key": "2026-12-27#idea-2",
          "reportDate": "2026-12-27",
          "index": 2,
          "title": "DualSpace-AD（位置感知与去偏双空间光伏异常检索）",
          "badges": [
            "跨日联动",
            "模块重构"
          ],
          "lineage": "主干 `DINOv3` 异常检索 + 今日 `P007`（`M016` 噪声子空间正交投影 + `M017` 双空间聚合思想）+ 历史 `P002`（`M006` 正常验证集 Z-Score 校准）+ 历史 `P003`（`M007` 未归一化双向互惠核验）。",
          "motivation": "- 若未来升级到 DINOv3 骨干，虽然特征语义与几何质量提升，但 `P007` 已证实 DINOv3 跨图匹配存在显著**位置偏差**——它可能仅因两个 Patch 坐标相同就误判正常，或反过来导致不同电池片纹理匹配失真。",
          "mermaid": "flowchart LR\n    I[\"光伏电池片 EL 图像与正常参考库\"] --> D3[\"冻结 DINOv3 编码器 (原始特征 F)\"]\n    N[\"单张高斯噪声图 I_noise\"] --> SVD[\"SVD 位置子空间估计 B = V_top_s (M016, P007)\"]\n    D3 --> RAW[\"位置保留分支 (原始特征 F: 主栅线/结构对齐)\"]\n    D3 --> PRJ[\"正交投影去偏 F̃ = F(I - BB^T) (M016)\"]\n    SVD --> PRJ\n    PRJ --> TEX[\"纹理去偏分支 + 双向互惠核验 M007 (P003)\"]\n    RAW --> CAL[\"正常验证集 Z-Score 校准 M006 (P002)\"]\n    TEX --> CAL\n    CAL --> FUSE[\"非对称门控融合 (保护栅线结构异常与纹理裂纹)\"]\n    FUSE --> OUT[\"双空间异常图与误报归因诊断\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（将 INSID3 位置去偏重构为工业结构/纹理双空间职责解耦）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐☆☆（依赖官方 DINOv3 权重申请及子空间秩 $s$ 重新标定）"
            },
            {
              "label": "算力/资源需求",
              "value": "中（SVD 仅需离线单次噪声图前向；双分支检索带来约 2× 近邻查询开销）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "1. 秩 $s$ 过大毁伤语义 → 小范围扫参并设随机投影对照；2. 在 DINOv2 上增益微弱 → 明确限定优先用于 DINOv3"
            }
          ],
          "referencedPapers": [
            "P002",
            "P003",
            "P007",
            "P008"
          ],
          "referencedModules": [
            "M006",
            "M007",
            "M016",
            "M017"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `DINOv3` 异常检索 + 今日 `P007`（`M016` 噪声子空间正交投影 + `M017` 双空间聚合思想）+ 历史 `P002`（`M006` 正常验证集 Z-Score 校准）+ 历史 `P003`（`M007` 未归一化双向互惠核验）。\n- **目标痛点与动机**：\n  - 若未来升级到 DINOv3 骨干，虽然特征语义与几何质量提升，但 `P007` 已证实 DINOv3 跨图匹配存在显著**位置偏差**——它可能仅因两个 Patch 坐标相同就误判正常，或反过来导致不同电池片纹理匹配失真。\n  - 然而在光伏电致发光（EL）图像中，**主栅线与细栅线的绝对空间位置本身就是合法结构先验**（错位/断栅属于异常），把位置信息全盘投影剔除反而会削弱位置敏感缺陷的检出率。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"光伏电池片 EL 图像与正常参考库\"] --> D3[\"冻结 DINOv3 编码器 (原始特征 F)\"]\n    N[\"单张高斯噪声图 I_noise\"] --> SVD[\"SVD 位置子空间估计 B = V_top_s (M016, P007)\"]\n    D3 --> RAW[\"位置保留分支 (原始特征 F: 主栅线/结构对齐)\"]\n    D3 --> PRJ[\"正交投影去偏 F̃ = F(I - BB^T) (M016)\"]\n    SVD --> PRJ\n    PRJ --> TEX[\"纹理去偏分支 + 双向互惠核验 M007 (P003)\"]\n    RAW --> CAL[\"正常验证集 Z-Score 校准 M006 (P002)\"]\n    TEX --> CAL\n    CAL --> FUSE[\"非对称门控融合 (保护栅线结构异常与纹理裂纹)\"]\n    FUSE --> OUT[\"双空间异常图与误报归因诊断\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - INSID3 原版是“图内聚类用原特征、跨图匹配用去偏特征”，而在光伏异常检测中进一步演化为**“位置结构异常由原特征负责、随机晶粒纹理匹配由去偏特征负责”**的双证据互补架构；配合 `M007` Pre-Softmax 双向互惠过滤与 `M006` Z-Score 量纲对齐，避免任一空间单独决策造成漏检或误报。\n  - **关键接口守卫**：若后续与 `P008`（JAFAR）联合使用，**必须在原始 `F` 上先跑完 JAFAR（保 RoPE），再从高清特征分支出 `F̃`**。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **前置条件**：取得官方 `DINOv3`（S/B/L）权重权限（`P007` Sec. 3.1 提示 DINOv2 上位置偏差较弱，不建议在 DINOv2 上盲目期望高收益）。\n  - **数据集 / 基准**：`ELPV` 与 `UCF-EL`（单独统计**多晶晶粒误报率**与**栅线/微裂纹两类缺陷召回率**）。\n  - **核心消融组**：\n    1. 原始 `DINOv3` 特征检索\n    2. 全量 `M016` 去偏特征检索（扫描秩 $s$，警惕 Fig. 7 过投影崩塌）\n    3. **强制对照：`等维随机正交投影`**（排除“单纯降维/正则化”带来的假阳性下降）\n    4. **双空间检索（原特征 + 去偏特征 + `M006` 校准，可选 `+M007`）**\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（将 INSID3 位置去偏重构为工业结构/纹理双空间职责解耦） | ⭐⭐⭐☆☆（依赖官方 DINOv3 权重申请及子空间秩 $s$ 重新标定） | 中（SVD 仅需离线单次噪声图前向；双分支检索带来约 2× 近邻查询开销） | 1. 秩 $s$ 过大毁伤语义 → 小范围扫参并设随机投影对照；2. 在 DINOv2 上增益微弱 → 明确限定优先用于 DINOv3 |"
        },
        {
          "key": "2026-12-27#idea-3",
          "reportDate": "2026-12-27",
          "index": 3,
          "title": "JAFAR-DiffDual（轻量高清特征与无-SAM 区域内聚增强的 S3OD 候选纠错）",
          "badges": [
            "跨日联动"
          ],
          "lineage": "今日 `P008`（`M018` JAFAR `0.7M` 上采样器）+ 今日 `P007`（`M017` 无-SAM 原始特征凝聚聚类）+ **跨日复用 Day 2 `2026-12-26#idea-1 DiffDual-Select`**（`P004` `M010` UnionSeg 连续前景 + `P006` `M013` EASE G2L 外部背景 + `P005` `M012` 成对排序框架 + `P002` `M006` 验证集 Z-Score 校准）。",
          "motivation": "- 在 S3OD 候选 Mask 纠错任务中，两个候选 Mask $M_1, M_2$ 的**对称差集 $M_1 \\triangle M_2$** 往往是沿着显著目标轮廓的**细长边界带**。粗粒度 Patch 特征（如 `24×24` 或 `28×28`）在计算这些边界带像素的前景/背景双证据得分时，极易把目标像素与背景像素混在同一个 Patch 里，造成排序信噪比低下。",
          "mermaid": "flowchart LR\n    C[\"S3OD 缓存候选 Mask (M1, M2, M3)\"] --> DIFF[\"提取对称差集边界带 (M1 Δ M2)\"]\n    I[\"原图与已有 DINO 低清特征\"] --> J[\"轻量 JAFAR M018 (P008, 48x48 或 56x56)\"]\n    J --> FHR[\"高清边界对齐特征 F_HR\"]\n    FHR --> CLS[\"无-SAM 凝聚聚类 M017 (P007) 生成局部一致单元\"]\n    FHR --> BG[\"EASE G2L 背景证据 M013 (P006)\"]\n    I --> FG[\"UnionSeg 连续前景证据 M010 (P004, 125 FPS)\"]\n    DIFF --> SCORE[\"差集内前背景双证据 + 区域内聚打分\"]\n    CLS --> SCORE\n    BG --> SCORE\n    FG --> SCORE\n    SCORE --> CAL[\"M006 校准与 M012 成对排序拒改门控 (P002 / P005)\"]\n    CAL --> OUT[\"纠错后 Top-1 候选或保守拒改保留原选\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐☆（以 0.7M 特征去混合精准化解候选差集边界混叠，延续零大模型路线）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（直接叠加于 Day 2 `DiffDual-Select` 缓存框架，无需 SAM2 或 Qwen）"
            },
            {
              "label": "算力/资源需求",
              "value": "低至中（`0.7M` 模块，但 CPU 下全量批跑需实测耗时）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "若基础版 `DiffDual-Select` 尚未稳定获益，叠加高清特征可能放大噪声 → 严格设为 Day 2 MVP 之后的二阶段升级"
            }
          ],
          "referencedPapers": [
            "P002",
            "P004",
            "P005",
            "P006",
            "P007",
            "P008"
          ],
          "referencedModules": [
            "M006",
            "M010",
            "M012",
            "M013",
            "M017",
            "M018"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：今日 `P008`（`M018` JAFAR `0.7M` 上采样器）+ 今日 `P007`（`M017` 无-SAM 原始特征凝聚聚类）+ **跨日复用 Day 2 `2026-12-26#idea-1 DiffDual-Select`**（`P004` `M010` UnionSeg 连续前景 + `P006` `M013` EASE G2L 外部背景 + `P005` `M012` 成对排序框架 + `P002` `M006` 验证集 Z-Score 校准）。\n- **目标痛点与动机**：\n  - 在 S3OD 候选 Mask 纠错任务中，两个候选 Mask $M_1, M_2$ 的**对称差集 $M_1 \\triangle M_2$** 往往是沿着显著目标轮廓的**细长边界带**。粗粒度 Patch 特征（如 `24×24` 或 `28×28`）在计算这些边界带像素的前景/背景双证据得分时，极易把目标像素与背景像素混在同一个 Patch 里，造成排序信噪比低下。\n  - 同时你的 S3OD 项目偏向轻量/CPU 友好，无法照搬 `Qwen2.5-VL-7B`（`30.59s/图`）或 `SAM2 Hiera-L`。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    C[\"S3OD 缓存候选 Mask (M1, M2, M3)\"] --> DIFF[\"提取对称差集边界带 (M1 Δ M2)\"]\n    I[\"原图与已有 DINO 低清特征\"] --> J[\"轻量 JAFAR M018 (P008, 48x48 或 56x56)\"]\n    J --> FHR[\"高清边界对齐特征 F_HR\"]\n    FHR --> CLS[\"无-SAM 凝聚聚类 M017 (P007) 生成局部一致单元\"]\n    FHR --> BG[\"EASE G2L 背景证据 M013 (P006)\"]\n    I --> FG[\"UnionSeg 连续前景证据 M010 (P004, 125 FPS)\"]\n    DIFF --> SCORE[\"差集内前背景双证据 + 区域内聚打分\"]\n    CLS --> SCORE\n    BG --> SCORE\n    FG --> SCORE\n    SCORE --> CAL[\"M006 校准与 M012 成对排序拒改门控 (P002 / P005)\"]\n    CAL --> OUT[\"纠错后 Top-1 候选或保守拒改保留原选\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 不是另起炉灶重跑分割，而是把 **`M018`（仅 0.7M）精准注入 `DiffDual-Select` 最脆弱的细长差集边界带**，配合 `M017` 无-SAM 聚类在零 MLLM、零 SAM2 的前提下强化区域内部证据一致性，并保留 Day 2 的保守拒改机制防止边界模糊样本被误翻。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **前置依赖**：必须先按 Day 2 计划跑通基础版 `DiffDual-Select`（无 JAFAR）验证双证据确实优于随机改选，再引入本增强项。\n  - **对照消融组**：固定改选率（如 10%），对比 `原始 Pred IoU` / `DiffDual-Select（粗网格/双线性）` / `DiffDual-Select + JAFAR (48²/56²)` / `+ M017 区域内聚聚合`。\n  - **关键指标**：`Top-1`、`Regret`、`MAE`、`MaxF`、`wF` 及 **CPU 端单图增量延迟**（若 CPU 推理 JAFAR 耗时过高，可仅在“高分差集 Top-K 疑似翻盘样本”上按需触发）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐☆（以 0.7M 特征去混合精准化解候选差集边界混叠，延续零大模型路线） | ⭐⭐⭐⭐☆（直接叠加于 Day 2 `DiffDual-Select` 缓存框架，无需 SAM2 或 Qwen） | 低至中（`0.7M` 模块，但 CPU 下全量批跑需实测耗时） | 若基础版 `DiffDual-Select` 尚未稳定获益，叠加高清特征可能放大噪声 → 严格设为 Day 2 MVP 之后的二阶段升级 |"
        }
      ],
      "bodyMarkdown": "# 每日计算机论文 Idea 报告 · 2026-12-27（Day 3）\n\n> **今日总览**：今日三篇围绕**「DINO 特征的空间偏差、分辨率增强与区域相关性约束」**形成高度清晰的分工互补（`INSID3` 治跨图位置偏差，`JAFAR` 治粗网格混叠，`CorrCLIP` 治跨区域乱注意）。整体诊断为**强互补（局部模块可直接组合，但须严控接口先后顺序与工业 AD 假设边界）**；最推荐优先落地的是直接承接你**已收藏的 Day 2 Idea 2（`GrainEnv-AD`）**的 **`FineGrainEnv-AD`（先独立验证 `JAFAR 24²→48²` 无训练消融，再按需接入区域软约束与晶粒原型库）**。\n\n---\n\n## 一、今日三篇论文速览与模块对比矩阵\n\n| ID | 论文标题 / 简题 | 会议/年份 | 核心领域 | 解决的核心痛点 | 提炼模块 ID | 信息完整度 | 详情笔记 |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n| P007 | INSID3: Training-Free In-Context Segmentation with DINOv3 | CVPR 2026 Oral | 上下文分割 / 密集匹配 | DINOv3 强位置偏差导致跨图同位置不同语义 Patch 误匹配 | M016, M017 | Full PDF | [P007 笔记](../knowledge-base/papers/P007_2026-12-27_insid3.md) |\n| P008 | JAFAR: Jack up Any Feature at Any Resolution | NeurIPS 2025 | 特征上采样 / VFM | VFM 14×/16× 下采样淹没细小缺陷与物体边缘 | M018, M019 | Full PDF | [P008 笔记](../knowledge-base/papers/P008_2026-12-27_jafar.md) |\n| P009 | CorrCLIP: Reconstructing Patch Correlations in CLIP for Open-Vocabulary Semantic Segmentation | ICCV 2025 Oral | 开放词表分割 / 相关性重构 | CLIP 末尾自注意力跨语义区域错误交互且相关性图噪声大 | M020, M021, M022 | Full PDF | [P009 笔记](../knowledge-base/papers/P009_2026-12-27_corrclip.md) |\n\n> 本期 3 篇均已读取 **Full PDF 原文**并核对关键公式与实验表（含修正 CorrCLIP 原文中 `SR`/`VR`/`FR`/`MC` 模块公式及 Table 1–Table 8 精确数值）。\n\n---\n\n## 二、今日三篇组合可行性诊断（Anti-Forcing 评估）\n\n- **总体判定**：`强互补（局部模块可直接组合，但须严控假设边界与执行顺序）`\n- **逐对兼容性分析**：\n\n| 论文组合对 | 兼容性评级 | 真互补 / 假拼接说明 | 接口与假设冲突点 |\n| :--- | :--- | :--- | :--- |\n| P008 × P009 | 强互补（可直接组合） | **直击论文明确暴露的痛点**：CorrCLIP Table 4 证明把 Mask 下采样到粗网格会造成严重定量误差（VOC21 `21²→84²` 从 `64.7→70.2`），作者仅因朴素上采样耗时显存过重而止步于 `42×42`。JAFAR（0.7M 参数）恰好低成本填补该高分辨率特征瓶颈。 | 工业微缺陷检测（AD）场景中**必须禁用 CorrCLIP 的硬众数投票 `M022`（MC）**，并把 `M020`（SR）改为异常分门控软约束，否则极细裂纹会被晶粒均值/众数抹平。 |\n| P007 × P008 | 局部模块可迁移 | 两者接口均可挂载冻结 DINO 系列，分别解决**跨图语义匹配偏差**与**特征空间分辨率**。 | **严格存在先后顺序禁忌**：JAFAR Table 11 证明移除 RoPE 会导致高分辨率性能暴跌（Cityscapes `448²`: `60.86→36.09`），**严禁把去偏特征直接输入 JAFAR**；正确顺序是“原特征 → JAFAR → 仅在跨图纹理分支应用 `M016` 去偏”。此外 P007 Sec. 3.1 指出 DINOv2 位置偏差明显弱于 DINOv3。 |\n| P007 × P009 | 底层思想可类比 / 局部互补 | 两者都遵循“结构化区域内聚”哲学；`M017` 的无-SAM 原始特征层次凝聚聚类（$\\tau=0.6$）可轻量替代 CorrCLIP 中沉重的 SAM2 Hiera-L，在缺乏自然语义边界的多晶硅纹理上构造区域作用域掩膜 `M020`。 | P009 的 `M021`（DINO `Q_D+K_D` 相关性重构）依赖 DINOv1/v2 较强局部一致性；若主干迁到 DINOv3 且跨图匹配需先验证是否引入额外位置偏置。 |\n\n---\n\n## 三、核心创新 Idea 提案\n\n### Idea 1：FineGrainEnv-AD（高清特征引导与区域软约束的光伏微裂纹无训练定位） `[今日内组合 | 跨日联动]`\n\n- **来源血统**：主干 `AnomalyDINO` + 融入今日 `P008`（`M018` JAFAR 上采样器）+ 今日 `P009`（`M020`/`M021` 软化改写，禁用 `M022`）+ **跨日复用你已收藏的 `2026-12-26#idea-2 GrainEnv-AD`**（`P006` `M013` G2L 多晶晶粒原型库 + `P002` `M006` 验证集 Z-Score 校准）+ 可选 `P003`（`M007` 未归一化双向互惠核验）。\n- **目标痛点与动机**：\n  - 你当前的 Poly 光伏基线为 **94.05% AnomalyDINO**（DINOv2-S/14 在 `336×336` 下仅输出 `24×24` 粗网格）。极细微裂纹往往横跨少数像素，在 `24×24` Token 中容易被周围大面积正常晶粒纹理**边界混叠（boundary contamination）**淹没；而简单双线性插值无法恢复边缘几何。\n  - 与此同时，已收藏的 `GrainEnv-AD` 聚焦用 `M013` G2L 正常晶粒原型库压制正常晶粒误报——如果引入高清化特征并配合**保护裂纹峰值的软化区域作用域约束**，就能同步打通“细裂纹召回”与“正常晶粒降误报”两端。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"待测光伏 EL 图与正常参考图 (高分辨率)\"] --> DINO[\"冻结 DINOv2-S/14 (粗特征 24x24)\"]\n    I --> J[\"JAFAR 上采样器 M018 (P008, 0.7M 权重)\"]\n    DINO --> J\n    J --> FHR[\"高清对齐特征 F_HR (起步 48x48, 严守原度量空间)\"]\n    FHR --> RET[\"AnomalyDINO 检索误差 S_raw\"]\n    FHR --> G2L[\"正常晶粒 G2L 原型检索 M013 (P006)\"]\n    FHR --> SR[\"无-SAM 凝聚聚类或轻区域掩膜 (P007 M017 / P009 M020)\"]\n    SR --> SOFT[\"异常门控软化区域一致修正 (禁用硬众数 M022)\"]\n    RET --> SOFT\n    G2L --> CAL[\"正常验证集 Z-Score 校准与非对称融合 M006 (P002)\"]\n    SOFT --> CAL\n    CAL --> OUT[\"像素级缺陷热图与误报抑制结果\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  1. **凸组合去混合边界优势与诚实上限**：JAFAR（Eq. 1）是 $\\hat{F}_{HR} = A \\cdot F_{lr}$ 的**无 Value 投影凸组合**，它零域偏移地保留了 DINOv2 原生检索度量空间，能够利用高分辨率原图边缘把混在粗 Patch 里的裂纹特征与正常背景**去混合分离（de-mix）**；但也正因它是凸组合，如果 `24×24` 粗特征中没有任何 Patch 对某条极细裂纹产生响应，JAFAR 无法“无中生有”，因此**必须通过消融验证而非假设其必涨**。\n  2. **解决 CorrCLIP Table 4 量化死结并避开 MC 漏检陷阱**：JAFAR 以 `0.7M` 参数直接突破 CorrCLIP `42²` 的效率瓶颈；同时我们明确**删除**硬众数投票 `M022`（MC），将 `M020`（SR）改写为**异常分门控软平滑**：仅在低原始异常分的正常晶粒区域内加强一致性，高分疑似微裂纹 Patch 保留独立响应不被周边正常像素拉平。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **两阶段推进策略（严格遵循先单模块、后组合）**：\n    - **阶段 A（零训练、最快验证）**：仅将 `M018`（JAFAR 预训练 DINOv2-S/14 权重）接在现有 AnomalyDINO 特征提取之后、正常特征检索之前。参考图与待测图走完全相同的 `24×24 → 48×48` 上采样流程，固定 Backbone、参考库、评分方式与数据划分。\n    - **阶段 B（有明确收益后再叠加）**：接入异常门控软作用域 `M020`（替换重型 SAM2）及 Day 2 收藏的 `M013` G2L 晶粒原型库 + `M006` Z-Score 校准（必要时叠加 `M007` 双向互惠核验）。\n  - **数据集 / 基准**：`UCF-EL`（或含像素级标注的光伏/工业缺陷数据集）评估细粒度定位；`ELPV` 评估图像级误报与整体 AUROC。\n  - **对照基线与核心消融组**：\n    1. 原始 `AnomalyDINO (24×24)`\n    2. `特征双线性上采样 (48×48)`（验证是否只是插值平滑效果）\n    3. `AnomalyDINO + JAFAR (48×48)`（验证核心去混合收益）\n    4. `直接增大 DINOv2 输入分辨率`（对比精度/显存/耗时性价比）\n    5. `JAFAR + 软化区域约束 M020`（vs 硬 `M022` 众数投票对照组，证实保护细裂纹）\n    6. `JAFAR + 软化区域约束 + M013 G2L + M006`（完整联动 `GrainEnv-AD`）\n  - **关键指标**：`Pixel AUROC`、`AUPRO`、`IoU`、**细裂纹 Recall**、**正常晶粒区域误报率（FPR）**、**全流程显存与推理耗时**（ELPV 验证 `Image AUROC`）。**切勿把特征可视化变锐利直接当作检测性能提升！**\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把 JAFAR 凸组合去混合特性与 CorrCLIP 量化瓶颈及异常门控软约束耦合，直接服务微裂纹检测） | ⭐⭐⭐⭐⭐（免训练，直接复用现有 DINOv2-S/14 权重与 JAFAR 公开 `0.7M` 权重，无需等待 DINOv3 权限） | 低至中（`48²/56²` 仅上采样器前向约 `0.6 GB / 4.0 ms` @ A100，整体显存视检索库大小而定） | 1. 凸组合上限导致极细裂纹未增益 → 严格对比高分输入基线；2. 多晶晶粒高频纹理诱发伪边界 → 仅在验证集调门控并搭配 `M013`/`M006` |\n\n---\n\n### Idea 2：DualSpace-AD（位置感知与去偏双空间光伏异常检索） `[跨日联动 | 模块重构]`\n\n- **来源血统**：主干 `DINOv3` 异常检索 + 今日 `P007`（`M016` 噪声子空间正交投影 + `M017` 双空间聚合思想）+ 历史 `P002`（`M006` 正常验证集 Z-Score 校准）+ 历史 `P003`（`M007` 未归一化双向互惠核验）。\n- **目标痛点与动机**：\n  - 若未来升级到 DINOv3 骨干，虽然特征语义与几何质量提升，但 `P007` 已证实 DINOv3 跨图匹配存在显著**位置偏差**——它可能仅因两个 Patch 坐标相同就误判正常，或反过来导致不同电池片纹理匹配失真。\n  - 然而在光伏电致发光（EL）图像中，**主栅线与细栅线的绝对空间位置本身就是合法结构先验**（错位/断栅属于异常），把位置信息全盘投影剔除反而会削弱位置敏感缺陷的检出率。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"光伏电池片 EL 图像与正常参考库\"] --> D3[\"冻结 DINOv3 编码器 (原始特征 F)\"]\n    N[\"单张高斯噪声图 I_noise\"] --> SVD[\"SVD 位置子空间估计 B = V_top_s (M016, P007)\"]\n    D3 --> RAW[\"位置保留分支 (原始特征 F: 主栅线/结构对齐)\"]\n    D3 --> PRJ[\"正交投影去偏 F̃ = F(I - BB^T) (M016)\"]\n    SVD --> PRJ\n    PRJ --> TEX[\"纹理去偏分支 + 双向互惠核验 M007 (P003)\"]\n    RAW --> CAL[\"正常验证集 Z-Score 校准 M006 (P002)\"]\n    TEX --> CAL\n    CAL --> FUSE[\"非对称门控融合 (保护栅线结构异常与纹理裂纹)\"]\n    FUSE --> OUT[\"双空间异常图与误报归因诊断\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - INSID3 原版是“图内聚类用原特征、跨图匹配用去偏特征”，而在光伏异常检测中进一步演化为**“位置结构异常由原特征负责、随机晶粒纹理匹配由去偏特征负责”**的双证据互补架构；配合 `M007` Pre-Softmax 双向互惠过滤与 `M006` Z-Score 量纲对齐，避免任一空间单独决策造成漏检或误报。\n  - **关键接口守卫**：若后续与 `P008`（JAFAR）联合使用，**必须在原始 `F` 上先跑完 JAFAR（保 RoPE），再从高清特征分支出 `F̃`**。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **前置条件**：取得官方 `DINOv3`（S/B/L）权重权限（`P007` Sec. 3.1 提示 DINOv2 上位置偏差较弱，不建议在 DINOv2 上盲目期望高收益）。\n  - **数据集 / 基准**：`ELPV` 与 `UCF-EL`（单独统计**多晶晶粒误报率**与**栅线/微裂纹两类缺陷召回率**）。\n  - **核心消融组**：\n    1. 原始 `DINOv3` 特征检索\n    2. 全量 `M016` 去偏特征检索（扫描秩 $s$，警惕 Fig. 7 过投影崩塌）\n    3. **强制对照：`等维随机正交投影`**（排除“单纯降维/正则化”带来的假阳性下降）\n    4. **双空间检索（原特征 + 去偏特征 + `M006` 校准，可选 `+M007`）**\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（将 INSID3 位置去偏重构为工业结构/纹理双空间职责解耦） | ⭐⭐⭐☆☆（依赖官方 DINOv3 权重申请及子空间秩 $s$ 重新标定） | 中（SVD 仅需离线单次噪声图前向；双分支检索带来约 2× 近邻查询开销） | 1. 秩 $s$ 过大毁伤语义 → 小范围扫参并设随机投影对照；2. 在 DINOv2 上增益微弱 → 明确限定优先用于 DINOv3 |\n\n---\n\n### Idea 3：JAFAR-DiffDual（轻量高清特征与无-SAM 区域内聚增强的 S3OD 候选纠错） `[跨日联动]`\n\n- **来源血统**：今日 `P008`（`M018` JAFAR `0.7M` 上采样器）+ 今日 `P007`（`M017` 无-SAM 原始特征凝聚聚类）+ **跨日复用 Day 2 `2026-12-26#idea-1 DiffDual-Select`**（`P004` `M010` UnionSeg 连续前景 + `P006` `M013` EASE G2L 外部背景 + `P005` `M012` 成对排序框架 + `P002` `M006` 验证集 Z-Score 校准）。\n- **目标痛点与动机**：\n  - 在 S3OD 候选 Mask 纠错任务中，两个候选 Mask $M_1, M_2$ 的**对称差集 $M_1 \\triangle M_2$** 往往是沿着显著目标轮廓的**细长边界带**。粗粒度 Patch 特征（如 `24×24` 或 `28×28`）在计算这些边界带像素的前景/背景双证据得分时，极易把目标像素与背景像素混在同一个 Patch 里，造成排序信噪比低下。\n  - 同时你的 S3OD 项目偏向轻量/CPU 友好，无法照搬 `Qwen2.5-VL-7B`（`30.59s/图`）或 `SAM2 Hiera-L`。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    C[\"S3OD 缓存候选 Mask (M1, M2, M3)\"] --> DIFF[\"提取对称差集边界带 (M1 Δ M2)\"]\n    I[\"原图与已有 DINO 低清特征\"] --> J[\"轻量 JAFAR M018 (P008, 48x48 或 56x56)\"]\n    J --> FHR[\"高清边界对齐特征 F_HR\"]\n    FHR --> CLS[\"无-SAM 凝聚聚类 M017 (P007) 生成局部一致单元\"]\n    FHR --> BG[\"EASE G2L 背景证据 M013 (P006)\"]\n    I --> FG[\"UnionSeg 连续前景证据 M010 (P004, 125 FPS)\"]\n    DIFF --> SCORE[\"差集内前背景双证据 + 区域内聚打分\"]\n    CLS --> SCORE\n    BG --> SCORE\n    FG --> SCORE\n    SCORE --> CAL[\"M006 校准与 M012 成对排序拒改门控 (P002 / P005)\"]\n    CAL --> OUT[\"纠错后 Top-1 候选或保守拒改保留原选\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 不是另起炉灶重跑分割，而是把 **`M018`（仅 0.7M）精准注入 `DiffDual-Select` 最脆弱的细长差集边界带**，配合 `M017` 无-SAM 聚类在零 MLLM、零 SAM2 的前提下强化区域内部证据一致性，并保留 Day 2 的保守拒改机制防止边界模糊样本被误翻。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **前置依赖**：必须先按 Day 2 计划跑通基础版 `DiffDual-Select`（无 JAFAR）验证双证据确实优于随机改选，再引入本增强项。\n  - **对照消融组**：固定改选率（如 10%），对比 `原始 Pred IoU` / `DiffDual-Select（粗网格/双线性）` / `DiffDual-Select + JAFAR (48²/56²)` / `+ M017 区域内聚聚合`。\n  - **关键指标**：`Top-1`、`Regret`、`MAE`、`MaxF`、`wF` 及 **CPU 端单图增量延迟**（若 CPU 推理 JAFAR 耗时过高，可仅在“高分差集 Top-K 疑似翻盘样本”上按需触发）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐☆（以 0.7M 特征去混合精准化解候选差集边界混叠，延续零大模型路线） | ⭐⭐⭐⭐☆（直接叠加于 Day 2 `DiffDual-Select` 缓存框架，无需 SAM2 或 Qwen） | 低至中（`0.7M` 模块，但 CPU 下全量批跑需实测耗时） | 若基础版 `DiffDual-Select` 尚未稳定获益，叠加高清特征可能放大噪声 → 严格设为 Day 2 MVP 之后的二阶段升级 |\n\n---\n\n## 四、跨日知识库联动记录\n\n| 唤醒的历史资产 | 触发关联维度 | 如何在今日报告中被复用 / 为什么最终放弃 |\n| :--- | :--- | :--- |\n| **`2026-12-26#idea-2`（用户已收藏 `GrainEnv-AD`）** + `P006` `M013`（G2L 背景原型库） | 痛点互补 / 用户重点关注 | **直接升级复用**：在今日首选 **Idea 1（`FineGrainEnv-AD`）** 中引入 `M018` 高清去混合特征与软化区域约束 `M020`，补强 `GrainEnv-AD` 对极细微裂纹边界混叠的分辨力；在 **Idea 3** 中复用 `M013` 提供背景证据。 |\n| `P002` `M006`（正常验证集 Z-Score 校准） | 接口兼容 / 通用基座 | 在全部三个 Idea 中承担异构证据尺度对齐职责（如检索距离 vs G2L 相似度、原空间 vs 去偏空间、前景 vs 背景证据）。 |\n| `P003` `M007`（Pre-Softmax 双向互惠准则） | 痛点互补 / 接口兼容 | 分别作为 Idea 1（可选）与 Idea 2 去偏纹理分支的双向一致性过滤器，补强 `P007` 单向硬 `argmax` 反向近邻的误匹配抑制能力。 |\n| `P004` `M010`（UnionSeg） + `P005` `M012`（SMS 成对排序框架） | 痛点互补 / 轻量路线 | 在 **Idea 3（`JAFAR-DiffDual`）** 中作为零 MLLM 的 S3OD 候选纠错底座，与 `M018` + `M017` 协同解决边界差集混叠。 |\n| `P001`（`M001`–`M003` Dinomaly 训练式重建） | **Anti-Forcing 排除记录** | 今日主题聚焦**免训练/预训练权重直接插拔**的特征增强、去偏与区域约束；强行塞入需 10k–50k iter 训练的解码器会混淆消融归因并增加 GPU 成本，故今日不强拼。 |\n| `P006` `M015`（KDE-AT 双峰自适应阈值） | **Anti-Forcing 排除记录** | 再次严守 Day 2 核实结论：纯正常工业硅片（Poly）相似度呈单峰分布，`KDE-AT` 双峰谷底假设失效，在 Idea 1/2 中必须以 `M006` Z-Score 校准替代。 |\n\n---\n\n## 五、今日知识库增量日志\n\n- **新增论文**：`P007`（INSID3）、`P008`（JAFAR）、`P009`（CorrCLIP） → 已追加至 [index.md](../knowledge-base/index.md)\n- **新增模块**：`M016`–`M022` → 已追加至 [module-bank.md](../knowledge-base/module-bank.md)（累计 `M001`–`M022` 共 22 个可复用模块）\n- **PDF 归档**：三篇均已本地归档至 `pdfs/2026.12.27/`\n- **下一步优先级建议**：\n  1. **最优先（立刻可跑）**：用现有 `DINOv2-S/14` AnomalyDINO 特征与 `JAFAR` 公开预训练权重，先跑 **Idea 1 阶段 A 独立消融**（`24²` 原版 / `48²` 双线性 / `48²` JAFAR / 高分辨率 DINOv2），不叠加区域约束，确认细裂纹 Recall、AUPRO 与误报率的真实变化。\n  2. **次优先**：有明确收益后，叠加你收藏的 `GrainEnv-AD`（`M013` G2L + `M006` Z-Score）及异常门控软作用域 `M020`（严禁使用硬 `M022`）。\n  3. **条件触发**：待取得官方 `DINOv3` 权重权限后，再启动 **Idea 2（`DualSpace-AD`）** 并务必保留等维随机正交投影对照实验。\n"
    },
    {
      "id": "2026-12-26",
      "file": "daily-ideas/2026-12-26.md",
      "date": "2026-12-26",
      "dayIndex": 2,
      "title": "每日计算机论文 Idea 报告 · 2026-12-26（Day 2）",
      "summary": "三篇顶会论文恰好补齐了候选 Mask 纠错所需的**独立前景先验（UnionCut/UnionSeg）× 独立背景先验（EASE）× 成对候选排序（DSS）**完整三角闭环。总体判定为**「强互补 + 深度跨日联动（P002 `M006` 校准与 P003 `M007` Pre-Softmax 互惠）」**；围绕你当前的 **S3OD 三候选缓存（CPU 友好）**与 **Poly 光伏电池片 94.05% AnomalyDINO 基线**，最推荐优先执行 **Idea 1（基于对称差集前背景双证据与冲突弃权门控的 S3OD 候选纠错，首选 `UnionSeg` 125 FPS 替代 `UnionCut` 0.1 FPS）**。",
      "verdict": "`强互补（可直接组合）` + `跨日深度联动（P002 M006 + P003 M007）`——前提是**精准剥离三个重计算/假设陷阱**，切勿直接把整套原版系统硬串起来。",
      "newPapers": [
        "P004",
        "P005",
        "P006"
      ],
      "reusedPapers": [
        "P002",
        "P003"
      ],
      "ideasCount": 3,
      "ideas": [
        {
          "key": "2026-12-26#idea-1",
          "reportDate": "2026-12-26",
          "index": 1,
          "title": "DiffDual-Select — 对称差集前背景双证据与统计校准弃权的 S3OD 候选纠错",
          "badges": [
            "优先验证",
            "今日内组合",
            "跨日联动"
          ],
          "lineage": "主干 `S3OD 官方三候选缓存` + 融入 `P004`（`M010` **UnionSeg** 连续软概率 $U_{\\text{seg}}^s$ 为主，小 dev 集对照 `M009` 连续热图 $H$） + `P006`（`M013` G2L 外部环境库背景证据 + `M014` SR） + `P005`（`M012` 成对锦标赛排序框架与边界接触率 $\\mathrm{BC}$） + **跨日复用 `P002`（`M006` 验证集 Z-Score 分数校准）**",
          "motivation": "S3OD 仅靠自身 Predicted IoU 排错时常把背景残片排到第一；但若引入大模型（DSS `M012` 原版需 30.59s/图、17.90 GB）在 CPU 上根本跑不动，且若直接把整张 Mask 喂给评分器，重合的大片核心区域会淹没真正决定胜负的局部边界差异（如 DSS Table 6 即使有 7B 大模型，CAMO 仍存在 0.086 Oracle 差距）。",
          "mermaid": "flowchart LR\n    C[\"S3OD 三候选缓存 (M1, M2, M3)\"] --> DIFF[\"对称差集提取 (R+ = M2\\M1, R- = M1\\M2)\"]\n    IMG[\"原图 I\"] --> FG[\"UnionSeg 连续前景概率 (P004 / M010, 125 FPS)\"]\n    IMG --> BG[\"EASE 预建库 G2L + SR 背景分 (P006 / M013, M014)\"]\n    FG --> CAL[\"开发集 Z-Score 尺度校准 (跨日 P002 / M006)\"]\n    BG --> CAL\n    DIFF --> PAIR[\"差集定向证据打分 + BC 边界惩罚 (P005 / M012)\"]\n    CAL --> PAIR\n    PAIR --> GATE{\"双证据一致且 |Δ| >= γ ?\"}\n    GATE -->|\"是\"| SWAP[\"采纳成对锦标赛胜者\"]\n    GATE -->|\"否 (矛盾或差距过小)\"| KEEP[\"弃权: 保留 S3OD 原排序\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（差集聚焦 + 正交双证据 + 弃权门控精准切中 DSS Table 6 暴露的选择器瓶颈）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（直接复用 S3OD 缓存 + UnionSeg 权重 + EASE 公开库）"
            },
            {
              "label": "算力/资源需求",
              "value": "**极低**（UnionSeg 125 FPS，仅检索无生成/训练，CPU 友好）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "① 伪装极端场景下前景与背景证据同时误判 → 先在 S3OD 错误子集统计两者一致改选时的准确率曲线；② UnionSeg/EASE 域差异 → 必须做 `M006` 开发集校准。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P004",
            "P005",
            "P006"
          ],
          "referencedModules": [
            "M006",
            "M009",
            "M010",
            "M012",
            "M013",
            "M014"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `S3OD 官方三候选缓存` + 融入 `P004`（`M010` **UnionSeg** 连续软概率 $U_{\\text{seg}}^s$ 为主，小 dev 集对照 `M009` 连续热图 $H$） + `P006`（`M013` G2L 外部环境库背景证据 + `M014` SR） + `P005`（`M012` 成对锦标赛排序框架与边界接触率 $\\mathrm{BC}$） + **跨日复用 `P002`（`M006` 验证集 Z-Score 分数校准）**\n- **目标痛点与动机**：S3OD 仅靠自身 Predicted IoU 排错时常把背景残片排到第一；但若引入大模型（DSS `M012` 原版需 30.59s/图、17.90 GB）在 CPU 上根本跑不动，且若直接把整张 Mask 喂给评分器，重合的大片核心区域会淹没真正决定胜负的局部边界差异（如 DSS Table 6 即使有 7B 大模型，CAMO 仍存在 0.086 Oracle 差距）。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    C[\"S3OD 三候选缓存 (M1, M2, M3)\"] --> DIFF[\"对称差集提取 (R+ = M2\\M1, R- = M1\\M2)\"]\n    IMG[\"原图 I\"] --> FG[\"UnionSeg 连续前景概率 (P004 / M010, 125 FPS)\"]\n    IMG --> BG[\"EASE 预建库 G2L + SR 背景分 (P006 / M013, M014)\"]\n    FG --> CAL[\"开发集 Z-Score 尺度校准 (跨日 P002 / M006)\"]\n    BG --> CAL\n    DIFF --> PAIR[\"差集定向证据打分 + BC 边界惩罚 (P005 / M012)\"]\n    CAL --> PAIR\n    PAIR --> GATE{\"双证据一致且 |Δ| >= γ ?\"}\n    GATE -->|\"是\"| SWAP[\"采纳成对锦标赛胜者\"]\n    GATE -->|\"否 (矛盾或差距过小)\"| KEEP[\"弃权: 保留 S3OD 原排序\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  1. **只评价对称差集 $R_+ = M_2\\setminus M_1$ 与 $R_- = M_1\\setminus M_2$，并用连续概率取代二值 Mask**：\n     - 对 $M_2$ **新增区域 $R_+$**：前景分 $z_{\\text{fg}}(R_+)$ 越高、背景分 $z_{\\text{bg}}(R_+)$ 越低，越支持 $M_2$；\n     - 对 $M_2$ **删除区域 $R_-$**：背景分 $z_{\\text{bg}}(R_-)$ 越高（且 $z_{\\text{fg}}(R_-)$ 越低），越支持 $M_2$；\n     - 彻底消除重合大面积核心区域对打分的稀释。\n  2. **跨日复用 `P002` `M006` 校准异构模型尺度**：UnionSeg（DINO ViT-S/8）与 EASE（DINOv2）的原始概率/余弦分分布差异巨大，直接相加必然被方差大的一方主导；用独立开发集 Z-Score 标准化后再合成可保证双证据真正等权对话。\n  3. **冲突弃权门控保护强基线**：呼应 `P004` Table 2 在 ECSSD 上强候选反被误伤（IoU 81.0→80.2）的教训——当**前景证据与背景证据符号矛盾**或**综合优势 $|\\Delta| < \\gamma$** 时坚决弃权，保留 S3OD 原排序（与 Day 1 Idea 1“不确定时绝不强改”一脉相承）。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据与约束**：复用现有 S3OD 三候选缓存（**不重跑 S3OD、不训练新模型、不跑 SD、不接 MLLM**）；阈值 $\\gamma$ 与权重**仅在 dev 集上按固定改选率（如 10%）选定**，GT 仅做离线评估。\n  - **核心消融组**：\n    1. 基线：原始 S3OD Predicted IoU；\n    2. 仅前景证据：`UnionSeg` 连续概率 vs（小 dev 子集对照）`UnionCut` 连续热图 $H$（Eq. 5）；\n    3. 仅背景证据：`EASE` G2L vs G2L+SR（直接复用作者公开环境图像）；\n    4. 未校准双证据直接相加；\n    5. **`M006` Z-Score 校准双证据**（验证跨日校准贡献）；\n    6. **校准双证据 + 冲突弃权门控**（固定 10% 改选率下对比纯改选）；\n    7. 附加验证：加上 `P005` 边界接触率 $\\mathrm{BC}$ 项是否有额外增益。\n  - **关键指标**：`Top-1 命中率`、`Oracle Regret（距 GT 最优候选差距）`、`MAE`、`MaxF`、`wF`（$F_\\beta^w$）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（差集聚焦 + 正交双证据 + 弃权门控精准切中 DSS Table 6 暴露的选择器瓶颈） | ⭐⭐⭐⭐⭐（直接复用 S3OD 缓存 + UnionSeg 权重 + EASE 公开库） | **极低**（UnionSeg 125 FPS，仅检索无生成/训练，CPU 友好） | ① 伪装极端场景下前景与背景证据同时误判 → 先在 S3OD 错误子集统计两者一致改选时的准确率曲线；② UnionSeg/EASE 域差异 → 必须做 `M006` 开发集校准。 |"
        },
        {
          "key": "2026-12-26#idea-2",
          "reportDate": "2026-12-26",
          "index": 2,
          "title": "GrainEnv-AD — 多晶硅（Poly）正常晶粒环境分层检索（G2L）× 双向互惠 × 图内自检误报压制",
          "badges": [
            "跨日联动",
            "模块重构"
          ],
          "lineage": "主干 `AnomalyDINO`（用户 94.05% Poly 基线 + 现有 DINOv2 特征缓存） + 融入 `P006`（`M013` **G2L 两级环境检索** + `M014` **SR 图内对比原型**） + **跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准，替代在单峰正常硅片上失效的 `M015` KDE-AT）** + **跨日复用 `P003`（`M007` Pre-Softmax 双向互惠检验）**",
          "motivation": "Day 1 Idea 1 已经指出 Poly 电池片误报多源于“罕见但正常的晶粒边缘/交界”；若直接把全量正常库混在一起做单层最近邻检索，风格迥异的硅片批次会互相稀释近邻精度，而直接套用 EASE 原版 `M015` KDE-AT 又会在无缺陷的纯正常硅片（单峰分布）上切出大量假阳性！",
          "mermaid": "flowchart LR\n    Q[\"查询 Poly 晶粒特征缓存\"] --> BASE[\"AnomalyDINO 基线异常分 s_base\"]\n    Q --> G2L[\"G2L 分层正常晶粒检索 (P006 / M013)\"]\n    BANK[\"Poly 正常硅片特征库 (替代 SD 生成)\"] --> G2L\n    G2L --> SUB[\"Top-K 风格匹配晶粒局部子库\"]\n    SUB --> RECI[\"Pre-Softmax 双向互惠检验 (跨日 P003 / M007)\"]\n    SUB --> SR[\"SR 图内正常/可疑对比 (P006 / M014 改造)\"]\n    RECI --> ZCAL[\"正常验证集 Z-Score 校准 (跨日 P002 / M006, 替代 M015 KDE-AT)\"]\n    SR --> ZCAL\n    BASE --> GUARD{\"高分疑似锐利裂纹保护?\"}\n    GUARD -->|\"是 (保护召回)\"| OUT[\"保留原始高分 s_base\"]\n    GUARD -->|\"否 (低/中分晶粒误报候选)\"| GATE[\"非对称环境抑噪校准\"]\n    ZCAL --> GATE\n    GATE --> OUT2[\"输出修正后 Poly 异常图\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（把环境剥离、风格匹配子库与 Day 1 互惠/校准连成自洽系统，且规避 KDE-AT 单峰陷阱）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（复用 Poly 缓存，零训练零扩散模型）"
            },
            {
              "label": "算力/资源需求",
              "value": "**极低**（纯向量检索与矩阵运算）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "SR 在纯正常图上仍可能放大随机纹理涨落 → 通过对比“有/无裂纹保护门控”以及对比等规模随机库，定量验证是否产生净收益。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P003",
            "P006"
          ],
          "referencedModules": [
            "M006",
            "M007",
            "M013",
            "M014",
            "M015"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `AnomalyDINO`（用户 94.05% Poly 基线 + 现有 DINOv2 特征缓存） + 融入 `P006`（`M013` **G2L 两级环境检索** + `M014` **SR 图内对比原型**） + **跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准，替代在单峰正常硅片上失效的 `M015` KDE-AT）** + **跨日复用 `P003`（`M007` Pre-Softmax 双向互惠检验）**\n- **目标痛点与动机**：Day 1 Idea 1 已经指出 Poly 电池片误报多源于“罕见但正常的晶粒边缘/交界”；若直接把全量正常库混在一起做单层最近邻检索，风格迥异的硅片批次会互相稀释近邻精度，而直接套用 EASE 原版 `M015` KDE-AT 又会在无缺陷的纯正常硅片（单峰分布）上切出大量假阳性！\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"查询 Poly 晶粒特征缓存\"] --> BASE[\"AnomalyDINO 基线异常分 s_base\"]\n    Q --> G2L[\"G2L 分层正常晶粒检索 (P006 / M013)\"]\n    BANK[\"Poly 正常硅片特征库 (替代 SD 生成)\"] --> G2L\n    G2L --> SUB[\"Top-K 风格匹配晶粒局部子库\"]\n    SUB --> RECI[\"Pre-Softmax 双向互惠检验 (跨日 P003 / M007)\"]\n    SUB --> SR[\"SR 图内正常/可疑对比 (P006 / M014 改造)\"]\n    RECI --> ZCAL[\"正常验证集 Z-Score 校准 (跨日 P002 / M006, 替代 M015 KDE-AT)\"]\n    SR --> ZCAL\n    BASE --> GUARD{\"高分疑似锐利裂纹保护?\"}\n    GUARD -->|\"是 (保护召回)\"| OUT[\"保留原始高分 s_base\"]\n    GUARD -->|\"否 (低/中分晶粒误报候选)\"| GATE[\"非对称环境抑噪校准\"]\n    ZCAL --> GATE\n    GATE --> OUT2[\"输出修正后 Poly 异常图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  1. **用“风格匹配子库”重构正常记忆库（`M013` 迁移）**：先按整片晶粒纹理全局特征检索 Top-$K$ 最相似正常硅片组成局部子库，再做局部 Patch 双向互惠（`M007`）验证——把不同晶粒批次的“域偏移假异常”挡在检索门外。\n  2. **修正 `M015` KDE-AT 的单峰陷阱**：在纯正常硅片上不存在前背景双峰，强制使用 **`P002` `M006` 正常验证集 Z-Score** 代替 KDE-AT 双峰谷底阈值；且设置**硬性“高分疑似裂纹保护阈”**，绝不直接下调强置信缺陷。\n  3. **严格控制参考量混淆变量**：**强制设置“等规模随机正常参考子库”对照组**，彻底排除“收益仅来自增加了样本/计算量”的假象。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集与缓存**：直接复用现有 Poly DINOv2 特征缓存（零重训）。\n  - **核心消融组**：\n    1. 原版 AnomalyDINO（94.05% 基线）；\n    2. **等规模随机参考子库**（必做控制变量！）；\n    3. `M013` G2L 风格匹配子库（无 SR）；\n    4. G2L + `M014` SR（对比 **原版 `M015` KDE-AT** vs **跨日 `M006` Z-Score**）；\n    5. 完整版：G2L + SR + **`M007` Pre-Softmax 双向互惠** + 高分裂纹保护。\n  - **关键指标**：`AUROC`、`AP`、`FPR@95TPR`、`TPR@5FPR`，并**单独拆解统计“原高分误报正常晶粒的下降幅度”与“真实微裂纹的漏检率（FN）”**。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把环境剥离、风格匹配子库与 Day 1 互惠/校准连成自洽系统，且规避 KDE-AT 单峰陷阱） | ⭐⭐⭐⭐⭐（复用 Poly 缓存，零训练零扩散模型） | **极低**（纯向量检索与矩阵运算） | SR 在纯正常图上仍可能放大随机纹理涨落 → 通过对比“有/无裂纹保护门控”以及对比等规模随机库，定量验证是否产生净收益。 |"
        },
        {
          "key": "2026-12-26#idea-3",
          "reportDate": "2026-12-26",
          "index": 3,
          "title": "ZeroMLLM-DSS — “双证据差集裁判 × 环境锚定部件整合”的极速零样本伪装分割",
          "badges": [
            "面向顶会通用零样本分割",
            "今日内组合",
            "跨日联动"
          ],
          "lineage": "主干 `P005`（DSS FOD：`M011` **PC** + SBG + `M012` 成对锦标赛） + 融入 `P006`（`M013` G2L + `M014` SR **外部环境锚点**） + `P004`（`M010` **UnionSeg** 125 FPS 前景先验） + **跨日复用 `P002`（`M006` 跨分支 Z-Score 校准）**",
          "motivation": "DSS（CVPR 2026）在多实例伪装分割上取得了零样本 SoTA，但存在两大硬伤：**① 推理太慢（41.96s/图，其中 Qwen2.5-VL-7B 占 30.59s / 72.9%，显存 17.90 GB）；② 选择器仍远未触顶（CAMO 上距 Ideal Seg. 差 0.086）**。与此同时，EASE（`P006`）虽无需大模型却缺少多实例候选生成与部件整合机制。",
          "mermaid": "flowchart LR\n    I[\"输入伪装图像 I\"] --> DINO[\"冻结 DINOv2 Patch 特征 + Leiden 聚类\"]\n    I --> EASE[\"EASE G2L 外部环境背景分 (P006 / M013)\"]\n    I --> USEG[\"UnionSeg 软前景概率 (P004 / M010, 125 FPS)\"]\n    DINO --> APC[\"环境锚定部件整合 (P005 M011 + EASE 背景锚点)\"]\n    EASE --> APC\n    APC --> SBG[\"SBG 相似度框去重 + SAM2 多候选池\"]\n    SBG --> TOUR[\"无大模型差集双证据锦标赛 (P005 M012 改造 + P002 M006 校准)\"]\n    USEG --> TOUR\n    EASE --> TOUR\n    TOUR --> O[\"极速多实例伪装分割 Mask (省去 7B MLLM)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（同时击穿 DSS 的“慢+未达上界”与 EASE 的“无多实例候选”，叙事直指 CVPR/ICCV 级零样本分割）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（共享冻结特征 + 现成 SAM2/UnionSeg/EASE 库，完全去掉 7B LLM）"
            },
            {
              "label": "算力/资源需求",
              "value": "**中**（显著低于 DSS 原版 17.90 GB 与 41.96s/图）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "无语言语义时对极隐蔽单物体可能略弱于 7B MLLM → 可设计**置信度级联**：双证据高一致直接输出（>85% 图片秒过），仅低置信冲突图回退大模型。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P004",
            "P005",
            "P006"
          ],
          "referencedModules": [
            "M006",
            "M010",
            "M011",
            "M012",
            "M013",
            "M014"
          ],
          "isCrossDay": true,
          "bodyMarkdown": "- **来源血统**：主干 `P005`（DSS FOD：`M011` **PC** + SBG + `M012` 成对锦标赛） + 融入 `P006`（`M013` G2L + `M014` SR **外部环境锚点**） + `P004`（`M010` **UnionSeg** 125 FPS 前景先验） + **跨日复用 `P002`（`M006` 跨分支 Z-Score 校准）**\n- **目标痛点与动机**：DSS（CVPR 2026）在多实例伪装分割上取得了零样本 SoTA，但存在两大硬伤：**① 推理太慢（41.96s/图，其中 Qwen2.5-VL-7B 占 30.59s / 72.9%，显存 17.90 GB）；② 选择器仍远未触顶（CAMO 上距 Ideal Seg. 差 0.086）**。与此同时，EASE（`P006`）虽无需大模型却缺少多实例候选生成与部件整合机制。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"输入伪装图像 I\"] --> DINO[\"冻结 DINOv2 Patch 特征 + Leiden 聚类\"]\n    I --> EASE[\"EASE G2L 外部环境背景分 (P006 / M013)\"]\n    I --> USEG[\"UnionSeg 软前景概率 (P004 / M010, 125 FPS)\"]\n    DINO --> APC[\"环境锚定部件整合 (P005 M011 + EASE 背景锚点)\"]\n    EASE --> APC\n    APC --> SBG[\"SBG 相似度框去重 + SAM2 多候选池\"]\n    SBG --> TOUR[\"无大模型差集双证据锦标赛 (P005 M012 改造 + P002 M006 校准)\"]\n    USEG --> TOUR\n    EASE --> TOUR\n    TOUR --> O[\"极速多实例伪装分割 Mask (省去 7B MLLM)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - **统一 `M011` PC 与 `M014` SR**：将 DSS 仅靠图内粗糙簇初始化的背景质心 $\\mu_b^{(0)}$，替换为 EASE `M013` 外部环境原型库加权初始化的“干净背景锚点”，从源头阻止伪装背景污染迭代聚类。\n  - **完全剥离 7B MLLM 选择器**：用 `M006` 校准的 `UnionSeg` + `EASE` 对称差集双证据裁判 + 边界接触率 $\\mathrm{BC}$ 驱动 `M012` 成对锦标赛，把 30.59s 的 SMS 耗时压缩至亚秒级，并直接冲击 DSS Table 6 留下的 **0.086 Oracle 选择差距**。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：CAMO-Test（250，Oracle 差距最大）、CHAMELEON（最快验证）、COD10K-Test（含 COD10K³⁺ 多实例子集）。\n  - **对照基线**：DSS（Qwen2.5-VL-7B）、EASE + SAM-ViT-H、VLOS、DSS Ideal Seg. 上界。\n  - **核心消融组**：① 原版 PC vs 环境锚定 PC；② SMS 裁判替换：Qwen2.5-VL-7B vs 仅 `BC`+自相似 vs 仅 UnionSeg vs 仅 EASE vs **`M006` 校准双证据差集裁判**；③ 同步对比单图延迟（s/img）与峰值显存（GB）。\n  - **关键指标**：$S_\\alpha\\uparrow, E_\\phi\\uparrow, F_\\beta^w\\uparrow, \\text{MAE}\\downarrow$、`s/img`、`Peak VRAM (GB)`。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（同时击穿 DSS 的“慢+未达上界”与 EASE 的“无多实例候选”，叙事直指 CVPR/ICCV 级零样本分割） | ⭐⭐⭐⭐☆（共享冻结特征 + 现成 SAM2/UnionSeg/EASE 库，完全去掉 7B LLM） | **中**（显著低于 DSS 原版 17.90 GB 与 41.96s/图） | 无语言语义时对极隐蔽单物体可能略弱于 7B MLLM → 可设计**置信度级联**：双证据高一致直接输出（>85% 图片秒过），仅低置信冲突图回退大模型。 |"
        }
      ],
      "bodyMarkdown": "# 每日计算机论文 Idea 报告 · 2026-12-26（Day 2）\n\n> **今日总览**：三篇顶会论文恰好补齐了候选 Mask 纠错所需的**独立前景先验（UnionCut/UnionSeg）× 独立背景先验（EASE）× 成对候选排序（DSS）**完整三角闭环。总体判定为**「强互补 + 深度跨日联动（P002 `M006` 校准与 P003 `M007` Pre-Softmax 互惠）」**；围绕你当前的 **S3OD 三候选缓存（CPU 友好）**与 **Poly 光伏电池片 94.05% AnomalyDINO 基线**，最推荐优先执行 **Idea 1（基于对称差集前背景双证据与冲突弃权门控的 S3OD 候选纠错，首选 `UnionSeg` 125 FPS 替代 `UnionCut` 0.1 FPS）**。\n\n---\n\n## 一、今日三篇论文速览与模块对比矩阵\n\n| ID | 论文标题 / 简题 | 会议/年份 | 核心领域 | 解决的核心痛点 | 提炼模块 ID | 信息完整度 | 详情笔记 |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n| P004 | UnionCut / UnionSeg：集成前景联合管理 | ICCV 2025 Highlight | 无监督目标发现 / 显著性 | 启发式前景先验脆弱，难判前背景与多目标停止时机 | M009, M010 | Full PDF | [P004 笔记](../knowledge-base/papers/P004_2026-12-26_unioncut.md) |\n| P005 | DSS：发现-分割-选择渐进式零样本伪装分割 | CVPR 2026 | 伪装目标分割 / 零样本 | MLLM-SAM 定位不准、多实例漏检且缺少候选纠错机制 | M011, M012 | Full PDF | [P005 笔记](../knowledge-base/papers/P005_2026-12-26_dss.md) |\n| P006 | EASE：环境感知的无监督伪装目标检测 | CVPR 2025 | 伪装目标检测 / 检索增强 | 伪装目标与背景过于相似，直接内部对比难以分离 | M013, M014, M015 | Full PDF | [P006 笔记](../knowledge-base/papers/P006_2026-12-26_ease.md) |\n\n> **原文核实与纠偏说明**：\n> 1. **UnionCut（`P004`）硬件与耗时已在 PDF Table 6 核实**：Intel 14700KF + NVIDIA RTX 4070Ti Super（Python 3.11.9 / PyTorch 2.3.1 / CUDA 12.1）下，**`UnionCut` 仅 0.1 FPS（约 10 秒/图）**，而蒸馏头 **`UnionSeg` 高达 125 FPS（快 1250 倍）**，且 Table 4 中精确率更高（80.9% vs 70.7%）。\n> 2. **DSS Table 2 引用笔误提醒**：DSS 原文 Table 2 中 `EASE` 在 COD10K 列误复制了 NC4K 的数字（.833/.039/.866/.915）；报告中全部以 **EASE 原文（`P006`）Table 2** 为准（COD10K + SAM-ViT-H: $S_\\alpha$ 0.856 / $E_\\phi$ 0.914 / $F_\\beta^w$ 0.801 / $M$ 0.028；+ HQSAM-ViT-H: .866/.918/.811/.023）。\n> 3. **EASE（`P006`）硬件区分**：PDF 正文明确实验使用 **NVIDIA L20** + FAISS；仓库侧说明（Python 3.8 / Torch 1.11+CUDA 11.3 / 完整 DiffPro 48GB vs 仅检索 12GB）已在 `P006` 笔记中与正文区分标注。\n\n---\n\n## 二、今日三篇组合可行性诊断（Anti-Forcing 评估）\n\n- **总体判定**：`强互补（可直接组合）` + `跨日深度联动（P002 M006 + P003 M007）`——前提是**精准剥离三个重计算/假设陷阱**，切勿直接把整套原版系统硬串起来。\n- **逐对兼容性分析**：\n\n| 论文组合对 | 兼容性评级 | 真互补 / 假拼接说明 | 接口与假设冲突点（必须规避的工程陷阱） |\n| :--- | :--- | :--- | :--- |\n| P004 × P006 | **强互补（可直接组合）** | UnionCut/UnionSeg 从**前景联合侧**回答“像不像前景”，EASE 从**第三方环境库侧**回答“像不像背景”；两套模型视角正交（DINO 图内投票 vs DINOv2 外部检索），相互印证可显著压低误改率。 | ① **0.1 FPS 算力陷阱**：批跑绝不能用原版 UnionCut（ImageNet 需 4 周），须用 **UnionSeg（`M010` 125 FPS）** 或小开发集读取 UnionCut 连续热图 $H$；② **量纲不同**：需跨日复用 `P002` `M006` Z-Score 对齐；③ **DiffPro 48GB 陷阱**：直接使用公开环境库，不重跑 SD 生成。 |\n| P004 × P005 | **局部模块可迁移** | DSS Table 6 暴露出即使 7B 大模型在 CAMO 上仍距 Ideal Seg. 差 **0.086**，且占去 72.9% 耗时（30.59s/图）；用 UnionSeg（`M010`）替代 MLLM 裁判可将选择器加速上千倍。 | 不可把 `M012` 原版 Qwen2.5-VL-7B 搬进 CPU S3OD 纠错流程；只保留成对锦标赛框架 + 边界接触率 $\\mathrm{BC}$ 启发式项。 |\n| P005 × P006 | **强互补 / 数学同构** | **关键发现**：DSS `M011` PC（多步迭代 L2 前背景质心对比）与 EASE `M014` SR（单步余弦前背景原型对比）结构高度对偶！EASE 外部环境库可为 PC 提供干净的背景锚点，DSS 多实例 FOD 又弥补 EASE 反转 mask 不分实例的短板。 | **单峰失效陷阱**：EASE 的 `M015` KDE-AT 依赖前背景双峰假设；若迁入纯正常工业硅片（Poly），必须用 **`P002` `M006` 验证集 Z-Score** 替换 `M015`。 |\n\n---\n\n## 三、核心创新 Idea 提案\n\n> 结合你此前 DAVER 与翻转一致性实验未获稳定收益的经验，**Idea 1 与 Idea 2** 均坚持“先用独立视觉证据证明可靠排序与误报压制，再谈复杂模块”，并全部复用已有缓存、零重训。\n\n### Idea 1（优先验证）：DiffDual-Select — 对称差集前背景双证据与统计校准弃权的 S3OD 候选纠错 `[今日内组合 | 跨日联动]`\n\n- **来源血统**：主干 `S3OD 官方三候选缓存` + 融入 `P004`（`M010` **UnionSeg** 连续软概率 $U_{\\text{seg}}^s$ 为主，小 dev 集对照 `M009` 连续热图 $H$） + `P006`（`M013` G2L 外部环境库背景证据 + `M014` SR） + `P005`（`M012` 成对锦标赛排序框架与边界接触率 $\\mathrm{BC}$） + **跨日复用 `P002`（`M006` 验证集 Z-Score 分数校准）**\n- **目标痛点与动机**：S3OD 仅靠自身 Predicted IoU 排错时常把背景残片排到第一；但若引入大模型（DSS `M012` 原版需 30.59s/图、17.90 GB）在 CPU 上根本跑不动，且若直接把整张 Mask 喂给评分器，重合的大片核心区域会淹没真正决定胜负的局部边界差异（如 DSS Table 6 即使有 7B 大模型，CAMO 仍存在 0.086 Oracle 差距）。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    C[\"S3OD 三候选缓存 (M1, M2, M3)\"] --> DIFF[\"对称差集提取 (R+ = M2\\M1, R- = M1\\M2)\"]\n    IMG[\"原图 I\"] --> FG[\"UnionSeg 连续前景概率 (P004 / M010, 125 FPS)\"]\n    IMG --> BG[\"EASE 预建库 G2L + SR 背景分 (P006 / M013, M014)\"]\n    FG --> CAL[\"开发集 Z-Score 尺度校准 (跨日 P002 / M006)\"]\n    BG --> CAL\n    DIFF --> PAIR[\"差集定向证据打分 + BC 边界惩罚 (P005 / M012)\"]\n    CAL --> PAIR\n    PAIR --> GATE{\"双证据一致且 |Δ| >= γ ?\"}\n    GATE -->|\"是\"| SWAP[\"采纳成对锦标赛胜者\"]\n    GATE -->|\"否 (矛盾或差距过小)\"| KEEP[\"弃权: 保留 S3OD 原排序\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  1. **只评价对称差集 $R_+ = M_2\\setminus M_1$ 与 $R_- = M_1\\setminus M_2$，并用连续概率取代二值 Mask**：\n     - 对 $M_2$ **新增区域 $R_+$**：前景分 $z_{\\text{fg}}(R_+)$ 越高、背景分 $z_{\\text{bg}}(R_+)$ 越低，越支持 $M_2$；\n     - 对 $M_2$ **删除区域 $R_-$**：背景分 $z_{\\text{bg}}(R_-)$ 越高（且 $z_{\\text{fg}}(R_-)$ 越低），越支持 $M_2$；\n     - 彻底消除重合大面积核心区域对打分的稀释。\n  2. **跨日复用 `P002` `M006` 校准异构模型尺度**：UnionSeg（DINO ViT-S/8）与 EASE（DINOv2）的原始概率/余弦分分布差异巨大，直接相加必然被方差大的一方主导；用独立开发集 Z-Score 标准化后再合成可保证双证据真正等权对话。\n  3. **冲突弃权门控保护强基线**：呼应 `P004` Table 2 在 ECSSD 上强候选反被误伤（IoU 81.0→80.2）的教训——当**前景证据与背景证据符号矛盾**或**综合优势 $|\\Delta| < \\gamma$** 时坚决弃权，保留 S3OD 原排序（与 Day 1 Idea 1“不确定时绝不强改”一脉相承）。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据与约束**：复用现有 S3OD 三候选缓存（**不重跑 S3OD、不训练新模型、不跑 SD、不接 MLLM**）；阈值 $\\gamma$ 与权重**仅在 dev 集上按固定改选率（如 10%）选定**，GT 仅做离线评估。\n  - **核心消融组**：\n    1. 基线：原始 S3OD Predicted IoU；\n    2. 仅前景证据：`UnionSeg` 连续概率 vs（小 dev 子集对照）`UnionCut` 连续热图 $H$（Eq. 5）；\n    3. 仅背景证据：`EASE` G2L vs G2L+SR（直接复用作者公开环境图像）；\n    4. 未校准双证据直接相加；\n    5. **`M006` Z-Score 校准双证据**（验证跨日校准贡献）；\n    6. **校准双证据 + 冲突弃权门控**（固定 10% 改选率下对比纯改选）；\n    7. 附加验证：加上 `P005` 边界接触率 $\\mathrm{BC}$ 项是否有额外增益。\n  - **关键指标**：`Top-1 命中率`、`Oracle Regret（距 GT 最优候选差距）`、`MAE`、`MaxF`、`wF`（$F_\\beta^w$）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（差集聚焦 + 正交双证据 + 弃权门控精准切中 DSS Table 6 暴露的选择器瓶颈） | ⭐⭐⭐⭐⭐（直接复用 S3OD 缓存 + UnionSeg 权重 + EASE 公开库） | **极低**（UnionSeg 125 FPS，仅检索无生成/训练，CPU 友好） | ① 伪装极端场景下前景与背景证据同时误判 → 先在 S3OD 错误子集统计两者一致改选时的准确率曲线；② UnionSeg/EASE 域差异 → 必须做 `M006` 开发集校准。 |\n\n---\n\n### Idea 2：GrainEnv-AD — 多晶硅（Poly）正常晶粒环境分层检索（G2L）× 双向互惠 × 图内自检误报压制 `[跨日联动 | 模块重构]`\n\n- **来源血统**：主干 `AnomalyDINO`（用户 94.05% Poly 基线 + 现有 DINOv2 特征缓存） + 融入 `P006`（`M013` **G2L 两级环境检索** + `M014` **SR 图内对比原型**） + **跨日复用 `P002`（`M006` 正常验证集 Z-Score 校准，替代在单峰正常硅片上失效的 `M015` KDE-AT）** + **跨日复用 `P003`（`M007` Pre-Softmax 双向互惠检验）**\n- **目标痛点与动机**：Day 1 Idea 1 已经指出 Poly 电池片误报多源于“罕见但正常的晶粒边缘/交界”；若直接把全量正常库混在一起做单层最近邻检索，风格迥异的硅片批次会互相稀释近邻精度，而直接套用 EASE 原版 `M015` KDE-AT 又会在无缺陷的纯正常硅片（单峰分布）上切出大量假阳性！\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"查询 Poly 晶粒特征缓存\"] --> BASE[\"AnomalyDINO 基线异常分 s_base\"]\n    Q --> G2L[\"G2L 分层正常晶粒检索 (P006 / M013)\"]\n    BANK[\"Poly 正常硅片特征库 (替代 SD 生成)\"] --> G2L\n    G2L --> SUB[\"Top-K 风格匹配晶粒局部子库\"]\n    SUB --> RECI[\"Pre-Softmax 双向互惠检验 (跨日 P003 / M007)\"]\n    SUB --> SR[\"SR 图内正常/可疑对比 (P006 / M014 改造)\"]\n    RECI --> ZCAL[\"正常验证集 Z-Score 校准 (跨日 P002 / M006, 替代 M015 KDE-AT)\"]\n    SR --> ZCAL\n    BASE --> GUARD{\"高分疑似锐利裂纹保护?\"}\n    GUARD -->|\"是 (保护召回)\"| OUT[\"保留原始高分 s_base\"]\n    GUARD -->|\"否 (低/中分晶粒误报候选)\"| GATE[\"非对称环境抑噪校准\"]\n    ZCAL --> GATE\n    GATE --> OUT2[\"输出修正后 Poly 异常图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  1. **用“风格匹配子库”重构正常记忆库（`M013` 迁移）**：先按整片晶粒纹理全局特征检索 Top-$K$ 最相似正常硅片组成局部子库，再做局部 Patch 双向互惠（`M007`）验证——把不同晶粒批次的“域偏移假异常”挡在检索门外。\n  2. **修正 `M015` KDE-AT 的单峰陷阱**：在纯正常硅片上不存在前背景双峰，强制使用 **`P002` `M006` 正常验证集 Z-Score** 代替 KDE-AT 双峰谷底阈值；且设置**硬性“高分疑似裂纹保护阈”**，绝不直接下调强置信缺陷。\n  3. **严格控制参考量混淆变量**：**强制设置“等规模随机正常参考子库”对照组**，彻底排除“收益仅来自增加了样本/计算量”的假象。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集与缓存**：直接复用现有 Poly DINOv2 特征缓存（零重训）。\n  - **核心消融组**：\n    1. 原版 AnomalyDINO（94.05% 基线）；\n    2. **等规模随机参考子库**（必做控制变量！）；\n    3. `M013` G2L 风格匹配子库（无 SR）；\n    4. G2L + `M014` SR（对比 **原版 `M015` KDE-AT** vs **跨日 `M006` Z-Score**）；\n    5. 完整版：G2L + SR + **`M007` Pre-Softmax 双向互惠** + 高分裂纹保护。\n  - **关键指标**：`AUROC`、`AP`、`FPR@95TPR`、`TPR@5FPR`，并**单独拆解统计“原高分误报正常晶粒的下降幅度”与“真实微裂纹的漏检率（FN）”**。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（把环境剥离、风格匹配子库与 Day 1 互惠/校准连成自洽系统，且规避 KDE-AT 单峰陷阱） | ⭐⭐⭐⭐⭐（复用 Poly 缓存，零训练零扩散模型） | **极低**（纯向量检索与矩阵运算） | SR 在纯正常图上仍可能放大随机纹理涨落 → 通过对比“有/无裂纹保护门控”以及对比等规模随机库，定量验证是否产生净收益。 |\n\n---\n\n### Idea 3（面向顶会通用零样本分割）：ZeroMLLM-DSS — “双证据差集裁判 × 环境锚定部件整合”的极速零样本伪装分割 `[今日内组合 | 跨日联动]`\n\n- **来源血统**：主干 `P005`（DSS FOD：`M011` **PC** + SBG + `M012` 成对锦标赛） + 融入 `P006`（`M013` G2L + `M014` SR **外部环境锚点**） + `P004`（`M010` **UnionSeg** 125 FPS 前景先验） + **跨日复用 `P002`（`M006` 跨分支 Z-Score 校准）**\n- **目标痛点与动机**：DSS（CVPR 2026）在多实例伪装分割上取得了零样本 SoTA，但存在两大硬伤：**① 推理太慢（41.96s/图，其中 Qwen2.5-VL-7B 占 30.59s / 72.9%，显存 17.90 GB）；② 选择器仍远未触顶（CAMO 上距 Ideal Seg. 差 0.086）**。与此同时，EASE（`P006`）虽无需大模型却缺少多实例候选生成与部件整合机制。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    I[\"输入伪装图像 I\"] --> DINO[\"冻结 DINOv2 Patch 特征 + Leiden 聚类\"]\n    I --> EASE[\"EASE G2L 外部环境背景分 (P006 / M013)\"]\n    I --> USEG[\"UnionSeg 软前景概率 (P004 / M010, 125 FPS)\"]\n    DINO --> APC[\"环境锚定部件整合 (P005 M011 + EASE 背景锚点)\"]\n    EASE --> APC\n    APC --> SBG[\"SBG 相似度框去重 + SAM2 多候选池\"]\n    SBG --> TOUR[\"无大模型差集双证据锦标赛 (P005 M012 改造 + P002 M006 校准)\"]\n    USEG --> TOUR\n    EASE --> TOUR\n    TOUR --> O[\"极速多实例伪装分割 Mask (省去 7B MLLM)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - **统一 `M011` PC 与 `M014` SR**：将 DSS 仅靠图内粗糙簇初始化的背景质心 $\\mu_b^{(0)}$，替换为 EASE `M013` 外部环境原型库加权初始化的“干净背景锚点”，从源头阻止伪装背景污染迭代聚类。\n  - **完全剥离 7B MLLM 选择器**：用 `M006` 校准的 `UnionSeg` + `EASE` 对称差集双证据裁判 + 边界接触率 $\\mathrm{BC}$ 驱动 `M012` 成对锦标赛，把 30.59s 的 SMS 耗时压缩至亚秒级，并直接冲击 DSS Table 6 留下的 **0.086 Oracle 选择差距**。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：CAMO-Test（250，Oracle 差距最大）、CHAMELEON（最快验证）、COD10K-Test（含 COD10K³⁺ 多实例子集）。\n  - **对照基线**：DSS（Qwen2.5-VL-7B）、EASE + SAM-ViT-H、VLOS、DSS Ideal Seg. 上界。\n  - **核心消融组**：① 原版 PC vs 环境锚定 PC；② SMS 裁判替换：Qwen2.5-VL-7B vs 仅 `BC`+自相似 vs 仅 UnionSeg vs 仅 EASE vs **`M006` 校准双证据差集裁判**；③ 同步对比单图延迟（s/img）与峰值显存（GB）。\n  - **关键指标**：$S_\\alpha\\uparrow, E_\\phi\\uparrow, F_\\beta^w\\uparrow, \\text{MAE}\\downarrow$、`s/img`、`Peak VRAM (GB)`。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（同时击穿 DSS 的“慢+未达上界”与 EASE 的“无多实例候选”，叙事直指 CVPR/ICCV 级零样本分割） | ⭐⭐⭐⭐☆（共享冻结特征 + 现成 SAM2/UnionSeg/EASE 库，完全去掉 7B LLM） | **中**（显著低于 DSS 原版 17.90 GB 与 41.96s/图） | 无语言语义时对极隐蔽单物体可能略弱于 7B MLLM → 可设计**置信度级联**：双证据高一致直接输出（>85% 图片秒过），仅低置信冲突图回退大模型。 |\n\n---\n\n## 四、跨日知识库联动记录\n\n| 唤醒的历史资产 | 触发关联维度 | 如何在今日报告中被复用 / 为什么最终放弃（Anti-Forcing） |\n| :--- | :--- | :--- |\n| **P002（LogSAD）· `M006`** 验证集 Z-Score 校准 | 接口兼容 / 痛点互补 | **核心复用（Idea 1 / 2 / 3 全部接入）**：① 对齐 UnionSeg（DINO ViT-S/8）与 EASE（DINOv2）异构分布；② 在纯正常 Poly 硅片上**替代**失效的 `M015` KDE-AT 双峰谷底阈值。 |\n| **P003（ZeroCo）· `M007`** Pre-Softmax 双向互惠 | 痛点互补 / 机制迁移 | **核心复用（Idea 2）**：与 EASE `M013` G2L 风格匹配正常晶粒子库联动，在未归一化相似度空间检验双向互惠，进一步区分罕见正常晶粒与微裂纹。 |\n| Day 1 Idea 1“冲突/低置信弃权门控”设计 | 底层思想延续 | **直接继承至 Idea 1**：双证据矛盾或差距低于 $\\gamma$ 时保留 S3OD 原排序，避免重演 UnionCut 在强基线（ECSSD）上的轻微掉点。 |\n| **P001（Dinomaly）· `M001`–`M003`** | 主动排除 | **暂不强拼**：Dinomaly 需要 10k–50k 步训练解码器，违背今日“零训练、CPU 友好、快速验证证据可靠性”的目标；待 Idea 2 验证背景原型检索后，再视需要对比重建证据。 |\n| **P002（LogSAD）· `M004` MoT / `M005` 开放词表匈牙利匹配** | 主动排除 | **暂不强拼**：需 GPT-4V + SAM + OpenCLIP 开放词表，不适合无日常语义的 Poly 纹理与轻量 CPU 管线。 |\n\n---\n\n## 五、今日知识库增量日志\n\n- **新增论文**：`P004`（UnionCut/UnionSeg）、`P005`（DSS）、`P006`（EASE） → 已追加至 [index.md](../knowledge-base/index.md)\n- **新增模块**：`M009`–`M015`（共 7 个高复用模块） → 已按分类追加至 [module-bank.md](../knowledge-base/module-bank.md)\n- **下一步实操建议（按投入产出比排序）**：\n  1. **第一优先级（S3OD 缓存立即可跑）**：直接下载 `UnionSeg` 已训练权重（125 FPS）与 `EASE` 公开预提取环境图，在 S3OD 三候选缓存上按 **Idea 1** 跑出固定 10% 改选率下的 6 组消融曲线（尤其对比 `M006` 校准前后的差别）。\n  2. **第二优先级（Poly 缓存零训练对照）**：按 **Idea 2** 跑 `G2L 风格匹配子库` vs **等规模随机子库**，并对比 `M015` KDE-AT vs `M006` Z-Score 在纯正常硅片上的误报表现。\n  3. **长线顶会选题储备**：若 Idea 1 的差集双证据选择器在通用数据集显著逼近 Oracle 上界，可顺势扩展为 **Idea 3（ZeroMLLM-DSS）**，配合低置信级联直接对标 CVPR 2026 的 DSS。\n"
    },
    {
      "id": "2026-12-25",
      "file": "daily-ideas/2026-12-25.md",
      "date": "2026-12-25",
      "dayIndex": 1,
      "title": "每日计算机论文 Idea 报告 · 2026-12-25（Day 1）",
      "summary": "三篇 CVPR 2025 论文恰好覆盖了异常检测证据链的三个互补层面——**特征重建（Dinomaly）× 多粒度区域匹配与分数校准（LogSAD）× 跨视角双向互惠匹配（ZeroCo）**。总体判定为**「局部模块可迁移 + P001×P002 强互补」**；针对你当前的 **多晶硅电池片（Poly）94.05% AnomalyDINO 基线**，最推荐优先执行 **Idea 1（零训练 Pre-Softmax 双向互惠与可靠性门控校准）**，同时明确修正了两个易踩坑的技术细节（ZeroCo Table 7 证明必须在 **pre-softmax** 空间做双向互惠；LogSAD Eq. 5 的 `max` 是 OR 门，只能放大告警、不能抑制假阳性）。",
      "verdict": "`局部模块可迁移 + P001×P002 强互补`（**严禁直接把完整 CroCo-v2 或 SAM+GPT-4V 硬塞进 Poly 检测管线**）",
      "newPapers": [
        "P001",
        "P002",
        "P003"
      ],
      "reusedPapers": [],
      "ideasCount": 3,
      "ideas": [
        {
          "key": "2026-12-25#idea-1",
          "reportDate": "2026-12-25",
          "index": 1,
          "title": "ReciCal-AD — Pre-Softmax 双向互惠约束与区域结构门控校准的 AnomalyDINO",
          "badges": [
            "优先验证",
            "今日内组合",
            "模块重构"
          ],
          "lineage": "主干 `AnomalyDINO`（用户 94.05% Poly 基线） + 迁移 `P003`（`M007` **Pre-Softmax 双向互惠**核心准则） + 改造 `P002`（`M005` 区域级结构一致性的无监督邻域替代 + `M006` 正常验证集 Z-score 校准）",
          "motivation": "多晶硅片（Poly）中的正常晶粒纹理高度随机，单一 Patch 的余弦最近邻检索（AnomalyDINO）容易把“少见但正常的晶粒边缘/交界”误判为裂纹（假阳性）。直接照搬完整 CroCo-v2 又会受限于“跨片几何不成立”，直接套用 LogSAD Eq. 5 的 `max` 融合更会放大假阳性而非抑制它们。",
          "mermaid": "flowchart LR\n    Q[\"查询 Poly 图像 Patch 特征缓存\"] --> S[\"未归一化 Pre-Softmax 相似度矩阵 (Q vs Normal Bank)\"]\n    S --> R[\"双向互惠检验 (M007 思想迁移, 非 Softmax)\"]\n    Q --> G[\"局部邻域/超像素结构一致性 (无监督替代 M005)\"]\n    R --> C[\"验证集 Z-Score 校准 (M006 改造)\"]\n    G --> C\n    S --> B[\"AnomalyDINO 原始检索分 s_base\"]\n    C --> M[\"可靠性门控非对称抑噪融合 (替代 LogSAD max 门)\"]\n    B --> M\n    M --> O[\"输出修正异常图 (抑制晶粒误报, 保留微裂纹)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（精准修正 ZeroCo/LogSAD 融合假设，直击高方差纹理误报痛点）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐⭐（纯特征缓存后处理，无需训练新网络）"
            },
            {
              "label": "算力/资源需求",
              "value": "**极低**（CPU/单卡 T4 即可快速迭代）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "跨不同电池片的 Patch 双向匹配可能仍受晶粒随机性干扰 → 先做匹配可视化体检，若不成立则立即切换至局部邻域/重建分支（Idea 2）。"
            }
          ],
          "referencedPapers": [
            "P002",
            "P003"
          ],
          "referencedModules": [
            "M005",
            "M006",
            "M007"
          ],
          "isCrossDay": false,
          "bodyMarkdown": "- **来源血统**：主干 `AnomalyDINO`（用户 94.05% Poly 基线） + 迁移 `P003`（`M007` **Pre-Softmax 双向互惠**核心准则） + 改造 `P002`（`M005` 区域级结构一致性的无监督邻域替代 + `M006` 正常验证集 Z-score 校准）\n- **目标痛点与动机**：多晶硅片（Poly）中的正常晶粒纹理高度随机，单一 Patch 的余弦最近邻检索（AnomalyDINO）容易把“少见但正常的晶粒边缘/交界”误判为裂纹（假阳性）。直接照搬完整 CroCo-v2 又会受限于“跨片几何不成立”，直接套用 LogSAD Eq. 5 的 `max` 融合更会放大假阳性而非抑制它们。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"查询 Poly 图像 Patch 特征缓存\"] --> S[\"未归一化 Pre-Softmax 相似度矩阵 (Q vs Normal Bank)\"]\n    S --> R[\"双向互惠检验 (M007 思想迁移, 非 Softmax)\"]\n    Q --> G[\"局部邻域/超像素结构一致性 (无监督替代 M005)\"]\n    R --> C[\"验证集 Z-Score 校准 (M006 改造)\"]\n    G --> C\n    S --> B[\"AnomalyDINO 原始检索分 s_base\"]\n    C --> M[\"可靠性门控非对称抑噪融合 (替代 LogSAD max 门)\"]\n    B --> M\n    M --> O[\"输出修正异常图 (抑制晶粒误报, 保留微裂纹)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  1. **落实 ZeroCo Table 7 关键发现**：双向互惠约束**必须在未归一化（pre-softmax / pre-L2-normed）的相似度空间执行**。原文 Table 7 证实 Softmax/L2-Norm 虽利于单向检索，但开启双向互惠后反而掉点（10.24 → 10.45 / 10.34）。\n  2. **把 LogSAD 的 `max` OR-门改写为“双条件非对称可靠性门控”**：仅当查询 Patch 同时满足“**高双向互惠得分**（正常库原型也反向认可它）”且“**邻域结构连续性符合正常晶粒形态**”时，才对原 AnomalyDINO 分数施以温和下调；一旦邻域出现锐利不连续（疑似真实微裂纹）或互惠崩塌，**保持原分绝不压制**，规避“压假阳性时顺手抹掉细裂纹”的致命风险。\n  3. **零训练且直接复用现有缓存**：无需接入完整 CroCo-v2、SAM 或 GPT-4V，直接基于已有 Poly DINOv2 特征缓存即可完成全套原型验证。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **前置体检（必做）**：抽取 Poly 开发集中的“高分正常晶粒误报”与“低contrast 微裂纹”各 20 例，可视化正向/反向最近邻匹配热图与互惠分分布，**先确认特征空间双向匹配是否真能区分晶粒与裂纹**。\n  - **对照消融组（参数仅在正常开发集选定）**：\n    1. 原版 AnomalyDINO（94.05% 基线）；\n    2. 单向邻域结构约束；\n    3. **Softmax 后**双向互惠（反面验证 ZeroCo Table 7 结论是否迁移至 AD 场景）；\n    4. **Pre-Softmax** 双向互惠；\n    5. LogSAD 等权 / `max` 融合 vs 本文**可靠性门控校准融合**。\n  - **评估指标**：Image/Pixel `AUROC`、`AP`、`FPR@95TPR`、`TPR@5FPR`（重点盯高召回工作点下的误报压制率）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（精准修正 ZeroCo/LogSAD 融合假设，直击高方差纹理误报痛点） | ⭐⭐⭐⭐⭐（纯特征缓存后处理，无需训练新网络） | **极低**（CPU/单卡 T4 即可快速迭代） | 跨不同电池片的 Patch 双向匹配可能仍受晶粒随机性干扰 → 先做匹配可视化体检，若不成立则立即切换至局部邻域/重建分支（Idea 2）。 |"
        },
        {
          "key": "2026-12-25#idea-2",
          "reportDate": "2026-12-25",
          "index": 2,
          "title": "DualEvi-AD — 检索引导硬样本挖掘的轻量双证据共裁异常检测",
          "badges": [
            "今日内组合",
            "模块重构"
          ],
          "lineage": "共享冻结 DINOv2-R 特征 + `AnomalyDINO` 检索分支 + 借鉴 `P001`（`M001` Noisy Bottleneck + `M002` 轻量 2–4 层 Linear Attention 解码器 + `M003` Loose Loss） + `P002`（`M006` 正常验证集 Z-score 校准）",
          "motivation": "检索（AnomalyDINO）和重建（Dinomaly）是两种机制迥异的异常证据——前者怕“罕见但正常的晶粒不在记忆库里”，后者怕“训练过泛化把缺陷也顺带重建出来”。如果简单训一个 Dinomaly 解码器再做等权相加，不仅可能出现 Dinomaly Table 3 警告过的“无噪声宽松重建反而掉点”，也无法明确归因到底是漏检还是误报。",
          "mermaid": "flowchart LR\n    X[\"冻结 DINOv2-R 中间层特征\"] --> NB[\"Noisy MLP Bottleneck (P001 / M001)\"]\n    X --> RET[\"AnomalyDINO 检索分支 (冻结正常库)\"]\n    NB --> LA[\"轻量 2-4 层 Linear Attn 解码器 (P001 / M002)\"]\n    RET --> HM[\"检索引导硬样本权重 (罕见正常样本加权)\"]\n    HM --> LL[\"加权 Loose Cosine Loss (P001 / M003 改写)\"]\n    LA --> LL\n    RET --> CAL[\"二维验证集 Z-Score 校准面 (P002 / M006)\"]\n    LA --> CAL\n    CAL --> O[\"双证据四象限共裁 (独立监测 FN 与 FP)\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐☆（将检索分布先验注入重建损失，且严格规避无 NB 掉点陷阱）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐⭐☆（共享冻结 DINOv2-R 特征，只需训练轻量解码头）"
            },
            {
              "label": "算力/资源需求",
              "value": "**中**（需正常样本训练，显著轻于完整 Dinomaly 10k–50k 步）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "重建头可能把细微裂纹平滑/恢复导致漏检 → 强制保留高 Dropout（0.2–0.4）并单独绘制微裂纹 FN-FP 曲线。"
            }
          ],
          "referencedPapers": [
            "P001",
            "P002"
          ],
          "referencedModules": [
            "M001",
            "M002",
            "M003",
            "M006"
          ],
          "isCrossDay": false,
          "bodyMarkdown": "- **来源血统**：共享冻结 DINOv2-R 特征 + `AnomalyDINO` 检索分支 + 借鉴 `P001`（`M001` Noisy Bottleneck + `M002` 轻量 2–4 层 Linear Attention 解码器 + `M003` Loose Loss） + `P002`（`M006` 正常验证集 Z-score 校准）\n- **目标痛点与动机**：检索（AnomalyDINO）和重建（Dinomaly）是两种机制迥异的异常证据——前者怕“罕见但正常的晶粒不在记忆库里”，后者怕“训练过泛化把缺陷也顺带重建出来”。如果简单训一个 Dinomaly 解码器再做等权相加，不仅可能出现 Dinomaly Table 3 警告过的“无噪声宽松重建反而掉点”，也无法明确归因到底是漏检还是误报。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    X[\"冻结 DINOv2-R 中间层特征\"] --> NB[\"Noisy MLP Bottleneck (P001 / M001)\"]\n    X --> RET[\"AnomalyDINO 检索分支 (冻结正常库)\"]\n    NB --> LA[\"轻量 2-4 层 Linear Attn 解码器 (P001 / M002)\"]\n    RET --> HM[\"检索引导硬样本权重 (罕见正常样本加权)\"]\n    HM --> LL[\"加权 Loose Cosine Loss (P001 / M003 改写)\"]\n    LA --> LL\n    RET --> CAL[\"二维验证集 Z-Score 校准面 (P002 / M006)\"]\n    LA --> CAL\n    CAL --> O[\"双证据四象限共裁 (独立监测 FN 与 FP)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - **Retrieval-Guided Hard-Mining Loose Loss**：把 AnomalyDINO 在正常训练集内部留一法（LOO）计算的检索距离，转化为训练重建解码器时的**样本/位置难度权重**——让解码器重点学会恢复“正常记忆库里稀疏但合法的晶粒分布”，降低假阳性；同时**严格保留 `M001` Noisy Bottleneck**（依据 Dinomaly Table 3 教训：无 NB 时 LC 单独使用反而掉点！），防止微裂纹被恒等恢复。\n  - 推理期输出二维诊断平面 `(Z_retrieval, Z_recon)`：高检索+低重建大概率为罕见正常晶粒（FP 候选），低检索+高重建需警惕全局上下文异常，双高为高置信真实缺陷。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：Poly 数据集（复用现有特征缓存）；可同步在 Real-IAD / VisA 验证通用性。\n  - **核心消融组**：① 仅 AnomalyDINO；② 仅轻量 Dinomaly 重建头（含 NB vs 去掉 NB 对照）；③ 静态等权融合；④ 检索引导硬挖掘 + Z-score 二维校准共裁。\n  - **评估指标**：除了 AUROC / AP 外，**强制单独拆解漏检率（FN）与误报率（FP）**，并专门抽样检查“微裂纹区域的重建误差是否显著低于检索误差”（监控过度重建风险）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（将检索分布先验注入重建损失，且严格规避无 NB 掉点陷阱） | ⭐⭐⭐⭐☆（共享冻结 DINOv2-R 特征，只需训练轻量解码头） | **中**（需正常样本训练，显著轻于完整 Dinomaly 10k–50k 步） | 重建头可能把细微裂纹平滑/恢复导致漏检 → 强制保留高 Dropout（0.2–0.4）并单独绘制微裂纹 FN-FP 曲线。 |"
        },
        {
          "key": "2026-12-25#idea-3",
          "reportDate": "2026-12-25",
          "index": 3,
          "title": "CrossRecon-AD — “跨图聚焦对齐 × 图内失焦恢复”的双注意力异常检测",
          "badges": [
            "面向顶会通用 UAD 痛点",
            "今日内组合"
          ],
          "lineage": "`P003`（`M007` 冻结 CroCo-v2 Pre-Softmax 双向交叉注意力代价体） + `P001`（`M001` Noisy Bottleneck + `M002` Unfocused Linear Attention） + `P002`（`M006` 正常验证集 Z-score 校准）",
          "motivation": "Dinomaly 在单类别/常规基准已近饱和（MVTec-AD 99.6%、VisA 98.7%），但在多视角工业基准 **Real-IAD** 上统一多类别 MUAD 仅为 **89.3%**（比单类别 92.0% 低 2.7 个点）。根本原因在于纯单图重建未建模跨视角几何对齐。",
          "mermaid": "flowchart LR\n    QT[\"查询图 I_t\"] --> ZC[\"冻结 CroCo-v2 双向交叉注意力 (P003 / M007)\"]\n    RF[\"粗检索 Top-1 正常原型图 I_s\"] --> ZC\n    ZC --> CM[\"互惠对应崩塌图 (几何异常证据 s_geo)\"]\n    ZC --> WR[\"对齐后残差 / 特征对齐\"]\n    QT --> DNB[\"Noisy Bottleneck (P001 / M001)\"]\n    WR --> DNB\n    DNB --> DLA[\"Unfocused Linear Attention (P001 / M002)\"]\n    DLA --> RC[\"对齐条件重建误差 (s_rec)\"]\n    CM --> CAL[\"验证集 Z-Score 校准融合 (P002 / M006)\"]\n    RC --> CAL\n    CAL --> O[\"多视角统一异常图\"]",
          "scores": [
            {
              "label": "创新性",
              "value": "⭐⭐⭐⭐⭐（“聚焦对齐 × 失焦恢复”对偶叙事极强，具备 CVPR/ICCV/NeurIPS 级创新故事）"
            },
            {
              "label": "工程可行性",
              "value": "⭐⭐⭐☆☆（需串联两套冻结 ViT-L/B 骨干并做原型粗筛）"
            },
            {
              "label": "算力/资源需求",
              "value": "**中高**（CroCo-v2 双向单对约 100.5 ms / 1.61 GB，需 Top-1 粗筛控成本）"
            },
            {
              "label": "主要风险与缓解方案",
              "value": "视角遮挡/剧烈反光可能导致伪崩塌 → 用正常验证集标定各视角互惠置信度下界并仅在同源刚性物体启用。"
            }
          ],
          "referencedPapers": [
            "P001",
            "P002",
            "P003"
          ],
          "referencedModules": [
            "M001",
            "M002",
            "M006",
            "M007"
          ],
          "isCrossDay": false,
          "bodyMarkdown": "- **来源血统**：`P003`（`M007` 冻结 CroCo-v2 Pre-Softmax 双向交叉注意力代价体） + `P001`（`M001` Noisy Bottleneck + `M002` Unfocused Linear Attention） + `P002`（`M006` 正常验证集 Z-score 校准）\n- **目标痛点与动机**：Dinomaly 在单类别/常规基准已近饱和（MVTec-AD 99.6%、VisA 98.7%），但在多视角工业基准 **Real-IAD** 上统一多类别 MUAD 仅为 **89.3%**（比单类别 92.0% 低 2.7 个点）。根本原因在于纯单图重建未建模跨视角几何对齐。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    QT[\"查询图 I_t\"] --> ZC[\"冻结 CroCo-v2 双向交叉注意力 (P003 / M007)\"]\n    RF[\"粗检索 Top-1 正常原型图 I_s\"] --> ZC\n    ZC --> CM[\"互惠对应崩塌图 (几何异常证据 s_geo)\"]\n    ZC --> WR[\"对齐后残差 / 特征对齐\"]\n    QT --> DNB[\"Noisy Bottleneck (P001 / M001)\"]\n    WR --> DNB\n    DNB --> DLA[\"Unfocused Linear Attention (P001 / M002)\"]\n    DLA --> RC[\"对齐条件重建误差 (s_rec)\"]\n    CM --> CAL[\"验证集 Z-Score 校准融合 (P002 / M006)\"]\n    RC --> CAL\n    CAL --> O[\"多视角统一异常图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 建立了**“跨图极度聚焦（Sharp Cross-Attention） × 图内刻意失焦（Unfocused Linear Attention）”**的对称设计：先用 ZeroCo 消除刚性物体的视角/位姿差异并捕获“找不到互惠对应点”的几何异常（缺件、错位、异物），再把对齐误差与单图特征送入带噪声瓶颈的失焦线性解码器捕捉外观缺陷，精准补齐 Real-IAD / MVTec LOCO 上纯重建模型的视角与逻辑短板。\n  - **明确适用边界**：**不适用于不同多晶硅片之间随机晶粒的像素对齐**，但非常适用于 Real-IAD 多视角检测、刚性 PCB/装配体检测，以及**同一电池片跨工位/前后工序对比**场景。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：Real-IAD（30 类 × 5 视角，主战场，看能否突破 Dinomaly 的 89.3% MUAD 天花板）及 MVTec LOCO（验证几何对齐对错位类逻辑异常的贡献）。\n  - **对照基线**：Dinomaly（89.3%）、LogSAD（LOCO 90.2%）、粗对齐 + 单图 Dinomaly。\n  - **核心消融组**：去掉 `M007` 互惠性、去掉 `M001`/`M002` 改用普通重建、仅输出 `s_geo` vs 仅输出 `s_rec` vs Z-score 校准融合。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（“聚焦对齐 × 失焦恢复”对偶叙事极强，具备 CVPR/ICCV/NeurIPS 级创新故事） | ⭐⭐⭐☆☆（需串联两套冻结 ViT-L/B 骨干并做原型粗筛） | **中高**（CroCo-v2 双向单对约 100.5 ms / 1.61 GB，需 Top-1 粗筛控成本） | 视角遮挡/剧烈反光可能导致伪崩塌 → 用正常验证集标定各视角互惠置信度下界并仅在同源刚性物体启用。 |"
        }
      ],
      "bodyMarkdown": "# 每日计算机论文 Idea 报告 · 2026-12-25（Day 1）\n\n> **今日总览**：三篇 CVPR 2025 论文恰好覆盖了异常检测证据链的三个互补层面——**特征重建（Dinomaly）× 多粒度区域匹配与分数校准（LogSAD）× 跨视角双向互惠匹配（ZeroCo）**。总体判定为**「局部模块可迁移 + P001×P002 强互补」**；针对你当前的 **多晶硅电池片（Poly）94.05% AnomalyDINO 基线**，最推荐优先执行 **Idea 1（零训练 Pre-Softmax 双向互惠与可靠性门控校准）**，同时明确修正了两个易踩坑的技术细节（ZeroCo Table 7 证明必须在 **pre-softmax** 空间做双向互惠；LogSAD Eq. 5 的 `max` 是 OR 门，只能放大告警、不能抑制假阳性）。\n\n---\n\n## 一、今日三篇论文速览与模块对比矩阵\n\n| ID | 论文标题 / 简题 | 会议/年份 | 核心领域 | 解决的核心痛点 | 提炼模块 ID | 信息完整度 | 详情笔记 |\n| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n| P001 | Dinomaly：纯 Transformer 极简多类别异常检测 | CVPR 2025 | 异常检测 / MUAD | 多类别重建中的恒等映射（过泛化）导致异常被原样恢复 | M001, M002, M003 | Full PDF | [P001 笔记](../knowledge-base/papers/P001_2026-12-25_dinomaly.md) |\n| P002 | LogSAD：视觉语言基础模型免训练逻辑与结构异常检测 | CVPR 2025 | 异常检测 / VLM | 单一 Patch 检索难以处理高层区域/逻辑异常，多分支分数尺度不一 | M004, M005, M006 | Full PDF | [P002 笔记](../knowledge-base/papers/P002_2026-12-25_logsad.md) |\n| P003 | ZeroCo：跨视角补全模型作为零样本密集对应估计器 | CVPR 2025 | 密集匹配 / 3D 视觉 | 仅用 CroCo 编码/解码特征浪费了最锐利的交叉注意力几何代价体 | M007, M008 | Full PDF | [P003 笔记](../knowledge-base/papers/P003_2026-12-25_zeroco.md) |\n\n> **核实说明**：三篇论文正文 PDF 均已完整读取核对；ZeroCo 的 MegaDepth 零样本 AEPE（47.63 vs DINO 85.04）及 RTX 3090 224×224 耗时显存（100.5 ms / 1.61 GB）源自用户提供的补充材料摘录，已在 P003 笔记中单独标明来源。\n\n---\n\n## 二、今日三篇组合可行性诊断（Anti-Forcing 评估）\n\n- **总体判定**：`局部模块可迁移 + P001×P002 强互补`（**严禁直接把完整 CroCo-v2 或 SAM+GPT-4V 硬塞进 Poly 检测管线**）\n- **逐对兼容性分析**：\n\n| 论文组合对 | 兼容性评级 | 真互补 / 假拼接说明 | 接口与假设冲突点 |\n| :--- | :--- | :--- | :--- |\n| P001 × P002 | **强互补（可直接组合）** | Dinomaly 的特征重建误差与 LogSAD 的 Patch 检索距离/区域集合匹配属于**正交证据源**；LogSAD 的 `M006` 验证集 Z-score 校准可直接对齐异构分数尺度。 | ① Dinomaly 需训练解码器，LogSAD 主打免训练；② LogSAD Eq. 5 的 `max` 是单向 OR 门，只能提升召回、**无法利用正常证据抑制误报**，融合公式必须改写。 |\n| P002 × P003 | **局部模块可迁移** | LogSAD 建模“无序区域集合匹配（`M005`）”，ZeroCo 建模“密集空间互惠对应（`M007`）”，语义集合与几何拓扑互补；`M007` 的 **pre-softmax 双向互惠**思想可直接迁移至 AnomalyDINO 检索相似度矩阵。 | ① 完整 ZeroCo 隐含“同一物理 3D 场景”假设，**跨不同多晶硅电池片的随机晶粒像素对应不成立**；② 完整 LogSAD 依赖自然语言词表与 SAM，难以直接分割无日常语义的工业微裂纹。 |\n| P001 × P003 | **底层思想可类比 / 多视角场景强互补** | 理论形成绝妙对偶：Dinomaly 刻意利用**“失焦（Unfocused）线性注意力”**阻断局部拷贝，ZeroCo 则利用**“锐利聚焦（Sharp）交叉注意力”**精准跨视图对齐。在 Real-IAD 等多视角刚性物体上可形成“先对齐、再失焦恢复”的闭环。 | 两者均依赖冻结大 ViT（DINOv2-R vs CroCo-v2），若在单视角随机纹理数据集上硬串，既增加成对计算开销又破坏 ZeroCo 几何假设。 |\n\n---\n\n## 三、核心创新 Idea 提案\n\n> 以下提案兼顾两条主线：**Idea 1 / Idea 2** 紧扣你现有的 **Poly 光伏电池片特征缓存与 94.05% AnomalyDINO 基线**；**Idea 3** 面向顶会通用多视角异常检测（Real-IAD / MVTec LOCO）痛点。\n\n### Idea 1（优先验证）：ReciCal-AD — Pre-Softmax 双向互惠约束与区域结构门控校准的 AnomalyDINO `[今日内组合 | 模块重构]`\n\n- **来源血统**：主干 `AnomalyDINO`（用户 94.05% Poly 基线） + 迁移 `P003`（`M007` **Pre-Softmax 双向互惠**核心准则） + 改造 `P002`（`M005` 区域级结构一致性的无监督邻域替代 + `M006` 正常验证集 Z-score 校准）\n- **目标痛点与动机**：多晶硅片（Poly）中的正常晶粒纹理高度随机，单一 Patch 的余弦最近邻检索（AnomalyDINO）容易把“少见但正常的晶粒边缘/交界”误判为裂纹（假阳性）。直接照搬完整 CroCo-v2 又会受限于“跨片几何不成立”，直接套用 LogSAD Eq. 5 的 `max` 融合更会放大假阳性而非抑制它们。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    Q[\"查询 Poly 图像 Patch 特征缓存\"] --> S[\"未归一化 Pre-Softmax 相似度矩阵 (Q vs Normal Bank)\"]\n    S --> R[\"双向互惠检验 (M007 思想迁移, 非 Softmax)\"]\n    Q --> G[\"局部邻域/超像素结构一致性 (无监督替代 M005)\"]\n    R --> C[\"验证集 Z-Score 校准 (M006 改造)\"]\n    G --> C\n    S --> B[\"AnomalyDINO 原始检索分 s_base\"]\n    C --> M[\"可靠性门控非对称抑噪融合 (替代 LogSAD max 门)\"]\n    B --> M\n    M --> O[\"输出修正异常图 (抑制晶粒误报, 保留微裂纹)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  1. **落实 ZeroCo Table 7 关键发现**：双向互惠约束**必须在未归一化（pre-softmax / pre-L2-normed）的相似度空间执行**。原文 Table 7 证实 Softmax/L2-Norm 虽利于单向检索，但开启双向互惠后反而掉点（10.24 → 10.45 / 10.34）。\n  2. **把 LogSAD 的 `max` OR-门改写为“双条件非对称可靠性门控”**：仅当查询 Patch 同时满足“**高双向互惠得分**（正常库原型也反向认可它）”且“**邻域结构连续性符合正常晶粒形态**”时，才对原 AnomalyDINO 分数施以温和下调；一旦邻域出现锐利不连续（疑似真实微裂纹）或互惠崩塌，**保持原分绝不压制**，规避“压假阳性时顺手抹掉细裂纹”的致命风险。\n  3. **零训练且直接复用现有缓存**：无需接入完整 CroCo-v2、SAM 或 GPT-4V，直接基于已有 Poly DINOv2 特征缓存即可完成全套原型验证。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **前置体检（必做）**：抽取 Poly 开发集中的“高分正常晶粒误报”与“低contrast 微裂纹”各 20 例，可视化正向/反向最近邻匹配热图与互惠分分布，**先确认特征空间双向匹配是否真能区分晶粒与裂纹**。\n  - **对照消融组（参数仅在正常开发集选定）**：\n    1. 原版 AnomalyDINO（94.05% 基线）；\n    2. 单向邻域结构约束；\n    3. **Softmax 后**双向互惠（反面验证 ZeroCo Table 7 结论是否迁移至 AD 场景）；\n    4. **Pre-Softmax** 双向互惠；\n    5. LogSAD 等权 / `max` 融合 vs 本文**可靠性门控校准融合**。\n  - **评估指标**：Image/Pixel `AUROC`、`AP`、`FPR@95TPR`、`TPR@5FPR`（重点盯高召回工作点下的误报压制率）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（精准修正 ZeroCo/LogSAD 融合假设，直击高方差纹理误报痛点） | ⭐⭐⭐⭐⭐（纯特征缓存后处理，无需训练新网络） | **极低**（CPU/单卡 T4 即可快速迭代） | 跨不同电池片的 Patch 双向匹配可能仍受晶粒随机性干扰 → 先做匹配可视化体检，若不成立则立即切换至局部邻域/重建分支（Idea 2）。 |\n\n---\n\n### Idea 2：DualEvi-AD — 检索引导硬样本挖掘的轻量双证据共裁异常检测 `[今日内组合 | 模块重构]`\n\n- **来源血统**：共享冻结 DINOv2-R 特征 + `AnomalyDINO` 检索分支 + 借鉴 `P001`（`M001` Noisy Bottleneck + `M002` 轻量 2–4 层 Linear Attention 解码器 + `M003` Loose Loss） + `P002`（`M006` 正常验证集 Z-score 校准）\n- **目标痛点与动机**：检索（AnomalyDINO）和重建（Dinomaly）是两种机制迥异的异常证据——前者怕“罕见但正常的晶粒不在记忆库里”，后者怕“训练过泛化把缺陷也顺带重建出来”。如果简单训一个 Dinomaly 解码器再做等权相加，不仅可能出现 Dinomaly Table 3 警告过的“无噪声宽松重建反而掉点”，也无法明确归因到底是漏检还是误报。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    X[\"冻结 DINOv2-R 中间层特征\"] --> NB[\"Noisy MLP Bottleneck (P001 / M001)\"]\n    X --> RET[\"AnomalyDINO 检索分支 (冻结正常库)\"]\n    NB --> LA[\"轻量 2-4 层 Linear Attn 解码器 (P001 / M002)\"]\n    RET --> HM[\"检索引导硬样本权重 (罕见正常样本加权)\"]\n    HM --> LL[\"加权 Loose Cosine Loss (P001 / M003 改写)\"]\n    LA --> LL\n    RET --> CAL[\"二维验证集 Z-Score 校准面 (P002 / M006)\"]\n    LA --> CAL\n    CAL --> O[\"双证据四象限共裁 (独立监测 FN 与 FP)\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - **Retrieval-Guided Hard-Mining Loose Loss**：把 AnomalyDINO 在正常训练集内部留一法（LOO）计算的检索距离，转化为训练重建解码器时的**样本/位置难度权重**——让解码器重点学会恢复“正常记忆库里稀疏但合法的晶粒分布”，降低假阳性；同时**严格保留 `M001` Noisy Bottleneck**（依据 Dinomaly Table 3 教训：无 NB 时 LC 单独使用反而掉点！），防止微裂纹被恒等恢复。\n  - 推理期输出二维诊断平面 `(Z_retrieval, Z_recon)`：高检索+低重建大概率为罕见正常晶粒（FP 候选），低检索+高重建需警惕全局上下文异常，双高为高置信真实缺陷。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：Poly 数据集（复用现有特征缓存）；可同步在 Real-IAD / VisA 验证通用性。\n  - **核心消融组**：① 仅 AnomalyDINO；② 仅轻量 Dinomaly 重建头（含 NB vs 去掉 NB 对照）；③ 静态等权融合；④ 检索引导硬挖掘 + Z-score 二维校准共裁。\n  - **评估指标**：除了 AUROC / AP 外，**强制单独拆解漏检率（FN）与误报率（FP）**，并专门抽样检查“微裂纹区域的重建误差是否显著低于检索误差”（监控过度重建风险）。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐☆（将检索分布先验注入重建损失，且严格规避无 NB 掉点陷阱） | ⭐⭐⭐⭐☆（共享冻结 DINOv2-R 特征，只需训练轻量解码头） | **中**（需正常样本训练，显著轻于完整 Dinomaly 10k–50k 步） | 重建头可能把细微裂纹平滑/恢复导致漏检 → 强制保留高 Dropout（0.2–0.4）并单独绘制微裂纹 FN-FP 曲线。 |\n\n---\n\n### Idea 3（面向顶会通用 UAD 痛点）：CrossRecon-AD — “跨图聚焦对齐 × 图内失焦恢复”的双注意力异常检测 `[今日内组合]`\n\n- **来源血统**：`P003`（`M007` 冻结 CroCo-v2 Pre-Softmax 双向交叉注意力代价体） + `P001`（`M001` Noisy Bottleneck + `M002` Unfocused Linear Attention） + `P002`（`M006` 正常验证集 Z-score 校准）\n- **目标痛点与动机**：Dinomaly 在单类别/常规基准已近饱和（MVTec-AD 99.6%、VisA 98.7%），但在多视角工业基准 **Real-IAD** 上统一多类别 MUAD 仅为 **89.3%**（比单类别 92.0% 低 2.7 个点）。根本原因在于纯单图重建未建模跨视角几何对齐。\n- **融合架构图**：\n\n```mermaid\nflowchart LR\n    QT[\"查询图 I_t\"] --> ZC[\"冻结 CroCo-v2 双向交叉注意力 (P003 / M007)\"]\n    RF[\"粗检索 Top-1 正常原型图 I_s\"] --> ZC\n    ZC --> CM[\"互惠对应崩塌图 (几何异常证据 s_geo)\"]\n    ZC --> WR[\"对齐后残差 / 特征对齐\"]\n    QT --> DNB[\"Noisy Bottleneck (P001 / M001)\"]\n    WR --> DNB\n    DNB --> DLA[\"Unfocused Linear Attention (P001 / M002)\"]\n    DLA --> RC[\"对齐条件重建误差 (s_rec)\"]\n    CM --> CAL[\"验证集 Z-Score 校准融合 (P002 / M006)\"]\n    RC --> CAL\n    CAL --> O[\"多视角统一异常图\"]\n```\n\n- **超越简单拼接（1+1>2 化学反应）**：\n  - 建立了**“跨图极度聚焦（Sharp Cross-Attention） × 图内刻意失焦（Unfocused Linear Attention）”**的对称设计：先用 ZeroCo 消除刚性物体的视角/位姿差异并捕获“找不到互惠对应点”的几何异常（缺件、错位、异物），再把对齐误差与单图特征送入带噪声瓶颈的失焦线性解码器捕捉外观缺陷，精准补齐 Real-IAD / MVTec LOCO 上纯重建模型的视角与逻辑短板。\n  - **明确适用边界**：**不适用于不同多晶硅片之间随机晶粒的像素对齐**，但非常适用于 Real-IAD 多视角检测、刚性 PCB/装配体检测，以及**同一电池片跨工位/前后工序对比**场景。\n- **最小可行实验与消融验证设计（MVP）**：\n  - **数据集 / 基准**：Real-IAD（30 类 × 5 视角，主战场，看能否突破 Dinomaly 的 89.3% MUAD 天花板）及 MVTec LOCO（验证几何对齐对错位类逻辑异常的贡献）。\n  - **对照基线**：Dinomaly（89.3%）、LogSAD（LOCO 90.2%）、粗对齐 + 单图 Dinomaly。\n  - **核心消融组**：去掉 `M007` 互惠性、去掉 `M001`/`M002` 改用普通重建、仅输出 `s_geo` vs 仅输出 `s_rec` vs Z-score 校准融合。\n- **四维评估**：\n\n| 创新性 | 工程可行性 | 算力/资源需求 | 主要风险与缓解方案 |\n| :--- | :--- | :--- | :--- |\n| ⭐⭐⭐⭐⭐（“聚焦对齐 × 失焦恢复”对偶叙事极强，具备 CVPR/ICCV/NeurIPS 级创新故事） | ⭐⭐⭐☆☆（需串联两套冻结 ViT-L/B 骨干并做原型粗筛） | **中高**（CroCo-v2 双向单对约 100.5 ms / 1.61 GB，需 Top-1 粗筛控成本） | 视角遮挡/剧烈反光可能导致伪崩塌 → 用正常验证集标定各视角互惠置信度下界并仅在同源刚性物体启用。 |\n\n---\n\n## 四、跨日知识库联动记录\n\n| 唤醒的历史资产 | 触发关联维度 | 如何在今日报告中被复用 / 为什么最终放弃 |\n| :--- | :--- | :--- |\n| 暂无历史资产（Day 1 初始化） | — | 今日沉淀的 `P001`–`P003` 与 `M001`–`M008` 将作为后续跨日联想的核心锚点（尤其 `M001` 噪声瓶颈、`M006` 校准工具、`M007` Pre-Softmax 互惠原则具备极强跨任务通用性）。 |\n\n---\n\n## 五、今日知识库增量日志\n\n- **新增论文**：`P001`（Dinomaly）、`P002`（LogSAD）、`P003`（ZeroCo） → 已追加至 [index.md](../knowledge-base/index.md)\n- **新增模块**：`M001`–`M008` → 已按分类追加至 [module-bank.md](../knowledge-base/module-bank.md)\n- **下一步实操建议**：\n  1. **立刻能跑（零 GPU 训练成本）**：先对 Poly 开发集做匹配可视化体检，并跑通 **Idea 1** 的 5 组消融实验（重点验证 Pre-Softmax vs Softmax 互惠及非对称门控是否能把 94.05% AnomalyDINO 基线在高召回端再推高）。\n  2. **若 Idea 1 证实跨片晶粒匹配不够可靠**：转向 **Idea 2**，利用共享 DINOv2-R 缓存训练轻量 Noisy Linear-Attn 重建头，并拆开监测微裂纹 FN 与晶粒 FP。\n  3. **若后续有发顶会论文规划**：优先推进 **Idea 3** 在 Real-IAD 上的多视角统一检测突破。\n"
    }
  ],
  "ideaStatus": {
    "2026-12-25#idea-1": {
      "status": "pending",
      "note": "",
      "starred": false,
      "updatedAt": "2026-12-25T06:24:30.385Z"
    },
    "2026-12-26#idea-3": {
      "status": "pending",
      "note": "",
      "starred": false,
      "updatedAt": "2026-12-26T13:29:24.489Z"
    },
    "2026-12-26#idea-2": {
      "status": "rejected",
      "note": "",
      "starred": false,
      "updatedAt": "2026-12-29T08:59:59.362Z"
    },
    "2026-12-27#idea-2": {
      "status": "rejected",
      "note": "",
      "starred": false,
      "updatedAt": "2026-12-27T10:13:42.935Z"
    },
    "2026-12-27#idea-3": {
      "status": "pending",
      "note": "",
      "starred": true,
      "updatedAt": "2026-12-27T10:15:20.339Z"
    },
    "2026-12-26#idea-1": {
      "status": "pending",
      "note": "",
      "starred": true,
      "updatedAt": "2026-12-29T09:00:27.210Z"
    },
    "2026-12-28#idea-1": {
      "status": "rejected",
      "note": "",
      "starred": false,
      "updatedAt": "2026-12-28T13:52:15.941Z"
    },
    "2026-12-29#idea-1": {
      "status": "pending",
      "note": "",
      "starred": true,
      "updatedAt": "2026-12-29T09:27:12.837Z"
    },
    "2026-12-29#idea-3": {
      "status": "running",
      "note": "",
      "starred": false,
      "updatedAt": "2026-12-29T10:31:55.805Z"
    }
  },
  "graph": {
    "nodes": [
      {
        "id": "P001",
        "type": "paper",
        "label": "P001 · Dinomaly",
        "sublabel": "CVPR 2025",
        "date": "2026-12-25"
      },
      {
        "id": "P002",
        "type": "paper",
        "label": "P002 · LogSAD",
        "sublabel": "CVPR 2025",
        "date": "2026-12-25"
      },
      {
        "id": "P003",
        "type": "paper",
        "label": "P003 · ZeroCo",
        "sublabel": "CVPR 2025",
        "date": "2026-12-25"
      },
      {
        "id": "P004",
        "type": "paper",
        "label": "P004 · UnionCut / UnionSeg",
        "sublabel": "ICCV 2025 Highlight",
        "date": "2026-12-26"
      },
      {
        "id": "P005",
        "type": "paper",
        "label": "P005 · DSS",
        "sublabel": "CVPR 2026",
        "date": "2026-12-26"
      },
      {
        "id": "P006",
        "type": "paper",
        "label": "P006 · EASE",
        "sublabel": "CVPR 2025",
        "date": "2026-12-26"
      },
      {
        "id": "P007",
        "type": "paper",
        "label": "P007 · INSID3",
        "sublabel": "CVPR 2026 Oral",
        "date": "2026-12-27"
      },
      {
        "id": "P008",
        "type": "paper",
        "label": "P008 · JAFAR",
        "sublabel": "NeurIPS 2025",
        "date": "2026-12-27"
      },
      {
        "id": "P009",
        "type": "paper",
        "label": "P009 · CorrCLIP",
        "sublabel": "ICCV 2025 Oral",
        "date": "2026-12-27"
      },
      {
        "id": "P010",
        "type": "paper",
        "label": "P010 · AnomalyVFM",
        "sublabel": "CVPR 2026",
        "date": "2026-12-28"
      },
      {
        "id": "P011",
        "type": "paper",
        "label": "P011 · TF-IDG",
        "sublabel": "ICCV 2025",
        "date": "2026-12-28"
      },
      {
        "id": "P012",
        "type": "paper",
        "label": "P012 · CoMet",
        "sublabel": "ICCV 2025",
        "date": "2026-12-28"
      },
      {
        "id": "P013",
        "type": "paper",
        "label": "P013 · RareCLIP",
        "sublabel": "ICCV 2025",
        "date": "2026-12-29"
      },
      {
        "id": "P014",
        "type": "paper",
        "label": "P014 · ADPretrain",
        "sublabel": "NeurIPS 2025",
        "date": "2026-12-29"
      },
      {
        "id": "P015",
        "type": "paper",
        "label": "P015 · INP-Former",
        "sublabel": "CVPR 2025",
        "date": "2026-12-29"
      },
      {
        "id": "P016",
        "type": "paper",
        "label": "P016 · DictAS",
        "sublabel": "ICCV 2025",
        "date": "2026-12-30"
      },
      {
        "id": "P017",
        "type": "paper",
        "label": "P017 · FAPrompt",
        "sublabel": "ICCV 2025",
        "date": "2026-12-30"
      },
      {
        "id": "P018",
        "type": "paper",
        "label": "P018 · Bayes-PFL",
        "sublabel": "CVPR 2025",
        "date": "2026-12-30"
      },
      {
        "id": "P019",
        "type": "paper",
        "label": "P019 · HETMM",
        "sublabel": "IJCV 2024 (arXiv:2303.16191v5)",
        "date": "2026-12-31"
      },
      {
        "id": "P020",
        "type": "paper",
        "label": "P020 · TailedCore",
        "sublabel": "CVPR 2025",
        "date": "2026-12-31"
      },
      {
        "id": "P021",
        "type": "paper",
        "label": "P021 · ReMP-AD",
        "sublabel": "ICCV 2025",
        "date": "2026-12-31"
      },
      {
        "id": "P022",
        "type": "paper",
        "label": "P022 · MARCO",
        "sublabel": "CVPR 2026 Oral (arXiv:2604.18267v1)",
        "date": "2027-01-01"
      },
      {
        "id": "P023",
        "type": "paper",
        "label": "P023 · VCP",
        "sublabel": "CVPR 2025",
        "date": "2027-01-01"
      },
      {
        "id": "P024",
        "type": "paper",
        "label": "P024 · `dino.txt`",
        "sublabel": "CVPR 2025 (arXiv:2412.16334v1)",
        "date": "2027-01-01"
      },
      {
        "id": "M001",
        "type": "module",
        "label": "M001 · Noisy MLP Bottleneck",
        "sublabel": "P001",
        "plugAndPlay": "高",
        "date": "2026-12-25"
      },
      {
        "id": "M002",
        "type": "module",
        "label": "M002 · Unfocused Linear Attention Decoder",
        "sublabel": "P001",
        "plugAndPlay": "高",
        "date": "2026-12-25"
      },
      {
        "id": "M003",
        "type": "module",
        "label": "M003 · Loose Group-to-Group Reconstruction + Hard-Mining Global Cosine Loss",
        "sublabel": "P001",
        "plugAndPlay": "中",
        "date": "2026-12-25"
      },
      {
        "id": "M004",
        "type": "module",
        "label": "M004 · Match-of-Thought",
        "sublabel": "P002",
        "plugAndPlay": "高",
        "date": "2026-12-25"
      },
      {
        "id": "M005",
        "type": "module",
        "label": "M005 · Interest-Granularity Hungarian Bipartite Matcher",
        "sublabel": "P002",
        "plugAndPlay": "中",
        "date": "2026-12-25"
      },
      {
        "id": "M006",
        "type": "module",
        "label": "M006 · Validation-Statistics Z-Score + Sigmoid Score Calibration",
        "sublabel": "P002",
        "plugAndPlay": "高",
        "date": "2026-12-25"
      },
      {
        "id": "M007",
        "type": "module",
        "label": "M007 · Pre-Softmax Reciprocal Cross-Attention Cost Volume",
        "sublabel": "P003",
        "plugAndPlay": "高",
        "date": "2026-12-25"
      },
      {
        "id": "M008",
        "type": "module",
        "label": "M008 · Cost Aggregation & Target-Axis-Only Upsampling Head",
        "sublabel": "P003",
        "plugAndPlay": "中",
        "date": "2026-12-25"
      },
      {
        "id": "M009",
        "type": "module",
        "label": "M009 · Unit-Voter Min-Cut Ensemble Foreground Union",
        "sublabel": "P004",
        "plugAndPlay": "高",
        "date": "2026-12-26"
      },
      {
        "id": "M010",
        "type": "module",
        "label": "M010 · IoU-Gated Self-Denoising Distillation",
        "sublabel": "P004",
        "plugAndPlay": "高",
        "date": "2026-12-26"
      },
      {
        "id": "M011",
        "type": "module",
        "label": "M011 · Feature-Coherence Part Composition",
        "sublabel": "P005",
        "plugAndPlay": "高",
        "date": "2026-12-26"
      },
      {
        "id": "M012",
        "type": "module",
        "label": "M012 · Heuristic-Pruned Bottom-Up Pairwise Mask Tournament",
        "sublabel": "P005",
        "plugAndPlay": "高",
        "date": "2026-12-26"
      },
      {
        "id": "M013",
        "type": "module",
        "label": "M013 · Global-to-Local Background Prototype Retrieval",
        "sublabel": "P006",
        "plugAndPlay": "高",
        "date": "2026-12-26"
      },
      {
        "id": "M014",
        "type": "module",
        "label": "M014 · Contrastive Self-Retrieval Refinement",
        "sublabel": "P006",
        "plugAndPlay": "高",
        "date": "2026-12-26"
      },
      {
        "id": "M015",
        "type": "module",
        "label": "M015 · KDE-AT Bimodal Inter-Peak Adaptive Thresholding",
        "sublabel": "P006",
        "plugAndPlay": "中",
        "date": "2026-12-26"
      },
      {
        "id": "M016",
        "type": "module",
        "label": "M016 · Noise-Estimated Positional Bias Orthogonal Projection",
        "sublabel": "P007",
        "plugAndPlay": "高",
        "date": "2026-12-27"
      },
      {
        "id": "M017",
        "type": "module",
        "label": "M017 · Dual-Space Multiplicative Cluster Aggregation",
        "sublabel": "P007",
        "plugAndPlay": "高",
        "date": "2026-12-27"
      },
      {
        "id": "M018",
        "type": "module",
        "label": "M018 · SFT-Modulated RoPE Value-Free Cross-Attention Upsampler",
        "sublabel": "P008",
        "plugAndPlay": "高",
        "date": "2026-12-27"
      },
      {
        "id": "M019",
        "type": "module",
        "label": "M019 · Resolution-Agnostic Downsampled-Input Self-Supervision",
        "sublabel": "P008",
        "plugAndPlay": "高",
        "date": "2026-12-27"
      },
      {
        "id": "M020",
        "type": "module",
        "label": "M020 · Scope-Restricted Correlation Masking",
        "sublabel": "P009",
        "plugAndPlay": "高",
        "date": "2026-12-27"
      },
      {
        "id": "M021",
        "type": "module",
        "label": "M021 · DINO Q+K Masked Correlation Reconstruction",
        "sublabel": "P009",
        "plugAndPlay": "高",
        "date": "2026-12-27"
      },
      {
        "id": "M022",
        "type": "module",
        "label": "M022 · Mask-Guided Intra-Region Mode Purification",
        "sublabel": "P009",
        "plugAndPlay": "高",
        "date": "2026-12-27"
      },
      {
        "id": "M023",
        "type": "module",
        "label": "M023 · 3-Stage Synthetic Generator + DINOv2 Feature-Diff Filter",
        "sublabel": "P010",
        "plugAndPlay": "高",
        "date": "2026-12-28"
      },
      {
        "id": "M024",
        "type": "module",
        "label": "M024 · Attention QV-Proj LoRA + Confidence-Aware Anomaly Decoder",
        "sublabel": "P010",
        "plugAndPlay": "高",
        "date": "2026-12-28"
      },
      {
        "id": "M025",
        "type": "module",
        "label": "M025 · Self-Predicted Confidence-Weighted Pixel Loss",
        "sublabel": "P010",
        "plugAndPlay": "高",
        "date": "2026-12-28"
      },
      {
        "id": "M026",
        "type": "module",
        "label": "M026 · Sinkhorn Optimal-Transport Defect Feature Alignment",
        "sublabel": "P011",
        "plugAndPlay": "中",
        "date": "2026-12-28"
      },
      {
        "id": "M027",
        "type": "module",
        "label": "M027 · Adaptive Anomaly Mask Unchanged-Region Guidance",
        "sublabel": "P011",
        "plugAndPlay": "中",
        "date": "2026-12-28"
      },
      {
        "id": "M028",
        "type": "module",
        "label": "M028 · Dual-Source Self-Attention + Latent AdaIN Texture Preservation",
        "sublabel": "P011",
        "plugAndPlay": "高",
        "date": "2026-12-28"
      },
      {
        "id": "M029",
        "type": "module",
        "label": "M029 · IQR-Saturated Soft Confident Learning Weighting",
        "sublabel": "P012",
        "plugAndPlay": "高",
        "date": "2026-12-28"
      },
      {
        "id": "M030",
        "type": "module",
        "label": "M030 · Loss-Covariance Adaptive Regularization + MAML Outer Loop",
        "sublabel": "P012",
        "plugAndPlay": "中",
        "date": "2026-12-28"
      },
      {
        "id": "M031",
        "type": "module",
        "label": "M031 · Cross-Image Top-X% Support Rarity Scorer",
        "sublabel": "P013",
        "plugAndPlay": "高",
        "date": "2026-12-29"
      },
      {
        "id": "M032",
        "type": "module",
        "label": "M032 · Sequential Coreset Sampling Dual-Bank + Loose Similarity",
        "sublabel": "P013",
        "plugAndPlay": "高",
        "date": "2026-12-29"
      },
      {
        "id": "M033",
        "type": "module",
        "label": "M033 · Residual-Feature Learnable KV-Subtraction Projector",
        "sublabel": "P014",
        "plugAndPlay": "高",
        "date": "2026-12-29"
      },
      {
        "id": "M034",
        "type": "module",
        "label": "M034 · Center-Shifted Angle + One-Sided Pseudo-Huber Norm Contrastive Pretraining",
        "sublabel": "P014",
        "plugAndPlay": "中",
        "date": "2026-12-29"
      },
      {
        "id": "M035",
        "type": "module",
        "label": "M035 · Grid-Codebook KL Semantic-Aligned Reference Matcher",
        "sublabel": "P014",
        "plugAndPlay": "高",
        "date": "2026-12-29"
      },
      {
        "id": "M036",
        "type": "module",
        "label": "M036 · Single-Image INP Extractor & Coherence Loss",
        "sublabel": "P015",
        "plugAndPlay": "高",
        "date": "2026-12-29"
      },
      {
        "id": "M037",
        "type": "module",
        "label": "M037 · Residual-Free ReLU INP-Guided Decoder",
        "sublabel": "P015",
        "plugAndPlay": "高",
        "date": "2026-12-29"
      },
      {
        "id": "M038",
        "type": "module",
        "label": "M038 · Relative-Error Soft Mining Loss",
        "sublabel": "P015",
        "plugAndPlay": "高",
        "date": "2026-12-29"
      },
      {
        "id": "M039",
        "type": "module",
        "label": "M039 · Sparse Probability Simplex Dictionary Lookup",
        "sublabel": "P016",
        "plugAndPlay": "高",
        "date": "2026-12-30"
      },
      {
        "id": "M040",
        "type": "module",
        "label": "M040 · Self-Supervised Q/K/V Dictionary Generators + CQC/TAC Regularization",
        "sublabel": "P016",
        "plugAndPlay": "中",
        "date": "2026-12-30"
      },
      {
        "id": "M041",
        "type": "module",
        "label": "M041 · Compound Orthogonal Abnormality Prompt Bank",
        "sublabel": "P017",
        "plugAndPlay": "高",
        "date": "2026-12-30"
      },
      {
        "id": "M042",
        "type": "module",
        "label": "M042 · Null-Regularized Top-M Patch Abnormality Prior",
        "sublabel": "P017",
        "plugAndPlay": "高",
        "date": "2026-12-30"
      },
      {
        "id": "M043",
        "type": "module",
        "label": "M043 · ISD-IAD Planar Normalizing Flow Prompt Sampler",
        "sublabel": "P018",
        "plugAndPlay": "高",
        "date": "2026-12-30"
      },
      {
        "id": "M044",
        "type": "module",
        "label": "M044 · Residual Cross-Modal Attention Text-to-Patch Refiner",
        "sublabel": "P018",
        "plugAndPlay": "高",
        "date": "2026-12-30"
      },
      {
        "id": "M045",
        "type": "module",
        "label": "M045 · Affine-Invariant Bidirectional Template Mutual Matching",
        "sublabel": "P019",
        "plugAndPlay": "高",
        "date": "2026-12-31"
      },
      {
        "id": "M046",
        "type": "module",
        "label": "M046 · OPTICS + Farthest Hard-Normal Prototype Compression",
        "sublabel": "P019",
        "plugAndPlay": "高",
        "date": "2026-12-31"
      },
      {
        "id": "M047",
        "type": "module",
        "label": "M047 · Reflective-Symmetry Class Cardinality Predictor & Elbow Tail Sampler",
        "sublabel": "P020",
        "plugAndPlay": "高",
        "date": "2026-12-31"
      },
      {
        "id": "M048",
        "type": "module",
        "label": "M048 · Noise-Denoised Head + Protected Tail Dual-Path Coreset Bank",
        "sublabel": "P020",
        "plugAndPlay": "高",
        "date": "2026-12-31"
      },
      {
        "id": "M049",
        "type": "module",
        "label": "M049 · Class-Token Balanced Global Prototype Retrieval",
        "sublabel": "P021",
        "plugAndPlay": "高",
        "date": "2026-12-31"
      },
      {
        "id": "M050",
        "type": "module",
        "label": "M050 · Intra-Image VPK Feature-Gated Encoder + Connected-Region Pooling",
        "sublabel": "P021",
        "plugAndPlay": "高",
        "date": "2026-12-31"
      },
      {
        "id": "M051",
        "type": "module",
        "label": "M051 · Coarse-to-Fine Cosine-Annealed Gaussian RBF Correspondence Loss",
        "sublabel": "P022",
        "plugAndPlay": "高",
        "date": "2027-01-01"
      },
      {
        "id": "M052",
        "type": "module",
        "label": "M052 · MNN-Delaunay Flow Anchoring Dense Self-Distillation",
        "sublabel": "P022",
        "plugAndPlay": "中",
        "date": "2027-01-01"
      },
      {
        "id": "M053",
        "type": "module",
        "label": "M053 · Prototype-Residual Consensus Prompt Generator",
        "sublabel": "P023",
        "plugAndPlay": "高",
        "date": "2027-01-01"
      },
      {
        "id": "M054",
        "type": "module",
        "label": "M054 · Consensus-Modulated FFT Visual Prompt Disperser",
        "sublabel": "P023",
        "plugAndPlay": "高",
        "date": "2027-01-01"
      },
      {
        "id": "M055",
        "type": "module",
        "label": "M055 · Frozen DINOv2 + 2 Vision Blocks + `[CLS; avg-patch]` Alignment",
        "sublabel": "P024",
        "plugAndPlay": "高",
        "date": "2027-01-01"
      },
      {
        "id": "M056",
        "type": "module",
        "label": "M056 · Dual-Modality Text-Frequency ∩ Hierarchical-Image-Cluster Curation",
        "sublabel": "P024",
        "plugAndPlay": "中",
        "date": "2027-01-01"
      },
      {
        "id": "M057",
        "type": "module",
        "label": "M057 · Non-Rectangular Multi-Scale Sliding-Window + K-Means Segmentation Smoothing",
        "sublabel": "P024",
        "plugAndPlay": "高",
        "date": "2027-01-01"
      },
      {
        "id": "2027-01-01#idea-1",
        "type": "idea",
        "label": "D8·Idea 1",
        "sublabel": "`FreqCon",
        "date": "2027-01-01",
        "crossDay": true
      },
      {
        "id": "2027-01-01#idea-2",
        "type": "idea",
        "label": "D8·Idea 2",
        "sublabel": "`PromptINP",
        "date": "2027-01-01",
        "crossDay": true
      },
      {
        "id": "2027-01-01#idea-3",
        "type": "idea",
        "label": "D8·Idea 3",
        "sublabel": "`JAFAR",
        "date": "2027-01-01",
        "crossDay": true
      },
      {
        "id": "2027-01-01#idea-4",
        "type": "idea",
        "label": "D8·Idea 4",
        "sublabel": "`TextAnchor",
        "date": "2027-01-01",
        "crossDay": true
      },
      {
        "id": "2027-01-01#idea-5",
        "type": "idea",
        "label": "D8·Idea 5",
        "sublabel": "`FlowWarp",
        "date": "2027-01-01",
        "crossDay": true
      },
      {
        "id": "2026-12-31#idea-1",
        "type": "idea",
        "label": "D7·Idea 1",
        "sublabel": "CTB",
        "date": "2026-12-31",
        "crossDay": true
      },
      {
        "id": "2026-12-31#idea-2",
        "type": "idea",
        "label": "D7·Idea 2",
        "sublabel": "CleanPTS",
        "date": "2026-12-31",
        "crossDay": true
      },
      {
        "id": "2026-12-31#idea-3",
        "type": "idea",
        "label": "D7·Idea 3",
        "sublabel": "VPK",
        "date": "2026-12-31",
        "crossDay": true
      },
      {
        "id": "2026-12-31#idea-4",
        "type": "idea",
        "label": "D7·Idea 4",
        "sublabel": "MultiScale",
        "date": "2026-12-31",
        "crossDay": true
      },
      {
        "id": "2026-12-31#idea-5",
        "type": "idea",
        "label": "D7·Idea 5",
        "sublabel": "TailAware",
        "date": "2026-12-31",
        "crossDay": true
      },
      {
        "id": "2026-12-30#idea-1",
        "type": "idea",
        "label": "D6·Idea 1",
        "sublabel": "SparseSub",
        "date": "2026-12-30",
        "crossDay": true
      },
      {
        "id": "2026-12-30#idea-2",
        "type": "idea",
        "label": "D6·Idea 2",
        "sublabel": "SparseINP",
        "date": "2026-12-30",
        "crossDay": true
      },
      {
        "id": "2026-12-30#idea-3",
        "type": "idea",
        "label": "D6·Idea 3",
        "sublabel": "BayesFA",
        "date": "2026-12-30",
        "crossDay": false
      },
      {
        "id": "2026-12-30#idea-4",
        "type": "idea",
        "label": "D6·Idea 4",
        "sublabel": "ActIllum",
        "date": "2026-12-30",
        "crossDay": true
      },
      {
        "id": "2026-12-30#idea-5",
        "type": "idea",
        "label": "D6·Idea 5",
        "sublabel": "ZeroTrain",
        "date": "2026-12-30",
        "crossDay": true
      },
      {
        "id": "2026-12-29#idea-1",
        "type": "idea",
        "label": "D5·Idea 1",
        "sublabel": "DualRef",
        "date": "2026-12-29",
        "crossDay": true
      },
      {
        "id": "2026-12-29#idea-2",
        "type": "idea",
        "label": "D5·Idea 2",
        "sublabel": "Aligned",
        "date": "2026-12-29",
        "crossDay": true
      },
      {
        "id": "2026-12-29#idea-3",
        "type": "idea",
        "label": "D5·Idea 3",
        "sublabel": "INP",
        "date": "2026-12-29",
        "crossDay": true
      },
      {
        "id": "2026-12-28#idea-1",
        "type": "idea",
        "label": "D4·Idea 1",
        "sublabel": "DualParadigm",
        "date": "2026-12-28",
        "crossDay": true
      },
      {
        "id": "2026-12-28#idea-2",
        "type": "idea",
        "label": "D4·Idea 2",
        "sublabel": "CleanSynth",
        "date": "2026-12-28",
        "crossDay": true
      },
      {
        "id": "2026-12-28#idea-3",
        "type": "idea",
        "label": "D4·Idea 3",
        "sublabel": "CoMet",
        "date": "2026-12-28",
        "crossDay": true
      },
      {
        "id": "2026-12-27#idea-1",
        "type": "idea",
        "label": "D3·Idea 1",
        "sublabel": "FineGrainEnv",
        "date": "2026-12-27",
        "crossDay": true
      },
      {
        "id": "2026-12-27#idea-2",
        "type": "idea",
        "label": "D3·Idea 2",
        "sublabel": "DualSpace",
        "date": "2026-12-27",
        "crossDay": true
      },
      {
        "id": "2026-12-27#idea-3",
        "type": "idea",
        "label": "D3·Idea 3",
        "sublabel": "JAFAR",
        "date": "2026-12-27",
        "crossDay": true
      },
      {
        "id": "2026-12-26#idea-1",
        "type": "idea",
        "label": "D2·Idea 1",
        "sublabel": "DiffDual",
        "date": "2026-12-26",
        "crossDay": true
      },
      {
        "id": "2026-12-26#idea-2",
        "type": "idea",
        "label": "D2·Idea 2",
        "sublabel": "GrainEnv",
        "date": "2026-12-26",
        "crossDay": true
      },
      {
        "id": "2026-12-26#idea-3",
        "type": "idea",
        "label": "D2·Idea 3",
        "sublabel": "ZeroMLLM",
        "date": "2026-12-26",
        "crossDay": true
      },
      {
        "id": "2026-12-25#idea-1",
        "type": "idea",
        "label": "D1·Idea 1",
        "sublabel": "ReciCal",
        "date": "2026-12-25",
        "crossDay": false
      },
      {
        "id": "2026-12-25#idea-2",
        "type": "idea",
        "label": "D1·Idea 2",
        "sublabel": "DualEvi",
        "date": "2026-12-25",
        "crossDay": false
      },
      {
        "id": "2026-12-25#idea-3",
        "type": "idea",
        "label": "D1·Idea 3",
        "sublabel": "CrossRecon",
        "date": "2026-12-25",
        "crossDay": false
      }
    ],
    "edges": [
      {
        "from": "P001",
        "to": "M001",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P001",
        "to": "M002",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P001",
        "to": "M003",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P002",
        "to": "M004",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P002",
        "to": "M005",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P002",
        "to": "M006",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P003",
        "to": "M007",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P003",
        "to": "M008",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P004",
        "to": "M009",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P004",
        "to": "M010",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P005",
        "to": "M011",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P005",
        "to": "M012",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P006",
        "to": "M013",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P006",
        "to": "M014",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P006",
        "to": "M015",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P007",
        "to": "M016",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P007",
        "to": "M017",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P008",
        "to": "M018",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P008",
        "to": "M019",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P009",
        "to": "M020",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P009",
        "to": "M021",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P009",
        "to": "M022",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P010",
        "to": "M023",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P010",
        "to": "M024",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P010",
        "to": "M025",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P011",
        "to": "M026",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P011",
        "to": "M027",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P011",
        "to": "M028",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P012",
        "to": "M029",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P012",
        "to": "M030",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P013",
        "to": "M031",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P013",
        "to": "M032",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P014",
        "to": "M033",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P014",
        "to": "M034",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P014",
        "to": "M035",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P015",
        "to": "M036",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P015",
        "to": "M037",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P015",
        "to": "M038",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P016",
        "to": "M039",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P016",
        "to": "M040",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P017",
        "to": "M041",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P017",
        "to": "M042",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P018",
        "to": "M043",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P018",
        "to": "M044",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P019",
        "to": "M045",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P019",
        "to": "M046",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P020",
        "to": "M047",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P020",
        "to": "M048",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P021",
        "to": "M049",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P021",
        "to": "M050",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P022",
        "to": "M051",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P022",
        "to": "M052",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P023",
        "to": "M053",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P023",
        "to": "M054",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P024",
        "to": "M055",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P024",
        "to": "M056",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "P024",
        "to": "M057",
        "kind": "extracts",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2027-01-01#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M031",
        "to": "2027-01-01#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M036",
        "to": "2027-01-01#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M053",
        "to": "2027-01-01#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M054",
        "to": "2027-01-01#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M001",
        "to": "2027-01-01#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M036",
        "to": "2027-01-01#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M037",
        "to": "2027-01-01#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M038",
        "to": "2027-01-01#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M050",
        "to": "2027-01-01#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M053",
        "to": "2027-01-01#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M054",
        "to": "2027-01-01#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M004",
        "to": "2027-01-01#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M018",
        "to": "2027-01-01#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M020",
        "to": "2027-01-01#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M021",
        "to": "2027-01-01#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M041",
        "to": "2027-01-01#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M055",
        "to": "2027-01-01#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M057",
        "to": "2027-01-01#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M004",
        "to": "2027-01-01#idea-4",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M007",
        "to": "2027-01-01#idea-4",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M051",
        "to": "2027-01-01#idea-4",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M052",
        "to": "2027-01-01#idea-4",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M055",
        "to": "2027-01-01#idea-4",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M035",
        "to": "2027-01-01#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M039",
        "to": "2027-01-01#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M045",
        "to": "2027-01-01#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M046",
        "to": "2027-01-01#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M047",
        "to": "2027-01-01#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M052",
        "to": "2027-01-01#idea-5",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-31#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M031",
        "to": "2026-12-31#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M039",
        "to": "2026-12-31#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M049",
        "to": "2026-12-31#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M029",
        "to": "2026-12-31#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M045",
        "to": "2026-12-31#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M046",
        "to": "2026-12-31#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M047",
        "to": "2026-12-31#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M048",
        "to": "2026-12-31#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M036",
        "to": "2026-12-31#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M037",
        "to": "2026-12-31#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M038",
        "to": "2026-12-31#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M039",
        "to": "2026-12-31#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M042",
        "to": "2026-12-31#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M050",
        "to": "2026-12-31#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-31#idea-4",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M018",
        "to": "2026-12-31#idea-4",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M039",
        "to": "2026-12-31#idea-4",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M045",
        "to": "2026-12-31#idea-4",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M046",
        "to": "2026-12-31#idea-4",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M001",
        "to": "2026-12-31#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M029",
        "to": "2026-12-31#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M030",
        "to": "2026-12-31#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M038",
        "to": "2026-12-31#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M047",
        "to": "2026-12-31#idea-5",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-30#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M031",
        "to": "2026-12-30#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M035",
        "to": "2026-12-30#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M039",
        "to": "2026-12-30#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M043",
        "to": "2026-12-30#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M035",
        "to": "2026-12-30#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M036",
        "to": "2026-12-30#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M037",
        "to": "2026-12-30#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M038",
        "to": "2026-12-30#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M039",
        "to": "2026-12-30#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M040",
        "to": "2026-12-30#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M041",
        "to": "2026-12-30#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M042",
        "to": "2026-12-30#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M043",
        "to": "2026-12-30#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M044",
        "to": "2026-12-30#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-30#idea-4",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M007",
        "to": "2026-12-30#idea-4",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M039",
        "to": "2026-12-30#idea-4",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M043",
        "to": "2026-12-30#idea-4",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M011",
        "to": "2026-12-30#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M013",
        "to": "2026-12-30#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M018",
        "to": "2026-12-30#idea-5",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M039",
        "to": "2026-12-30#idea-5",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-29#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M007",
        "to": "2026-12-29#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M013",
        "to": "2026-12-29#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M031",
        "to": "2026-12-29#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M036",
        "to": "2026-12-29#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-29#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M013",
        "to": "2026-12-29#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M031",
        "to": "2026-12-29#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M033",
        "to": "2026-12-29#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M034",
        "to": "2026-12-29#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M035",
        "to": "2026-12-29#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M001",
        "to": "2026-12-29#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M002",
        "to": "2026-12-29#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M003",
        "to": "2026-12-29#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M029",
        "to": "2026-12-29#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M031",
        "to": "2026-12-29#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M036",
        "to": "2026-12-29#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M037",
        "to": "2026-12-29#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M038",
        "to": "2026-12-29#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-28#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M013",
        "to": "2026-12-28#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M018",
        "to": "2026-12-28#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M024",
        "to": "2026-12-28#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M018",
        "to": "2026-12-28#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M023",
        "to": "2026-12-28#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M024",
        "to": "2026-12-28#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M025",
        "to": "2026-12-28#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M028",
        "to": "2026-12-28#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M029",
        "to": "2026-12-28#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M001",
        "to": "2026-12-28#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M003",
        "to": "2026-12-28#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M006",
        "to": "2026-12-28#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M029",
        "to": "2026-12-28#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M030",
        "to": "2026-12-28#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-27#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M007",
        "to": "2026-12-27#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M013",
        "to": "2026-12-27#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M017",
        "to": "2026-12-27#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M018",
        "to": "2026-12-27#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M020",
        "to": "2026-12-27#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M021",
        "to": "2026-12-27#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M022",
        "to": "2026-12-27#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-27#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M007",
        "to": "2026-12-27#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M016",
        "to": "2026-12-27#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M017",
        "to": "2026-12-27#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "P008",
        "to": "2026-12-27#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-27#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M010",
        "to": "2026-12-27#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M012",
        "to": "2026-12-27#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M013",
        "to": "2026-12-27#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M017",
        "to": "2026-12-27#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M018",
        "to": "2026-12-27#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-26#idea-1",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M009",
        "to": "2026-12-26#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M010",
        "to": "2026-12-26#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M012",
        "to": "2026-12-26#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M013",
        "to": "2026-12-26#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M014",
        "to": "2026-12-26#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-26#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M007",
        "to": "2026-12-26#idea-2",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M013",
        "to": "2026-12-26#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M014",
        "to": "2026-12-26#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M015",
        "to": "2026-12-26#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-26#idea-3",
        "kind": "inspires",
        "crossDay": true
      },
      {
        "from": "M010",
        "to": "2026-12-26#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M011",
        "to": "2026-12-26#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M012",
        "to": "2026-12-26#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M013",
        "to": "2026-12-26#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M014",
        "to": "2026-12-26#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M005",
        "to": "2026-12-25#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-25#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M007",
        "to": "2026-12-25#idea-1",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M001",
        "to": "2026-12-25#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M002",
        "to": "2026-12-25#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M003",
        "to": "2026-12-25#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-25#idea-2",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M001",
        "to": "2026-12-25#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M002",
        "to": "2026-12-25#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M006",
        "to": "2026-12-25#idea-3",
        "kind": "inspires",
        "crossDay": false
      },
      {
        "from": "M007",
        "to": "2026-12-25#idea-3",
        "kind": "inspires",
        "crossDay": false
      }
    ]
  }
};
