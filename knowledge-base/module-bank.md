# 可复用“乐高模块”库（Reusable Module Bank）

> **维护规则**：
> - 模块编号全局唯一，严格按 `M001`, `M002`, `M003`, ... 递增。
> - 新增模块时，按核心功能归入下方对应分类表；若现有分类不适用，归入“五、其他跨领域机制”。
> - `即插即用度` 标注为 `高`（几乎零改动可插拔）、`中`（需轻量接口适配）、`低`（需重构训练管线或特定数据假设）。

---

## 一、模型架构与表征

| Module ID | 模块名称 | 来源论文 | 输入 -> 输出 | 解决的核心问题 | 即插即用度 | 前置假设/开销 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M001 | Noisy MLP Bottleneck（噪声瓶颈） | P001 | 8层编码器中间特征聚合 -> 带随机失活的瓶颈 Token 序列 | 将“重建”转化为“去噪恢复”，无需手工伪异常即可抑制恒等映射/过泛化 | 高 | 零额外参数；需与训练式解码器配合（默认 drop=0.2，Real-IAD 为 0.4） |
| M008 | Cost Aggregation & Target-Axis-Only Upsampling Head | P003 | 低分辨率代价体 C_att + 解码特征 -> 高分辨率精细代价体 C'' | 从粗 ViT Patch 代价体恢复细粒度定位，同时保护源轴匹配分布完整性 | 中 | 需有监督匹配数据训练 |
| M016 | Noise-Estimated Positional Bias Orthogonal Projection（噪声子空间位置偏差正交投影） | P007 | 冻结 ViT 密集特征 F + 单张高斯噪声图 -> 去偏特征 F̃ | 仅用 1 张噪声图 SVD 提取位置偏差子空间并正交剔除，消除跨图同位置误匹配 | 高 | DINOv3 显著有效（s=500），DINOv2 偏差较弱；固定位置有语义（如光伏栅线）时不可全量替换原特征 |
| M018 | SFT-Modulated RoPE Value-Free Cross-Attention Upsampler（SFT 调制无 Value 交叉注意力上采样器） | P008 | 高清原图 I + 低清特征 F_lr + 目标网格 -> 高分辨率对齐特征 F̂_HR | 无 Value 投影凸组合保留原 VFM 度量空间，利用原图边缘消除边界混叠 | 高 | 仅 0.7M 参数；A100 上采样前向 56² 为 4.0ms/0.6GB，448² 为 94.0ms/7.7GB；强依赖 RoPE（勿先去偏） |
| M024 | Attention QV-Proj LoRA + Confidence-Aware Anomaly Decoder（VFM 内部 LoRA 适配与置信度感知解码器） | P010 | 单张待测图 I -> 异常图 M_o + 置信度图 c + 图像分 A_o | 在 ViT Q/V/Proj 注入 LoRA(r=64) 演进内部表征并同时预测置信度，支持零样本推理 | 高 | 公开权重免训练推理 A100 约 20.5ms；KSDD 存在高 P-AUROC/低 P-F1 阈值敏感风险，须与正常库校准融合 |
| M033 | Residual-Feature Learnable KV-Subtraction Projector（残差特征可学习 KV 减法注意力投影器） | P014 | 多层残差特征 r^l -> 高判别异常表征 z^l | 以 Nr=2048 可学习参考向量作 K/V、输入作 Q 做单层交叉注意力后减法残差剥离正常分布 | 高 | DINOv2-B 版 21.3M 参数/137.7G FLOPs（224²）；公开权重绑死 DINOv2-B 不可直接用于 S/14 缓存 |
| M036 | Single-Image INP Extractor & Coherence Loss（单图内在正常原型提取器与一致性约束） | P015 | 多层 Patch 特征 F_Q -> M=6 个内在原型 P 与距离图 d_i | 少量可学习 Query 从待测图自身聚合主流正常纹理，并由最近原型余弦均值防吸入异常 | 高 | 隐含局部异常假设；遇大面积/重复缺陷或同分布逻辑异常易将异常吸入原型，须外部锚定 |
| M041 | Compound Orthogonal Abnormality Prompt Bank（正常锚定复合正交异常提示库 CAP） | P017 | 共享正常 token V + K=10 组异常偏移 token -> 原型化细粒度异常嵌入 F_a 与正交损失 L_oc | 以共享正常基底叠加正交细粒度异常偏离并取平均原型，打破单一粗提示的同质化瓶颈 | 高 | 需辅助集监督微调提示；Table 3 显示单加 CAP 在工业 PRO 微跌（84.8→83.9），须与 M042 联用 |
| M043 | ISD-IAD Planar Normalizing Flow Prompt Sampler（图相关/无关解耦平面流提示采样器） | P018 | 全局图特征 x + 自由状态向量 -> R 组多样提示嵌入与 ELBO 正则 L_p | 10 层可逆平面流解耦建模动态上下文与静态状态分布并 MC 采样，防辅助类过拟合 | 高 | RTX 3090 下 R=10 实测 388.5 ms/图；采样波动能否预测误判属待验证假设（原文未证） |
| M053 | Prototype-Residual Consensus Prompt Generator（原型残差显著性与 Top-k 组内共识提示生成器 CPG） | P023 | 冻结编码器多尺度特征 E_s + 可学习显著种子 -> 4 阶段显著图 M_s 与组内共识提示 P_Co | 通过软分配原型残差聚类生成免外部 SOD 监督的显著图，再筛 Top-k 代表种子作动态卷积核映射回特征 | 高 | 假设组内图像共享同一目标/正常背景分布；混入大量相同异常时会污染共识种子 |
| M055 | Frozen DINOv2 + 2 Vision Blocks + `[CLS; avg-patch]` Alignment（冻结 DINOv2 双块适配与全局局部拼接对齐 `dino.txt`） | P024 | 图像 I + 开放文本提示词集 Q -> 全局向量 g (2D) + 稠密补丁向量 f'_p (D) + 文本向量 T_q (2D) | 冻结 DINOv2 顶加 2 层可训练块适配域偏移，拼接 `[CLS; avg-patch]` 对齐文本并免 MaskCLIP 做稠密分割 | 高 | 官方已集成 `torch.hub`；权重绑定 ViT-L/14（不互通 S/14 缓存），冻结视觉略降文本编码器质量 |

---

## 二、注意力与高效推理

| Module ID | 模块名称 | 来源论文 | 输入 -> 输出 | 解决的核心问题 | 即插即用度 | 前置假设/开销 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M002 | Unfocused Linear Attention Decoder（失焦线性注意力解码器） | P001 | 瓶颈 Token (N×d) -> 恢复后的多层 Token (N×d) | 反向利用线性注意力“无法局部聚焦”的副效应强迫全局上下文恢复，复杂度降至 O(Nd²) | 高 | 需正常数据训练；高度随机局部纹理可能抬高正常误差 |
| M007 | Pre-Softmax Reciprocal Cross-Attention Cost Volume（未归一化双向互惠代价体） | P003 | 图像对 (I_t, I_s) 或相似度矩阵 -> 双向互惠代价体 C' 与对应流 | 规避 Softmax 单向归一化破坏对称性，精准提取跨视图/双向互惠几何对应 | 高 | 完整 CroCo-v2 版隐含同物理场景假设（RTX 3090 224² 约 100.5 ms/对, 1.61 GB） |
| M020 | Scope-Restricted Correlation Masking（区域作用域相关掩膜 SR） | P009 | 区域 Mask 集 M (含未分割区 m_0) + 相似度矩阵 S -> 作用域 E 与 Masked Softmax 注意力 | 聚类合并区域后构造块对角交互掩膜切断跨类污染；Table 3 证实可即插即用 | 高 | 工业微缺陷须改为异常分门控软约束，避免抹平细裂纹；低分辨率 Mask 存在量化误差 |
| M021 | DINO Q+K Masked Correlation Reconstruction（DINO Q+K 低温掩膜相关性重构 VR） | P009 | DINO 末层 (Q_D, K_D) + 作用域 E -> 低温锐化相关性注意力 Attn | 用 DINO 的 Q_D+K_D 余弦相似度替换噪声大的 CLIP 注意力（τ=0.25） | 高 | DINO-S 亦达 74.3/43.9 近乎持平 B/8；若主干已有 DINOv2 可直接复用其 Q/K |
| M028 | Dual-Source Self-Attention + Latent AdaIN Texture Preservation（双源注意力与潜空间 AdaIN 纹理保真 TP） | P011 | 生成潜变量/KV + 正常背景潜变量/KV + 掩膜 m -> 无缝融合潜变量 | 去噪后期注入正常背景 KV 并做 Masked AdaIN 色调纹理对齐，消除人工贴片痕迹 | 高 | 完整扩散版依赖 DDIM Inversion 缓存；非扩散场景可迁移为局部均值方差/频域纹理融合 |
| M032 | Sequential Coreset Sampling Dual-Bank + Loose Similarity（SCS 顺序核心集双库与宽松相似度 LS） | P013 | 流式 Patch 特征 F_test + 双记忆库 (M_F, M_S) -> 定长双库与校准相似度 | 按前序最大余弦去冗余维持槽位稳定，再按 Top-Y%（1%）分位归一化截断补偿余弦连乘衰减 | 高 | RTX 3090 下 N_I,max=1000 仅 4520 MB/61.2 ms；Y% 过大（>2%）易拉低异常对比度 |
| M037 | Residual-Free ReLU INP-Guided Decoder（去残差 ReLU 原型引导线性复杂度解码器） | P015 | 上层特征 f_D^(l-1) + 原型 P -> 重建特征 f_D^l | 将 K/V 锁死在 M=6 个正常原型上并移除首条残差连接、启用 ReLU 注意力，根除恒等映射 | 高 | 较标准自注意力 MACs 降 130.7×、K/V/A 显存降 ~128×；可直接替换 P001 M002 解码器 |
| M039 | Sparse Probability Simplex Dictionary Lookup（概率单纯形稀疏字典查询 SPM / Sparsemax） | P016 | 查询特征 x_q + 正常字典特征 (F_K, F_V) -> 稀疏权重 ŵ、活跃支持数 t*、重建特征 x_r | 按 Algorithm 1 求解单纯形投影置零无关背景，允许少数相关正常 Patch 凸组合重建当前块 | 高 | 零参数可直接接入冻结 DINOv2 缓存；高参考量下须温度缩放 z 防过稠密或退化为 1-NN |
| M044 | Residual Cross-Modal Attention Text-to-Patch Refiner（残差跨模态注意力对齐模块 RCA） | P018 | 动态文本嵌入 Z^t + Patch 特征 F^I -> 精化文本嵌入 F^t | 以动态采样文本作 Query、局部视觉特征作 K/V 做残差交叉注意力，桥接双模态细粒度对齐 | 高 | 极轻量单层注意力；Table 2 移除后 MVTec P-AUROC 跌 2.1、P-AP 跌 2.2 |
| M050 | Intra-Image VPK Feature-Gated Encoder + Connected-Region Pooling（图内视觉先验软门控与连通域池化 VLPF） | P021 | 图内 Patch 特征 F_patch + 中间层激活 -> 重加权编码特征与区域精化特征 | 用 Top-m_k 自相似补值定位可疑区并以 1.2/0.8 温和门控中间层，再与文本掩膜交集做连通域池化 | 高 | 免训练版 VLPF* 可直接插拔提升 MuSc P-F1 +0.8%；反相可作 INP 抗污染屏蔽门控 |
| M054 | Consensus-Modulated FFT Visual Prompt Disperser（共识调制 FFT 高频视觉提示分发器 CPD） | P023 | 嵌入提示 P_Em + FFT 高频提示 P_Hand + 共识提示 P_Co -> 分层视觉共识提示 P_S^n | 共识提示加性注入嵌入与 FFT 高频特征并通道拼接，再以 Adaptive MLP 早注冻结编码层 | 高 | 全套 VCP 仅 4.94M/19.02MB（r=8 版 3.34M）；纹理密集场景高频能量须与正常共识交叉约束 |

---

## 三、训练策略与目标函数

| Module ID | 模块名称 | 来源论文 | 输入 -> 输出 | 解决的核心问题 | 即插即用度 | 前置假设/开销 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M003 | Loose Group-to-Group Reconstruction + Hard-Mining Global Cosine Loss | P001 | 编码器/解码器 8 层特征图 -> 标量训练损失 / 2组余弦异常图 | 放宽层间逐层对齐并缩放批内易重建点梯度至 0.1×，加大解码器模仿难度 | 中 | 适用于柱状同构 ViT 层；**必须与 M001（NB）联用**，单独用反而掉点 |
| M010 | IoU-Gated Self-Denoising Distillation（IoU 门控自去噪蒸馏头 UnionSeg） | P004 | 图像 / 冻结 DINO ViT-S/8 特征 -> 连续前景置信度图 U_seg^s ∈ (0,1) 与二值 Mask | 用单层 1×1 卷积 + IoU 门控动态自纠错标签蒸馏慢速图割集成，兼得高精确率与极速推理 | 高 | Table 6 实测 125 FPS（比 UnionCut 快 1250×）；可复用已训练权重，DUTS-TR 蒸馏仅 600 iter |
| M019 | Resolution-Agnostic Downsampled-Input Self-Supervision（分辨率无关下采样自监督蒸馏目标） | P008 | 成对图像 (I_low, I) + 冻结基础模型 VFM -> Cosine + L2 特征蒸馏损失 | 无需下游标注或高清伪标签即可训练通用特征上采样器，支持极端倍率外推（8²→896²） | 高 | 公开权重可免训练复用；垂直工业域微调时须警惕高频噪声伪边界 |
| M025 | Self-Predicted Confidence-Weighted Pixel Loss（自预测置信度加权像素损失） | P010 | (M_o, M_GT) + 解码器置信度图 c -> 标量分割损失 L_seg | 按 L_base·(1+e^c) - αlog(1+e^c) 自动降权模糊/噪声合成掩膜像素（α=0.1, β=5） | 高 | 需解码器多输出 1 通道 c；Table 5 单独贡献 P-AUROC +2.0 / P-F1 +6.3 |
| M026 | Sinkhorn Optimal-Transport Defect Feature Alignment（Sinkhorn 最优传输缺陷特征对齐 FA） | P011 | 参考缺陷特征集 V^ref + 生成缺陷特征集 V^gen -> 可微传输能量 L_FA | 替代均值余弦相似度保留不同形状掩膜下的细粒度结构分布（Table 6 Acc +12.92） | 中 | 开销随掩膜 token 数二次增长；需先局部裁剪放大处理极小缺陷 |
| M029 | IQR-Saturated Soft Confident Learning Weighting（IQR 饱和反比样本软降权） | P012 | 每样本异常分 a_θ(x_i) + 样本损失 -> 权重 w_i ∈ (0,1] 与加权损失 | 基于 IQR 阈值 t=Q3+κ(Q3-Q1) 动态压低可疑/边界/不确定标注样本梯度 | 高 | 开销极低，可直接处理 ELPV 0.333/0.666 标注；宽分布正常纹理建议设权重下界防误报 |
| M030 | Loss-Covariance Adaptive Regularization + MAML Outer Loop（损失协方差自适应正则与元学习稳定器） | P012 | 互斥任务损失 (L_train, L_val) -> 自适应 L2 系数 λ(Σ) 与外环更新 | 以 det(Σ) 衡量训练-验证波动并增强 L2 正则，避免对软权重自证实过拟合 | 中 | 完整版需划分互斥任务并双层更新（Table 5 移除掉点 2.4）；轻量版可仅保留定期验证集正则 |
| M034 | Center-Shifted Angle + One-Sided Pseudo-Huber Norm Contrastive Pretraining（中心平移角度与单边范数对比目标） | P014 | 带正常/异常掩膜的多层特征 -> 对比损失与无参 FeatureNorm 分数 | 减正常中心算角度对比并配合超球单边收缩/推出（r=0.4, Δr=0.75），支持直接取 L2 范数打分 | 中 | 预训练须冻结主干（解冻即崩塌）且需大规模掩膜异常数据；公开权重可直接推理 |
| M038 | Relative-Error Soft Mining Loss（相对重建误差连续软挖掘损失） | P015 | 编码/解码特征 (f_Q^l, f_D^l) -> 温度幂次重加权余弦损失 L_sm | 按 w^l=(M^l/u(M^l))^γ（γ=3.0）连续放大难重建正常区域梯度，收窄正常与异常分布重叠 | 高 | 纯损失函数替换，升级 P001 M003 硬阈值 0.1× 缩放；须搭配防恒等映射瓶颈/解码器 |
| M040 | Self-Supervised Q/K/V Dictionary Generators + CQC/TAC Regularization（自监督字典生成器与防过重建正则） | P016 | 正常参考图 + 合成异常查询图 -> 自适应 (F_Q, F_K, F_V) 与防过重建损失 | g_Q/g_K/g_V（Value 带残差）配合对比查询 L_CQC 与正常文本对齐 L_TAC 阻止异常被过度重建 | 中 | 完整版 30 epochs（RTX 3090 bs=24）；无 CLIP 场景可独立拔出 L_CQC 防过重建 |
| M042 | Null-Regularized Top-M Patch Abnormality Prior（正常置零正则的 Top-M 块异常先验 DAP） | P017 | 待测图 Top-M 最可疑 Patch p_x -> 样本级异常偏移 Ω_x + 置零损失 L_prior | 仅从 Top-M 高分局部块提取样本先验注入异常提示，并逼迫正常图输出零向量防噪声污染 | 高 | 需图像级正常/异常标签施加 L_prior（Table 3 移除后工业 PRO 跌 1.2） |
| M051 | Coarse-to-Fine Cosine-Annealed Gaussian RBF Correspondence Loss（由粗到细余弦退火高斯 RBF 对应损失） | P022 | 源描述子 + 目标稠密特征图 + GT 坐标 + 训练进度 t/T -> 分布匹配交叉熵损失 L_sup | 用高斯 RBF 分布交叉熵取代易在多峰下过平滑的 soft-argmax L2，σ 余弦退火（3→1）兼顾粗对齐与亚 Patch 精度 | 高 | 仅训练期使用（不改推理结构）；10 epochs, bs=16, Adam lr=1e-4 |

---

## 四、数据、对齐、Agent 与系统

| Module ID | 模块名称 | 来源论文 | 输入 -> 输出 | 解决的核心问题 | 即插即用度 | 前置假设/开销 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M004 | Match-of-Thought（MoT 思维匹配规则生成） | P002 | 少量正常图 + 约束文本 -> 兴趣词表（含背景）+ 组合匹配规则 | 将高层逻辑规划与测试期视觉检测解耦，规避直接用 LMM 推理产生的计数/空间幻觉 | 高 | 需领域对象可被自然语言明确描述；离线一次性调用 GPT-4V |
| M012 | Heuristic-Pruned Bottom-Up Pairwise Mask Tournament（启发式初筛 + 自底向上成对锦标赛选模 SMS） | P005 | 原图 I + 候选 Mask 集合 + 相似度图 sim_i -> 最终优选 Mask m̂ | 以自相似相关性加边界接触率初筛 Top-K，再自底向上成对比较，减少多候选一次选择幻觉 | 高 | 排序框架与裁判解耦；原版 Qwen2.5-VL-7B 耗时 30.59s/图（17.90 GB），轻量部署需换用视觉双证据打分器 |
| M023 | 3-Stage Synthetic Generator + DINOv2 Feature-Diff Filter（三阶段缺陷合成与特征差分质检过滤器） | P010 | 成对图 (I, I_a) + 冻结 DINOv2 -> 过滤后异常图与二值 Mask M | 计算成对 DINOv2 余弦距离 max(M_d)>T (T=0.3) 自动剔除约 30% 失效样本并提取 Mask | 高 | 过滤器可独立脱离 FLUX 接入任意合成流；Table 5 移除后 P-AUC 暴跌 14.6 点 |
| M046 | OPTICS + Farthest Hard-Normal Prototype Compression（OPTICS 密度中心 + 困难正常边界压缩 PTS） | P019 | 逐位置原始正常模板集 + 预算 K -> K 张代表模板 | 先用 OPTICS 保留高密度简单正常中心，再用最大总余弦距离贪心补齐边界困难正常原型 | 高 | 离线压缩提速 5.5×（26.1 FPS）；强假设模板库无污染，脏库下须前置 P020 M047/M048 |
| M047 | Reflective-Symmetry Class Cardinality Predictor & Elbow Tail Sampler（反射对称类规模预测与肘部长尾采样器 TailSampler） | P020 | 无标签训练图全局嵌入 {e_i} -> 估计类规模 κ_i 与长尾样本集 S_tail | 半角 p=85% 自适应半径 + 邻域的邻域众数估计 κ_i，经 Elbow 截断无监督挑出罕见正常类/批次 | 高 | 零训练纯几何计算；依赖全局嵌入对类/风格的可分性（Sec. 7），可迁移至参数化抗噪加权 |
| M048 | Noise-Denoised Head + Protected Tail Dual-Path Coreset Bank（去噪头类 + 保护尾类双路径记忆库） | P020 | 全量 Patch 特征 P + 长尾子集 S_tail -> 抗噪且均衡记忆库 | 对高频头类做 LOF 离群清洗，同时绕过清洗保护 S_tail 独立核心集并取并集，破解降噪即杀尾 | 高 | 假设长尾类以正常为主；高噪声下偶有严重缺陷误入 S_tail 需二次置信审核 |
| M052 | MNN-Delaunay Flow Anchoring Dense Self-Distillation（MNN+Delaunay 逐三角仿射稠密流与 BIC 锚定自蒸馏） | P022 | EMA 教师特征 (F_s^T, F_t^T) + 稀疏锚点 E +（可选）前景掩膜/框 -> 稠密伪对应集 P_self 与 L_self | MNN 叠加稀疏锚点做 Delaunay 分段仿射稠密流，经 k=15 过聚类与 BIC 合并并按锚点对筛选一致运动簇自蒸馏 | 中 | 无需 3D 模板或深度先验；外挂 Geo-SC 可提 SPair-U +6.5，但核心滤噪仍依赖成对锚点 |
| M056 | Dual-Modality Text-Frequency ∩ Hierarchical-Image-Cluster Curation（文本频次×层级视觉聚类双模态数据筛选） | P024 | 大规模原始图文对池 LVTD-2.3B -> 均衡高信息图文子集 (650M/epoch) | 取 MetaCLIP 文本平衡（900M）与 3 级层级 k-means 视觉聚类平衡（1.5B）之交集，同时消除双模态长尾偏差 | 中 | 全量运行需大算力离线聚类；轻量化平衡原则可直接迁入工业图文/合成样本池构建 |

---

## 五、其他跨领域机制

| Module ID | 模块名称 | 来源论文 | 输入 -> 输出 | 解决的核心问题 | 即插即用度 | 前置假设/开销 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| M005 | Interest-Granularity Hungarian Bipartite Matcher | P002 | 查询图区域特征集 P, 正常库特征集 Q -> 最小权匹配平均距离 s_in | 用匈牙利算法重述区域集合匹配，同时兼顾结构与组成/数量逻辑异常 | 中 | 默认依赖 SAM+CLIP 开放词表分割；无语义纹理可改用超像素/邻域集合 |
| M006 | Validation-Statistics Z-Score + Sigmoid Score Calibration | P002 | 多分支原始异常分 + 正常验证集 -> 对齐到 (0,1) 的标准化分 | 统一异构检测分支（如检索/重建/区域）量纲；原 max 为 OR 门，抑噪需改为门控加权 | 高 | 需干净的正常验证集统计无偏均值与标准差 (μ, σ) |
| M009 | Unit-Voter Min-Cut Ensemble Foreground Union（全 Patch 种子图割集成前景先验） | P004 | 冻结 DINO 最后层 Key 特征 (28×28×d) -> 连续前景热图 H / 二值 Mask U_cut | 以全部 784 个 Patch 为种子并行运行 min-cut 弱分类器投票聚合反转，取代脆弱启发式前景先验 | 高 | Table 6 实测 0.1 FPS（~10 s/图），仅适合小规模 dev 对照；依赖显著前景物体假设 |
| M011 | Feature-Coherence Part Composition（特征一致性迭代部件整合 PC） | P005 | Patch 特征 X + 初始聚类二值图 Y_c -> 收敛的软/二值对象区域图 | 按距前背景质心 L2 距离差迭代软更新，最小化类内紧致度减类间分离度能量，合并碎片化目标部件 | 高 | 无训练、DINOv2 PCA-16 后迭代收敛快；易受初始背景簇噪声影响，可与外部环境锚点结合 |
| M013 | Global-to-Local Background Prototype Retrieval（全局到局部背景原型检索 G2L） | P006 | 查询图 Patch 特征 F + 外部环境库 (P^g, P^l) -> 粗/精背景相似度图与 Mask | 先用 Top-N 全局原型初筛，再以粗掩膜池化特征检索 Top-K 风格匹配子库做局部细检，平衡精度与效率 | 高 | 可直接复用公开环境图像或替换为真实正常样本库，无需重跑 48GB DiffPro（检索约 12GB） |
| M014 | Contrastive Self-Retrieval Refinement（图内前背景对比自检索 SR） | P006 | 查询图特征 F + 外部粗背景 Mask M_1 -> 对比相似度图 S^s 与精修 Mask M_2 | 用外部掩膜在图内池化背景与前景原型并取余弦差值，弥合外部原型库与真实目标图间的分布域偏移 | 高 | 零额外参数纯矩阵运算；隐含图内同时存在前景与背景假设，纯正常图易放大纹理涨落 |
| M015 | KDE-AT Bimodal Inter-Peak Adaptive Thresholding（核密度估计双峰谷底自适应阈值） | P006 | 一维相似度分布 S -> 逐图自适应二值化阈值 τ* | 高斯 KDE（Scott 带宽）拟合密度曲线并取双峰谷底极小值，消除全局固定阈值超参搜索 | 中 | 强依赖前背景共存的双峰分布假设；纯正常工业图（单峰）下失效，须改用 M006 Z-Score |
| M017 | Dual-Space Multiplicative Cluster Aggregation（双空间乘法簇聚合与反向近邻定位） | P007 | 原始特征 F^t + 去偏特征 (F̃^t, F̃^r) + 参考掩膜 M^r -> 聚合后目标 Mask | 原特征凝聚聚类（τ=0.6）保内聚，去偏特征反向近邻滤背景，以 S_k = s_cross × s_intra 乘法融合（α=0.2） | 高 | 无需 SAM2，可作纹理区域提议；强跨图匹配前提下表现最佳 |
| M022 | Mask-Guided Intra-Region Mode Purification（掩膜内众数投票修正 MC） | P009 | 粗预测图 pred + 区域 Mask M -> 区域一致预测图 | 对每个分割区域 m_i (i>0) 执行众数投票消除碎片化噪声 | 高 | 仅适合自然语义分割；工业微缺陷检测下会直接抹除极细裂纹，必须禁用或改为软平滑 |
| M027 | Adaptive Anomaly Mask Unchanged-Region Guidance（自适应遗漏缺陷掩膜引导 AAM） | P011 | 正常图 x^n + 中间生成图 x_t^gen + 掩膜 m^gen -> 遗漏子掩膜 m_t^aam 与 L_AAM | 像素差分定位掩膜内尚未变化的小/窄漏生区并追加对齐梯度（Table 6 P-AUC +0.8） | 中 | 仅去噪前 3/5 步开启防伪影；思想可迁入合成损失中强化弱响应细裂纹区域 |
| M031 | Cross-Image Top-X% Support Rarity Scorer（跨图独立支持度 Top-X% 稀有度评分） | P013 | 查询 Patch 特征 + 逐图分桶参考库 {F_i} -> 稀有度异常分 ∈ (0,1) | 对每张独立参考图取最大余弦相似度得向量 s_m，取 Top-X%（30%）均值并取反衡量跨图共支持度 | 高 | 纯矩阵运算可直接接入 DINOv2 缓存；罕见正常批次若用全局 X% 易误伤，宜先按风格分桶 |
| M035 | Grid-Codebook KL Semantic-Aligned Reference Matcher（网格码本 KL 语义对齐参考检索） | P014 | 待测图 I + 正常参考库 {I_i} -> Top-K 对齐参考图索引 | ResNet-18 一层特征分 5×5 网格聚 5 类建直方图，用块内最大 KL 散度均值检索对齐参考 | 高 | 仅约 0.1 GFLOPs，正常直方图可离线缓存；在形态变异大的工业图上缓解 8-shot 随机参考敏感 |
| M045 | Affine-Invariant Bidirectional Template Mutual Matching（仿射不变双向模板互匹配 ATMM） | P019 | 多层查询特征 + 模板库 + 局部窗 n×m -> 前/反向及融合异常图 | 在局部 Patch 窗内执行 Q→T（结构/仿射）与 T→Q（缺件/逻辑）逐点双向最小余弦距离融合 | 高 | 免训练且支持热更新；原生 ViT 特征下 PRO 偏低（Table 12 仅 88.7%），需配高清上采样 |
| M049 | Class-Token Balanced Global Prototype Retrieval（类 Token 置信平衡全局原型检索 ICTR） | P021 | 查询 ([CLS], Patch) + 参考库 ([CLS], Patch) -> 平衡权重、原型与双残差异常分 | 按参考与查询相似度减去参考间最小余弦偏置赋权，再稀疏融合原型与 1-NN 双残差打分 | 高 | 完全免训练、可直接接入 DINOv2 缓存；硬阈值 λ 跨域敏感（0.64 vs 0.72），宜替为 M039 |
| M057 | Non-Rectangular Multi-Scale Sliding-Window + K-Means Segmentation Smoothing（非矩形多尺度滑窗与 K-Means 语义平滑推理） | P024 | 高分辨率原图 I + 冻结 dino.txt 模型 + 类别文本 -> 高分辨率密集分割图 | ~800 次非矩形多尺度裁剪（1%/10%/100% 面积，40 visits/px）聚合特征后再以 k=32 聚类中心零样本打标 | 高 | 单张 A100 耗时约 10s/图，不适于在线质检；追求速度应替换为 P008 M018 JAFAR |
