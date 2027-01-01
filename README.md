# 每日计算机论文 Idea 知识库
<img width="2537" height="1256" alt="image" src="https://github.com/user-attachments/assets/62662041-cc0b-4db2-812c-4ca169342d6e" />

本仓库用于持续沉淀每日阅读的 3 篇计算机论文，通过工作区 Skill [daily-paper-idea](./.agents/skills/daily-paper-idea/SKILL.md) 自动完成**深度调研 → 模块拆解 → 组合可行性诊断 → 跨日联想创新 → 持久化归档**，并提供零依赖的本地可视化网页与可运行实验原型。

---

## 当前知识库概览

| 维度 | 规模 | 说明 |
| :--- | :--- | :--- |
| 已收录论文 | **24 篇**（`P001`–`P024`） | 覆盖 CVPR / ICCV / NeurIPS / IJCV 视觉与异常检测 CCF-A 论文 |
| 可复用乐高模块 | **57 个**（`M001`–`M057`） | 含输入输出接口、核心痛点、即插即用度与前提假设 |
| 每日 Idea 报告 | **8 期 / 30 个 Idea** | `2026-12-25` 至 `2027-01-01`，含跨日联动与 Mermaid 架构图（Day 6 起每日 5 Idea） |
| 可运行原型 | **1 套**（`prototypes/s3od_diffdual`） | CPU 友好的 S3OD 候选 Mask 纠错渐进式消融框架 |

---

## 目录结构

```text
每日idea/
├── .agents/skills/daily-paper-idea/   # 核心 Skill 与固定排版模板
│   ├── SKILL.md                       # 完整工作流规范
│   └── references/
│       ├── paper-note-template.md     # 单篇论文深度笔记模板
│       └── daily-idea-template.md     # 每日 Idea 报告模板
├── knowledge-base/                    # 跨日持久化长期记忆
│   ├── index.md                       # 全部论文总索引（P001, P002, ...）
│   ├── module-bank.md                 # 可复用“乐高模块”总库（M001, M002, ...）
│   ├── idea-status.json               # 网页端记录的 Idea 实验状态、收藏与备注
│   └── papers/                        # 单篇论文深度笔记卡
├── daily-ideas/                       # 每日综合调研与创新 Idea 报告（YYYY-MM-DD.md）
├── pdfs/                              # 本地 PDF 原件目录（默认仅存本地，不入库）
├── prototypes/
│   └── s3od_diffdual/                 # S3OD DiffDual-Select (v1) -> JAFAR-DiffDual (v2) 原型
│       ├── requirements.txt           # Python 依赖列表
│       ├── outputs/                   # 合成干跑消融输出示例
│       └── README.md                  # 原型说明与 11 组消融对照表
├── scripts/                           # 零依赖数据构建与本地 HTTP 服务
│   ├── build-data.mjs                 # 将 Markdown 知识库解析为 web/data.json & data.js
│   └── serve.mjs                      # 本地预览服务（直开 PDF + 实时保存 Idea 状态）
├── web/                               # 浅/深双主题可视化知识库前端
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── data.json                      # 自动生成的结构化数据
│   └── data.js                        # 离线静态模式内置数据
├── 启动知识库.bat                      # Windows 双击一键启动可视化网页
├── package.json                       # Node.js 脚本入口（>=18，零外部依赖）
├── .gitattributes                     # 统一换行符（锁定 .bat 为 CRLF）
├── .gitignore                         # 排除本地大体积 PDF 与缓存文件
├── LICENSE                            # MIT License
└── README.md                          # 本说明文件
```

---

## 快速开始

### 1. 启动可视化知识库（零外部依赖，需要 Node.js 18+）

- **Windows 一键启动**：双击根目录的 **`启动知识库.bat`**，浏览器会自动打开 `http://127.0.0.1:4173`。
- **跨平台命令行启动**：
  ```bash
  # 启动并自动打开浏览器
  npm run open
  # 或仅启动本地服务
  node scripts/serve.mjs
  # 仅重新扫描 Markdown 并生成 web/data.json & web/data.js
  npm run build
  ```
- **静态离线预览**：直接用浏览器打开 `web/index.html`（已内置 `web/data.js`）。注：离线模式下无法实时写回 `idea-status.json` 或内嵌打开本地 PDF。

### 2. 运行 S3OD 渐进式消融原型（可选）

```bash
pip install -r prototypes/s3od_diffdual/requirements.txt
python -m unittest discover -s prototypes/s3od_diffdual -v
python prototypes/s3od_diffdual/run_ablation.py --mode demo --rerank-budget 0.10
```

更多接入 `.npz` 缓存与真实权重的说明请查看 [`prototypes/s3od_diffdual/README.md`](./prototypes/s3od_diffdual/README.md)。

---

## 每日使用方式

你只需要在对话中发送当天的 3 篇论文信息即可（支持混用）：

1. **直接发标题 / arXiv / OpenReview / GitHub 链接**：适合公开论文，省去手动下载步骤。
2. **上传 PDF 原件（拖入对话或放进 `pdfs/` 目录）**：适合付费墙、新录用未公开、或公式/架构图/实验表极其关键的论文。
3. **粘贴摘要或阅读笔记**：系统会结合你的内容并尝试补充联网调研。

---

## 跨日记忆如何运作？

即便新开对话，只要仍在当前工作区下，Skill 会自动执行：

1. **先查索引**：读取 `knowledge-base/index.md`、`knowledge-base/module-bank.md` 与 `knowledge-base/idea-status.json`（含你在网页端记录的复现状态、星标收藏与备注），避免全量塞入上下文导致变慢或遗漏重点。
2. **按需回读**：筛选 2–5 篇与今日论文互补或接口匹配的历史论文，精读其 `knowledge-base/papers/<ID>_*.md` 笔记卡。
3. **复利创新**：第 2 天起，每日报告会明确标出至少 1 个**跨日联动 Idea**（引用历史 `Pxxx` / `Mxxx`），同时严守“不硬凑缝合怪”原则，若今日 3 篇确实割裂会坦诚说明并转向跨日或单篇深挖。

---

## 本地可视化网页功能

- **每日 Idea 报告**：结构化卡片 + 可全屏缩放拖拽的 Mermaid 融合架构图 + 点击 `Pxxx`/`Mxxx` 徽章侧边浮窗速览。
- **我的收藏**：独立视图快速汇集所有已星标（Starred）的 Idea，支持按状态、关键词检索与排序。
- **实验进度留痕**：为每个 Idea 标记 `待验证 / 实验中 / 已验证 / 已放弃`、收藏星标及复现备注，自动落盘至 `knowledge-base/idea-status.json`，供后续对话中的 AI 读取。
- **论文知识库**：卡片/表格双视图、领域与完整度筛选、支持一键内嵌打开本地 `pdfs/` 原件或跳转官方原文链接。
- **乐高模块库 + 组合器**：勾选任意多个模块并输入目标痛点，一键复制结构化推演 Prompt 发回对话。
- **跨日知识图谱**：交互式查看 `论文 ↔ 模块 ↔ Idea` 演化连线（Day 2 起自动高亮跨日金色虚线），支持滚轮缩放与拖拽。
- **自动同步**：每次 AI 完成新论文入库后会自动执行 `node scripts/build-data.mjs`，你在网页点击左下角 **「刷新数据」** 即可立即看到最新内容。

---

## 关于本地 PDF 与版权说明

本仓库通过 `.gitignore` 默认**不上传** `pdfs/` 目录下的第三方会议 PDF 原件（当前约 105 MB，且随每日积累持续增长），以避免仓库体积膨胀和版权争议。

- 所有论文笔记卡均已保留官方论文原文链接（CVF Open Access / NeurIPS / 作者主页 / arXiv）及公开源码链接。
- 克隆仓库后，如需在本地网页中一键内嵌打开 PDF，只需将对应 PDF 文件放入 `pdfs/YYYY.MM.DD/` 目录并运行 `npm run build` 即可。
- 如你推往**私有仓库**且希望同步备份 PDF，可按需注释 `.gitignore` 中的 `pdfs/**/*.pdf` 行并配合 Git LFS 使用。
