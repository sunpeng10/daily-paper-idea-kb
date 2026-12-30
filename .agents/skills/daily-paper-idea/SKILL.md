---
name: daily-paper-idea
description: >-
  Use this skill when the user shares daily computer science papers (titles,
  arXiv/OpenReview/GitHub links, abstracts, notes, or local PDFs) and wants
  deep research, reusable module extraction, anti-forcing combination diagnosis,
  cross-day ideation leveraging the persistent knowledge base, and formatted
  daily idea reports saved to this workspace.
---

# Daily Paper Idea（每日计算机论文调研与跨日创新工作流）

本 Skill 用于维护可持续跨天积累的计算机论文知识库，并将每日输入的 3 篇论文转化为**经过严格验证、可追溯、非硬凑**的模块拆解笔记与跨日创新 Idea 报告。

---

## 目录与数据约定

- `knowledge-base/index.md`：全部历史论文总索引（编号 `P001`, `P002`, ...）。
- `knowledge-base/module-bank.md`：跨论文可复用“乐高模块”总库（编号 `M001`, `M002`, ...）。
- `knowledge-base/idea-status.json`：网页端记录的 Idea 实验进度（`pending` / `running` / `validated` / `rejected`）、收藏与复现备注。
- `knowledge-base/papers/<ID>_<YYYY-MM-DD>_<short-slug>.md`：单篇论文深度笔记卡。
- `daily-ideas/YYYY-MM-DD.md`：每日综合调研与创新 Idea 报告（同日多次提交使用 `YYYY-MM-DD_batch2.md` 等后缀）。
- `pdfs/`：用户存放本地 PDF 原件的目录。
- `web/` 与 `scripts/`：零依赖本地可视化网页与数据构建服务（`node scripts/build-data.mjs` 同步刷新 `web/data.json` 与 `web/data.js`）。

---

## 标准执行流程

### 阶段 0：资料获取与信息可信度分级（Source Intake）

支持以下三种输入方式，按可靠程度处理：

1. **本地 PDF 原件**（`pdfs/` 目录或用户直接提供的路径）：
   - 使用 `read_file` 配合 `DocumentOptions`（`ContentLayers: ["page_text"]`）分段读取正文。
   - 对核心方法架构图、关键公式推导页、主实验/消融实验表，**必须**补充使用 `ContentLayers: ["page_image"]`（按需设为 `medium` 或 `high`）进行视觉核对，避免遗漏公式符号、数据流箭头或表格脚注。
2. **公开链接或论文标题**（arXiv / OpenReview / 官方 GitHub / 项目主页）：
   - 使用 `search_web` 检索 arXiv HTML 版、OpenReview 讨论与评审意见、官方代码仓库及作者博客。
   - 若涉及需要浏览或交互读取的页面且无法通过检索直接获得全文细节，可借助浏览器能力查看公开页面；若目标受付费墙、登录或反爬限制无法获取，如实记录受限原因，不猜测未读内容。
3. **用户粘贴的摘要 / 笔记片段**：
   - 直接纳入解析，并同时尝试通过 `search_web` 补充公开背景、代码和相关评述。

**严格真实性与分级规则：**
- **严禁编造**未直接读到的公式、超参数、模块实现细节或实验数值。
- 每篇论文必须标注唯一的信息覆盖等级（`source_fidelity`）：
  - `Full PDF`：已读取 PDF 原文并核对关键图表/公式。
  - `Web Full-Text & Code`：已读取公开 HTML 全文 / OpenReview / 官方代码仓库。
  - `Abstract/Secondary（建议补传 PDF）`：仅获取摘要、二手解读或残缺片段，缺少核心方法细节或消融数据；必须在最终回复中明确提醒用户补传该篇 PDF。

---

### 阶段 1：唤醒长期记忆（Load Persistent Knowledge Base）

每次处理新论文前，**必须先执行记忆加载**：

1. 使用 `read_file` 读取 `knowledge-base/index.md` 与 `knowledge-base/module-bank.md`。
   - 若 `knowledge-base/idea-status.json` 存在且非空，一并读取用户在网页端标记的历史 Idea 状态与复现备注，优先围绕标记为 `running` / `validated` 的方向深化推进，并避开已被用户验证失败（`rejected`）的路径。
2. 记录当前已有的最大 `Pxxx` 与 `Mxxx` 编号，确保新条目严格递增、绝不重号或跳号。
3. 若知识库非空，从以下 3 个维度筛选 **2–5 篇**最相关的历史论文与若干相关模块：
   - 问题域或任务场景相近/上下游衔接；
   - 历史论文遗留的“未解局限”可被今日论文的新机制解决（或反向互补）；
   - 输入/输出表征接口匹配、具备直接插拔迁移潜力。
4. 按需使用 `read_file` 精读这 2–5 篇历史论文的 `knowledge-base/papers/<ID>_*.md` 详情卡，**不要**一次性全量加载整个 `papers/` 目录，以保持上下文清晰与跨日联动精度。

---

### 阶段 2：单篇深度拆解与模块化存档

1. 读取单篇论文笔记模板：[paper-note-template.md](./references/paper-note-template.md)。
2. 分配递增编号（`P001`, `P002`, ...），为今日每篇论文创建详情笔记：
   `knowledge-base/papers/<ID>_<YYYY-MM-DD>_<short-slug>.md`
   （`<short-slug>` 使用小写英文与连字符，简明易读）。
3. 拆解重点（以“后续可被组合复用”为核心视角）：
   - **核心痛点**：作者到底解决了现有范式的什么本质瓶颈。
   - **可复用“乐高模块”清单**：明确 `输入 -> 核心机制 -> 输出` 接口、即插即用度（高/中/低）、依赖假设与额外计算/显存开销。每提炼一个高价值模块，分配递增编号 `Mxxx`。
   - **关键消融结论**：哪些组件带来主要增益，哪些只是边际锦上添花或特定数据分布下有效。
   - **未解局限（未来挂钩点）**：明确写出这篇论文还没解决的问题，供未来几天的论文自动对齐和补强。

---

### 阶段 3：组合可行性诊断与跨日创新（Anti-Forcing 原则）

**严禁为了凑数而硬拼“A+B 缝合怪”！**

0. **独立审视与去锚定原则**：用户粘贴的导读、摘要或外部整理的初步想法（如 Codex 整理的 2 个 Idea）**仅作为背景参考，绝不作为思维上限**。必须基于已核实的 PDF 原文和历史知识库独立思考——要么对导读想法做更深的技术批判与耦合升级，要么主动跳出导读框架发散出全新的组合与视角。
1. **先诊断，后组合**：对今日 3 篇给出诚实的整体与逐对评级：
   - `强互补（可直接组合）`：痛点首尾相接，接口兼容，预期产生实质性协同增益。
   - `局部模块可迁移`：整体任务不同，但某 1–2 个通用模块可无痛或轻量改造后迁入。
   - `底层思想可类比`：数学结构、优化视角或设计哲学相通，可跨领域迁移灵感。
   - `领域割裂（不建议硬拼）`：强行拼接缺乏合理性，明确说明原因，并转向“跨日联动历史库”或“单篇深挖延伸”。
2. **产出 5 个分层互补的高价值创新 Idea（兼顾贴身落地与自由发散）**：
   - **Idea 1（近程快验证 · 现有实验优先）** `[现有基线快验证]`：紧贴用户当前已有的基线/缓存与算力边界，追求最低成本、最快可跑通的 MVP 消融验证。
   - **Idea 2（跨日深化 · 进阶耦合重构）** `[跨日联动]`：显式复用历史论文/模块（`Pxxx`/`Mxxx`，优先呼应网页端已收藏 `★` 的方向），允许深度模块改写或升级基线。
   - **Idea 3（跳出导读 · 新基线探索）** `[跳出导读 | 新基线探索]`：刻意脱离用户导读中的既有思路，挖掘“用户目前还没做过基础实验、但方法论与组合价值极高”的方向，并明确披露新建基线成本。
   - **Idea 4（跨日自由碰撞 · 纯学术顶会视角）** `[自由发散 | 顶会潜力]`：不受用户当前项目/现有基线限制，在今日论文与整个历史 `module-bank.md` 中寻找上限最高的新耦合或范式跃迁。
   - **Idea 5（反直觉突破 / 跨领域迁移）** `[反直觉突破 | 跨界迁移]`：挑战默认假设、反转建模视角，或将机制跨子领域迁移（例如分割/对应/元学习 ↔ 异常检测），开辟新的研究切口。
   - **跨日复用要求**：**第 2 天及以后**，这 5 个 Idea 中**至少 2 个必须显式跨日复用历史论文/模块**（清楚标注引用的历史 `Pxxx` 与 `Mxxx`），体现知识库越积越强的复利效果。
   - **防硬凑底线**：宁可调用历史模块库、深挖单篇未解局限或做跨领域机制迁移，也绝不允许为了凑满 5 个而强拼接口冲突的“A+B 缝合怪”；每个 Idea 都必须具备真实的 `1+1>2` 机制，并诚实写明是否需要新建基线。
3. **每个 Idea 必须包含**：
   - 来源血统（标明新论文 `Pxxx`/`Mxxx` 与历史论文 `Pxxx`/`Mxxx`）；
   - **实验基础定位**（明确标注 `复用现有基线` 或 `需新建基线探索`，以及对应的最低起跑成本与前置条件）；
   - 痛点动机与切入场景；
   - **Mermaid 融合架构图**（`flowchart LR` / `flowchart TD`；节点标签若包含括号、方括号或特殊符号，**必须**用双引号包裹，例如 `A["模块名 (说明)"]`，严禁在标签中写 HTML 标签）；
   - **为什么不是简单拼接（1+1>2 化学反应）**：解释耦合后解决的独立方法各自无法解决的新问题；
   - 具体可落地的实验与消融验证设计（建议数据集/基线/关键指标/对照消融组）；
   - 四维评估（创新性 / 工程可行性 / 算力需求 / 主要风险与缓解）。

---

### 阶段 4：输出每日报告与持久化更新

1. 读取每日报告模板：[daily-idea-template.md](./references/daily-idea-template.md)。
2. 写入 `daily-ideas/YYYY-MM-DD.md`（若当天已存在同名报告，则递增为 `YYYY-MM-DD_batch2.md` 等，绝不覆盖已有报告）。
3. 将今日新增论文按原表格式追加至 `knowledge-base/index.md`（确保链接使用相对路径，如 `./papers/P001_...md`）。
4. 将今日新增的可复用模块按分类追加至 `knowledge-base/module-bank.md`。

---

### 阶段 5：自检与精炼交付

1. **落盘自检与网页数据同步**：
   - 确认所有 `Pxxx`、`Mxxx` 编号连续且与 `index.md` / `module-bank.md` / 论文笔记 / 每日报告完全一致。
   - 确认新建的 Markdown 相对链接均可解析到对应文件。
   - 确认所有 Mermaid 节点标签符合引号转义规范。
   - 确认未出现任何编造的实验指标、公式或未经核实的引用。
   - 自动运行 `node scripts/build-data.mjs` 刷新 `web/data.json` 与 `web/data.js`，确保本地可视化网页与最新笔记零延迟同步。
   - 同步更新 `README.md` 顶部的知识库概览统计（论文篇数、模块总数、报告期数与日期范围）。
   - **Git 与 GitHub 自动归档同步**：确认已配置远程仓库后，先检查 `git status` 确保无 `.pdf` 或 `__pycache__` 等忽略文件混入，再依次执行：
     1. `git add .`
     2. `git commit -m "docs: add YYYY-MM-DD daily papers (Pxxx-Pxxx) & ideas"`
     3. `git push`（若因网络或凭据失败，保留本地提交并如实提示用户处理）
2. **对话回复格式**：
   - 简要汇报：今日组合可行性总评 + Top Idea 核心亮点 + 跨日联动了哪些历史资产。
   - 若有任何论文处于 `Abstract/Secondary（建议补传 PDF）` 状态，**显著提醒用户补传该篇 PDF**（并说明缺少哪些关键信息）。
   - 简要说明本次 Git 提交与 GitHub 推送结果（commit hash / 变更概览）。
   - 提供新生成每日报告与各论文笔记卡的可点击 `file://` 链接。
