const STATUS_LABELS = {
  pending: '待验证',
  running: '实验中',
  validated: '已验证',
  rejected: '已放弃',
};

const state = {
  data: null,
  liveMode: false,
  view: 'ideas',
  selectedDate: null,
  reportMode: 'cards', // 'cards' | 'raw'
  paperView: 'cards', // 'cards' | 'table'
  paperFilter: { query: '', fidelity: 'all', domain: 'all' },
  moduleFilter: { query: '', category: 'all', plug: 'all' },
  starredFilter: { query: '', status: 'all', sort: 'updated' },
  rejectedFilter: { query: '', noteFilter: 'all', sort: 'updated' },
  selectedModules: new Set(),
  expandedIdeas: new Set(),
  openNoteIdeas: new Set(),
  graphFilter: 'all', // 'all' | 'cross' | date
  graphZoom: 1,
  graphPan: { x: 0, y: 0 },
  mermaidModalZoom: 1,
  mermaidModalPan: { x: 0, y: 0 },
  mermaidCounter: 0,
};

const mainEl = document.getElementById('main-content');
const timelineEl = document.getElementById('timeline-list');
const modeIndicatorEl = document.getElementById('mode-indicator');
const drawerEl = document.getElementById('preview-drawer');
const drawerBackdropEl = document.getElementById('drawer-backdrop');
const drawerTitleWrapEl = document.getElementById('drawer-title-wrap');
const drawerBodyEl = document.getElementById('drawer-body');
const searchModalEl = document.getElementById('search-modal');
const searchInputEl = document.getElementById('search-input');
const searchResultsEl = document.getElementById('search-results');
const mermaidModalEl = document.getElementById('mermaid-modal');
const mermaidStageEl = document.getElementById('mermaid-stage');
const mermaidCanvasEl = document.getElementById('mermaid-canvas');
const mmZoomLabelEl = document.getElementById('mm-zoom-label');
const combinatorBarEl = document.getElementById('combinator-bar');
const combinatorChipsEl = document.getElementById('combinator-chips');
const combinatorGoalInputEl = document.getElementById('combinator-goal-input');
const toastContainerEl = document.getElementById('toast-container');

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function showToast(msg, { isError = false, duration } = {}) {
  const el = document.createElement('div');
  el.className = isError ? 'toast is-error' : 'toast';
  el.textContent = msg;
  toastContainerEl.appendChild(el);
  const timeoutMs = duration ?? (isError ? 5200 : 2600);
  setTimeout(() => el.remove(), timeoutMs);
}

function setConnectionStatus(mode) {
  if (mode === 'live') {
    modeIndicatorEl.textContent = '实时本地服务 · 自动同步';
    modeIndicatorEl.classList.remove('is-offline');
  } else if (mode === 'disconnected') {
    modeIndicatorEl.textContent = '本地服务已断开（请重新启动 bat）';
    modeIndicatorEl.classList.add('is-offline');
  } else {
    modeIndicatorEl.textContent = '离线只读模式（请用 bat 启动）';
    modeIndicatorEl.classList.add('is-offline');
  }
}

function getTheme() {
  return document.documentElement.getAttribute('data-theme') || 'light';
}

function initMermaidForTheme() {
  if (!window.mermaid) return;
  const dark = getTheme() === 'dark';
  window.mermaid.initialize({
    startOnLoad: false,
    securityLevel: 'loose',
    theme: 'base',
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif',
    themeVariables: dark
      ? {
          background: '#111317',
          primaryColor: '#232834',
          primaryTextColor: '#eae8e1',
          primaryBorderColor: '#818cf8',
          lineColor: '#94a3b8',
          secondaryColor: '#1f2937',
          tertiaryColor: '#1b1f28',
        }
      : {
          background: '#f8f6f1',
          primaryColor: '#eef2ff',
          primaryTextColor: '#1f1c18',
          primaryBorderColor: '#6366f1',
          lineColor: '#64748b',
          secondaryColor: '#fef3c7',
          tertiaryColor: '#f3efe7',
        },
  });
}

function applyTheme(theme) {
  const next = theme === 'dark' ? 'dark' : 'light';
  document.documentElement.setAttribute('data-theme', next);
  try {
    localStorage.setItem('daily-idea-theme', next);
  } catch {}
  document.getElementById('theme-icon').textContent = next === 'dark' ? '☀' : '☾';
  document.getElementById('theme-label').textContent = next === 'dark' ? '浅色' : '深色';
  document.getElementById('mobile-theme-btn').textContent = next === 'dark' ? '☀' : '☾';
  initMermaidForTheme();
}

function renderLatexExpr(expr, displayMode) {
  if (window.katex?.renderToString) {
    try {
      return window.katex.renderToString(expr.trim(), {
        displayMode,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return `<code>${escapeHtml(expr)}</code>`;
    }
  }
  return `<code>${escapeHtml(expr)}</code>`;
}

function linkifyRefsInHtml(html) {
  // Replace P001 / M001 only in text nodes (outside tags, code, and katex)
  const container = document.createElement('div');
  container.innerHTML = html;

  const walker = document.createTreeWalker(container, NodeFilter.SHOW_TEXT, {
    acceptNode(node) {
      if (!node.nodeValue || !/\b[PM]\d{3}\b/.test(node.nodeValue)) {
        return NodeFilter.FILTER_REJECT;
      }
      let p = node.parentElement;
      while (p) {
        const tag = p.tagName;
        if (tag === 'PRE' || tag === 'BUTTON' || tag === 'A' || p.classList?.contains('katex')) {
          return NodeFilter.FILTER_REJECT;
        }
        p = p.parentElement;
      }
      return NodeFilter.FILTER_ACCEPT;
    },
  });

  const nodes = [];
  let cur;
  while ((cur = walker.nextNode())) nodes.push(cur);

  for (const textNode of nodes) {
    const val = textNode.nodeValue;
    const frag = document.createDocumentFragment();
    let lastIdx = 0;
    const re = /\b([PM]\d{3})\b/g;
    let m;
    while ((m = re.exec(val)) !== null) {
      const id = m[1];
      const exists =
        (id.startsWith('P') && getPaper(id)) || (id.startsWith('M') && getModule(id));
      if (!exists) continue;
      if (m.index > lastIdx) {
        frag.appendChild(document.createTextNode(val.slice(lastIdx, m.index)));
      }
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `ref-chip ${id.startsWith('M') ? 'is-module' : ''}`;
      btn.dataset.ref = id;
      btn.textContent = id;
      frag.appendChild(btn);
      lastIdx = m.index + id.length;
    }
    if (lastIdx > 0) {
      if (lastIdx < val.length) frag.appendChild(document.createTextNode(val.slice(lastIdx)));
      textNode.replaceWith(frag);
    }
  }

  return container.innerHTML;
}

function makeMermaidBoxHtml(code, title = '融合架构图') {
  const idx = ++state.mermaidCounter;
  const encodedCode = encodeURIComponent(code.trim());
  return `
    <div class="mermaid-box">
      <button type="button" class="mermaid-zoom-btn" data-mermaid-zoom="${idx}" data-mermaid-title="${escapeHtml(title)}">⤢ 全屏缩放</button>
      <div class="mermaid-render" data-mermaid-source="${encodedCode}" data-mermaid-id="mm-svg-${idx}">
        <pre><code>${escapeHtml(code.trim())}</code></pre>
      </div>
    </div>`;
}

function renderRichMarkdown(md) {
  if (!md) return '';
  let text = String(md);
  const placeholders = [];
  const stash = (html) => {
    const token = `@@KBPLACEHOLDER_${placeholders.length}@@`;
    placeholders.push(html);
    return token;
  };

  // 1. Protect fenced code blocks (handle mermaid specially)
  text = text.replace(/```([a-zA-Z0-9_-]*)\s*\n([\s\S]*?)```/g, (_, lang, code) => {
    if (lang.toLowerCase() === 'mermaid') {
      return stash(makeMermaidBoxHtml(code));
    }
    return stash(`<pre><code>${escapeHtml(code)}</code></pre>`);
  });

  // 2. Protect inline code
  text = text.replace(/`([^`\n]+)`/g, (_, code) => stash(`<code>${escapeHtml(code)}</code>`));

  // 3. Protect display math $$...$$
  text = text.replace(/\$\$([\s\S]+?)\$\$/g, (_, expr) => stash(renderLatexExpr(expr, true)));

  // 4. Protect inline math $...$ (avoid escaped \$ and empty)
  text = text.replace(/(^|[^\\])\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (_, prefix, expr) => {
    return `${prefix}${stash(renderLatexExpr(expr, false))}`;
  });

  let html;
  if (window.marked?.parse) {
    html = window.marked.parse(text, { gfm: true, breaks: false });
  } else {
    html = `<pre style="white-space:pre-wrap">${escapeHtml(text)}</pre>`;
  }

  // Wrap tables for horizontal scrolling
  html = html.replace(/<table/g, '<div class="table-wrap"><table').replace(/<\/table>/g, '</table></div>');

  // Restore placeholders
  for (let i = 0; i < placeholders.length; i++) {
    html = html.replaceAll(`@@KBPLACEHOLDER_${i}@@`, placeholders[i]);
  }

  return linkifyRefsInHtml(html);
}

function renderInlineRich(text) {
  if (!text) return '';
  let html = escapeHtml(text);
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  html = html.replace(/\$(?!\s)([^$\n]+?)(?<!\s)\$/g, (_, expr) => renderLatexExpr(expr, false));
  return linkifyRefsInHtml(html);
}

async function hydrateMermaidDiagrams(scopeEl = mainEl) {
  const nodes = [...scopeEl.querySelectorAll('[data-mermaid-source]')];
  if (!nodes.length) return;
  if (!window.mermaid) return;

  for (const node of nodes) {
    if (node.dataset.mermaidRendered === '1') continue;
    const code = decodeURIComponent(node.dataset.mermaidSource);
    const id = `${node.dataset.mermaidId}-${Date.now()}-${Math.floor(Math.random() * 1000)}`;
    try {
      const { svg } = await window.mermaid.render(id, code);
      node.innerHTML = svg;
      node.dataset.mermaidRendered = '1';
    } catch (err) {
      node.innerHTML = `<pre><code>${escapeHtml(code)}</code></pre><div style="color:var(--rose);font-size:11px;margin-top:6px;">Mermaid 渲染回退：${escapeHtml(err?.message || '')}</div>`;
      node.dataset.mermaidRendered = '1';
    }
  }
}

function getPaper(id) {
  return state.data?.papers?.find((p) => p.id === id) || null;
}

function getModule(id) {
  return state.data?.modules?.find((m) => m.id === id) || null;
}

function getIdeaByKey(key) {
  for (const r of state.data?.reports || []) {
    const found = r.ideas.find((i) => i.key === key);
    if (found) return { report: r, idea: found };
  }
  return null;
}

function getIdeaStatus(key) {
  return state.data?.ideaStatus?.[key] || { status: 'pending', note: '', starred: false };
}

function getStarredIdeaEntries() {
  const entries = [];
  for (const report of state.data?.reports || []) {
    for (const idea of report.ideas || []) {
      const statusEntry = getIdeaStatus(idea.key);
      if (statusEntry.starred) {
        entries.push({ report, idea, statusEntry });
      }
    }
  }
  return entries;
}

function updateStarredBadge() {
  const badgeEl = document.getElementById('nav-count-starred');
  if (!badgeEl) return;
  const count = getStarredIdeaEntries().length;
  badgeEl.textContent = count;
  badgeEl.classList.toggle('has-stars', count > 0);
}

function getRejectedIdeaEntries() {
  const entries = [];
  for (const report of state.data?.reports || []) {
    for (const idea of report.ideas || []) {
      const statusEntry = getIdeaStatus(idea.key);
      if (statusEntry.status === 'rejected') {
        entries.push({ report, idea, statusEntry });
      }
    }
  }
  return entries;
}

function updateRejectedBadge() {
  const badgeEl = document.getElementById('nav-count-rejected');
  if (!badgeEl) return;
  const count = getRejectedIdeaEntries().length;
  badgeEl.textContent = count;
  badgeEl.classList.toggle('has-rejected', count > 0);
}

async function loadData({ silent = false } = {}) {
  try {
    const res = await fetch('/api/data', { cache: 'no-store' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    state.data = await res.json();
    state.liveMode = true;
    setConnectionStatus('live');
  } catch {
    if (window.__DAILY_IDEA_DATA__) {
      state.data = window.__DAILY_IDEA_DATA__;
      state.liveMode = false;
      setConnectionStatus('offline');
    } else {
      mainEl.innerHTML = `<div class="empty-state">未找到知识库数据，请先运行 <code>node scripts/build-data.mjs</code> 或双击 <code>启动知识库.bat</code>。</div>`;
      return;
    }
  }

  if (!state.selectedDate || !state.data.reports.some((r) => r.date === state.selectedDate)) {
    state.selectedDate = state.data.reports[0]?.date || null;
  }

  updateSidebar();
  renderCurrentView();
  if (!silent) showToast(state.liveMode ? '已同步最新 Markdown 知识库' : '已加载离线快照数据');
}

function updateSidebar() {
  const stats = state.data.stats;
  document.getElementById('nav-count-ideas').textContent = stats.ideaCount;
  document.getElementById('nav-count-papers').textContent = stats.paperCount;
  document.getElementById('nav-count-modules').textContent = stats.moduleCount;
  updateStarredBadge();
  updateRejectedBadge();

  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.view === state.view);
  });

  timelineEl.innerHTML = state.data.reports
    .map(
      (r) => `
      <button type="button" class="timeline-item ${state.view === 'ideas' && state.selectedDate === r.date ? 'active' : ''}" data-date="${escapeHtml(r.date)}">
        <span>${escapeHtml(r.date)}</span>
        <span class="timeline-day">Day ${r.dayIndex}</span>
      </button>`
    )
    .join('');

  timelineEl.querySelectorAll('.timeline-item').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedDate = btn.dataset.date;
      state.view = 'ideas';
      closeMobileSidebar();
      updateSidebar();
      renderCurrentView();
    });
  });
}

async function saveIdeaStatus(key, patch) {
  if (!state.liveMode) {
    showToast('当前为离线只读模式，请双击「启动知识库.bat」后再保存状态', { isError: true });
    return false;
  }
  try {
    const res = await fetch('/api/idea-status', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ key, ...patch }),
    });
    const result = await res.json();
    if (!res.ok) throw new Error(result.error || '保存失败');
    setConnectionStatus('live');
    state.data.ideaStatus[key] = result.entry;
    state.data.stats = result.stats;
    updateStarredBadge();
    updateRejectedBadge();
    showToast('已保存至 knowledge-base/idea-status.json');
    // Update KPI counters softly without destroying editor focus if needed
    const valEl = document.getElementById('kpi-validated');
    if (valEl) valEl.textContent = result.stats.validatedCount;
    const runEl = document.getElementById('kpi-running');
    if (runEl) runEl.textContent = `实验中 ${result.stats.runningCount} · 跨日 ${result.stats.crossDayIdeaCount}`;
    return true;
  } catch (err) {
    const isNetworkErr =
      err instanceof TypeError ||
      /failed to fetch|networkerror|load failed/i.test(String(err?.message || ''));
    if (isNetworkErr) {
      setConnectionStatus('disconnected');
      showToast(
        `保存失败：当前端口 (${window.location.port || '默认'}) 的本地服务已断开，请切到已运行端口或双击「启动知识库.bat」后重试`,
        { isError: true }
      );
    } else {
      showToast(`保存失败：${err?.message || '未知错误'}`, { isError: true });
    }
    return false;
  }
}

function renderIdeaCardHtml(idea, { showOrigin = false, report = null } = {}) {
  const st = getIdeaStatus(idea.key);
  const isExpanded = state.expandedIdeas.has(idea.key);
  const isNoteOpen = state.openNoteIdeas.has(idea.key);
  const extraBadges = idea.isCrossDay
    ? idea.badges.filter((b) => b !== '跨日联动')
    : idea.badges;

  return `
    <article class="idea-card" data-idea-key="${escapeHtml(idea.key)}">
      <div class="idea-card-header">
        <div class="idea-title-group">
          <div class="idea-badges">
            ${showOrigin && report ? `<span class="badge">Day ${report.dayIndex} · ${escapeHtml(report.date)}</span>` : ''}
            <span class="badge badge-accent">Idea ${idea.index}</span>
            ${idea.isCrossDay ? `<span class="badge badge-amber">跨日联动</span>` : ''}
            ${extraBadges.map((b) => `<span class="badge">${escapeHtml(b)}</span>`).join('')}
          </div>
          <h2 class="idea-title">${escapeHtml(idea.title)}</h2>
        </div>
        <div class="idea-controls">
          <button type="button" class="star-btn ${st.starred ? 'starred' : ''}" data-star-key="${escapeHtml(idea.key)}" title="${st.starred ? '取消收藏' : '收藏此 Idea'}">${st.starred ? '★' : '☆'}</button>
          <select class="status-select" data-status-key="${escapeHtml(idea.key)}" data-status="${escapeHtml(st.status)}" aria-label="实验状态">
            ${Object.entries(STATUS_LABELS)
              .map(([k, v]) => `<option value="${k}" ${st.status === k ? 'selected' : ''}>${v}</option>`)
              .join('')}
          </select>
        </div>
      </div>

      ${idea.lineage ? `<div class="idea-lineage"><strong>来源血统：</strong>${renderInlineRich(idea.lineage)}</div>` : ''}
      ${idea.motivation ? `<p class="idea-motivation"><strong>核心动机：</strong>${renderInlineRich(idea.motivation)}</p>` : ''}

      ${idea.mermaid ? makeMermaidBoxHtml(idea.mermaid, `Idea ${idea.index} · ${idea.title}`) : ''}

      ${
        idea.scores?.length
          ? `<div class="score-grid">
              ${idea.scores
                .map(
                  (sc) => `
                <div class="score-cell">
                  <div class="score-cell-label">${escapeHtml(sc.label)}</div>
                  <div class="score-cell-val">${renderInlineRich(sc.value)}</div>
                </div>`
                )
                .join('')}
            </div>`
          : ''
      }

      ${
        showOrigin && st.note && !isNoteOpen
          ? `<div class="idea-note-preview"><strong>📝 实验/放弃备注：</strong>${escapeHtml(st.note)}</div>`
          : ''
      }

      <div class="idea-actions-row">
        <button type="button" class="btn-secondary" data-toggle-detail="${escapeHtml(idea.key)}">
          ${isExpanded ? '收起完整方案' : '展开 1+1>2 与 MVP 消融设计'}
        </button>
        <button type="button" class="btn-ghost" data-toggle-note="${escapeHtml(idea.key)}">
          ${st.note ? '✎ 编辑复现备注（已记录）' : '✎ 记录实验备注'}
        </button>
        ${showOrigin && report ? `<button type="button" class="btn-ghost" data-jump-report="${escapeHtml(report.date)}">查看当日报告 ↗</button>` : ''}
        <span style="margin-left:auto;display:flex;gap:5px;flex-wrap:wrap;">
          ${idea.referencedPapers.map((pid) => `<button type="button" class="ref-chip" data-ref="${pid}">${pid}</button>`).join('')}
          ${idea.referencedModules.map((mid) => `<button type="button" class="ref-chip is-module" data-ref="${mid}">${mid}</button>`).join('')}
        </span>
      </div>

      ${isExpanded ? `<div class="idea-detail-panel markdown-body">${renderRichMarkdown(idea.bodyMarkdown)}</div>` : ''}

      ${
        isNoteOpen
          ? `<div class="note-editor">
              <textarea class="note-textarea" id="note-ta-${escapeHtml(idea.key)}" placeholder="记录你的复现进展、指标（如 Poly AUROC / AP / FPR@95TPR）、观察到的误报/漏检现象...">${escapeHtml(st.note || '')}</textarea>
              <div class="note-editor-footer">
                <span>${st.updatedAt ? `上次更新：${new Date(st.updatedAt).toLocaleString('zh-CN')}` : '保存后 AI 下次调研将自动读取你的实验结论'}</span>
                <button type="button" class="btn-primary" data-save-note="${escapeHtml(idea.key)}">保存备注</button>
              </div>
            </div>`
          : ''
      }
    </article>`;
}

function bindIdeaCardEvents(rerenderFn) {
  mainEl.querySelectorAll('[data-toggle-detail]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const k = btn.dataset.toggleDetail;
      state.expandedIdeas.has(k) ? state.expandedIdeas.delete(k) : state.expandedIdeas.add(k);
      rerenderFn();
    });
  });

  mainEl.querySelectorAll('[data-toggle-note]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const k = btn.dataset.toggleNote;
      state.openNoteIdeas.has(k) ? state.openNoteIdeas.delete(k) : state.openNoteIdeas.add(k);
      rerenderFn();
    });
  });

  mainEl.querySelectorAll('[data-save-note]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const k = btn.dataset.saveNote;
      const ta = document.getElementById(`note-ta-${k}`);
      btn.disabled = true;
      try {
        const ok = await saveIdeaStatus(k, { note: ta ? ta.value : '' });
        if (ok) rerenderFn();
      } finally {
        if (btn.isConnected) btn.disabled = false;
      }
    });
  });

  mainEl.querySelectorAll('[data-star-key]').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const k = btn.dataset.starKey;
      const cur = getIdeaStatus(k);
      btn.disabled = true;
      try {
        const ok = await saveIdeaStatus(k, { starred: !cur.starred });
        if (ok) rerenderFn();
      } finally {
        if (btn.isConnected) btn.disabled = false;
      }
    });
  });

  mainEl.querySelectorAll('[data-status-key]').forEach((sel) => {
    sel.addEventListener('change', async () => {
      const k = sel.dataset.statusKey;
      const prevStatus = getIdeaStatus(k).status;
      sel.dataset.status = sel.value;
      sel.disabled = true;
      try {
        const ok = await saveIdeaStatus(k, { status: sel.value });
        if (!ok) {
          sel.value = prevStatus;
          sel.dataset.status = prevStatus;
        } else if (
          state.view === 'rejected' ||
          (state.view === 'starred' && state.starredFilter.status !== 'all')
        ) {
          rerenderFn();
        }
      } finally {
        if (sel.isConnected) sel.disabled = false;
      }
    });
  });

  mainEl.querySelectorAll('[data-jump-report]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.view = 'ideas';
      state.selectedDate = btn.dataset.jumpReport;
      updateSidebar();
      renderCurrentView();
    });
  });
}

function renderIdeasView() {
  const { stats, reports } = state.data;
  const report = reports.find((r) => r.date === state.selectedDate) || reports[0];
  if (!report) {
    mainEl.innerHTML = `<div class="empty-state">暂无每日报告，快在对话中发送 Day 1 的 3 篇论文吧。</div>`;
    return;
  }

  const ideasHtml =
    state.reportMode === 'raw'
      ? `<article class="full-report-card markdown-body">${renderRichMarkdown(report.bodyMarkdown)}</article>`
      : `<div class="idea-list">
          ${report.ideas.map((idea) => renderIdeaCardHtml(idea, { showOrigin: false, report })).join('')}
        </div>`;

  mainEl.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">${escapeHtml(report.title)}</h1>
        <p class="page-subtitle">Day ${report.dayIndex} · 新入库 ${report.newPapers.length} 篇论文 · ${report.ideasCount} 个创新提案</p>
      </div>
      <div class="segmented">
        <button type="button" class="${state.reportMode === 'cards' ? 'active' : ''}" data-report-mode="cards">结构化卡片</button>
        <button type="button" class="${state.reportMode === 'raw' ? 'active' : ''}" data-report-mode="raw">完整原文报告</button>
      </div>
    </div>

    <div class="stats-strip">
      <div class="stat-card">
        <div class="stat-label">累计论文</div>
        <div class="stat-value">${stats.paperCount}</div>
        <div class="stat-meta">Full PDF ${state.data.papers.filter((p) => p.sourceFidelity === 'Full PDF').length} 篇</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">可复用乐高模块</div>
        <div class="stat-value">${stats.moduleCount}</div>
        <div class="stat-meta">高即插即用 ${state.data.modules.filter((m) => m.plugAndPlay.includes('高')).length} 个</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">累计 Idea 提案</div>
        <div class="stat-value">${stats.ideaCount}</div>
        <div class="stat-meta" id="kpi-running">实验中 ${stats.runningCount} · 跨日 ${stats.crossDayIdeaCount}</div>
      </div>
      <div class="stat-card">
        <div class="stat-label">已验证 Idea</div>
        <div class="stat-value" id="kpi-validated">${stats.validatedCount}</div>
        <div class="stat-meta">共积累 ${stats.reportCount} 天</div>
      </div>
    </div>

    <div class="overview-card">
      <p class="overview-summary">${renderInlineRich(report.summary || '今日三篇论文已完成调研归档。')}</p>
      <div class="overview-meta">
        ${report.verdict ? `<span><strong>组合诊断：</strong>${renderInlineRich(report.verdict)}</span>` : ''}
        <span style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <span>今日论文：</span>
          ${report.newPapers.map((pid) => `<button type="button" class="ref-chip" data-ref="${pid}">${pid}</button>`).join('')}
        </span>
      </div>
    </div>

    ${ideasHtml}
  `;

  mainEl.querySelectorAll('[data-report-mode]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.reportMode = btn.dataset.reportMode;
      renderIdeasView();
    });
  });

  bindIdeaCardEvents(renderIdeasView);
  hydrateMermaidDiagrams(mainEl);
}

function renderStarredView() {
  const allStarred = getStarredIdeaEntries();
  const q = state.starredFilter.query.trim().toLowerCase();

  let filtered = allStarred.filter(({ report, idea, statusEntry }) => {
    if (state.starredFilter.status !== 'all' && statusEntry.status !== state.starredFilter.status) return false;
    if (q) {
      const hay = `${idea.title} ${idea.lineage} ${idea.motivation} ${statusEntry.note || ''} ${report.date} ${idea.referencedPapers.join(' ')} ${idea.referencedModules.join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  filtered = [...filtered].sort((a, b) => {
    if (state.starredFilter.sort === 'updated') {
      const ta = a.statusEntry.updatedAt ? Date.parse(a.statusEntry.updatedAt) : 0;
      const tb = b.statusEntry.updatedAt ? Date.parse(b.statusEntry.updatedAt) : 0;
      if (tb !== ta) return tb - ta;
    }
    const dc = b.report.date.localeCompare(a.report.date);
    if (dc !== 0) return dc;
    return a.idea.index - b.idea.index;
  });

  let bodyHtml;
  if (!allStarred.length) {
    bodyHtml = `
      <div class="empty-state">
        <div style="font-size:24px;margin-bottom:8px;color:var(--amber);">☆</div>
        <div style="margin-bottom:14px;">还没有收藏的 Idea。点击任意 Idea 卡片右上角的星标 <strong>☆</strong> 即可加入这里，跨天随时回顾。</div>
        <button type="button" class="btn-primary" id="starred-goto-ideas">前往每日 Idea 报告</button>
      </div>`;
  } else if (!filtered.length) {
    bodyHtml = `<div class="empty-state">没有符合当前筛选条件的已收藏 Idea。</div>`;
  } else {
    bodyHtml = `<div class="idea-list">
      ${filtered.map(({ report, idea }) => renderIdeaCardHtml(idea, { showOrigin: true, report })).join('')}
    </div>`;
  }

  mainEl.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">我的收藏</h1>
        <p class="page-subtitle">共收藏 ${allStarred.length} 个跨日 Idea · 支持按实验状态筛选、检索备注与一键回跳原报告</p>
      </div>
      <span class="badge badge-amber">★ ${allStarred.length}</span>
    </div>

    <div class="toolbar">
      <input class="filter-input" id="starred-search-input" type="text" placeholder="搜索收藏的 Idea 标题、备注、Pxxx/Mxxx 或日期..." value="${escapeHtml(state.starredFilter.query)}" />
      <select class="filter-select" id="starred-status-select">
        <option value="all" ${state.starredFilter.status === 'all' ? 'selected' : ''}>全部状态</option>
        ${Object.entries(STATUS_LABELS)
          .map(([k, v]) => `<option value="${k}" ${state.starredFilter.status === k ? 'selected' : ''}>${v}</option>`)
          .join('')}
      </select>
      <select class="filter-select" id="starred-sort-select">
        <option value="updated" ${state.starredFilter.sort === 'updated' ? 'selected' : ''}>按最近更新</option>
        <option value="date" ${state.starredFilter.sort === 'date' ? 'selected' : ''}>按报告日期</option>
      </select>
    </div>

    ${bodyHtml}
  `;

  const gotoBtn = document.getElementById('starred-goto-ideas');
  if (gotoBtn) {
    gotoBtn.addEventListener('click', () => {
      state.view = 'ideas';
      updateSidebar();
      renderCurrentView();
    });
  }

  document.getElementById('starred-search-input').addEventListener('input', (e) => {
    state.starredFilter.query = e.target.value;
    renderStarredView();
    const el = document.getElementById('starred-search-input');
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  });
  document.getElementById('starred-status-select').addEventListener('change', (e) => {
    state.starredFilter.status = e.target.value;
    renderStarredView();
  });
  document.getElementById('starred-sort-select').addEventListener('change', (e) => {
    state.starredFilter.sort = e.target.value;
    renderStarredView();
  });

  bindIdeaCardEvents(renderStarredView);
  hydrateMermaidDiagrams(mainEl);
}

function renderRejectedView() {
  const allRejected = getRejectedIdeaEntries();
  const q = state.rejectedFilter.query.trim().toLowerCase();

  // Build pattern frequency stats across ALL rejected ideas
  const domainCounts = new Map();
  const paperCounts = new Map();
  const moduleCounts = new Map();
  let withNoteCount = 0;
  const ignoreBadges = new Set(['跨日联动', '今日内组合', '模块重构', '优先验证', '今日首推', '今日单篇复用']);

  for (const { idea, statusEntry } of allRejected) {
    if (String(statusEntry.note || '').trim()) withNoteCount++;

    const seenDomains = new Set();
    for (const pid of idea.referencedPapers || []) {
      paperCounts.set(pid, (paperCounts.get(pid) || 0) + 1);
      const p = getPaper(pid);
      if (p?.domains?.length) {
        for (const d of p.domains) seenDomains.add(d);
      }
    }
    if (!seenDomains.size) {
      for (const b of idea.badges || []) {
        if (b && !ignoreBadges.has(b)) seenDomains.add(b);
      }
    }
    for (const d of seenDomains) {
      domainCounts.set(d, (domainCounts.get(d) || 0) + 1);
    }

    for (const mid of idea.referencedModules || []) {
      moduleCounts.set(mid, (moduleCounts.get(mid) || 0) + 1);
    }
  }

  const topDomains = [...domainCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
  const topPapers = [...paperCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 8);
  const topModules = [...moduleCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 10);

  let filtered = allRejected.filter(({ report, idea, statusEntry }) => {
    const hasNote = Boolean(String(statusEntry.note || '').trim());
    if (state.rejectedFilter.noteFilter === 'with-note' && !hasNote) return false;
    if (state.rejectedFilter.noteFilter === 'no-note' && hasNote) return false;
    if (q) {
      const hay = `${idea.title} ${idea.lineage} ${idea.motivation} ${statusEntry.note || ''} ${report.date} ${idea.referencedPapers.join(' ')} ${idea.referencedModules.join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  filtered = [...filtered].sort((a, b) => {
    if (state.rejectedFilter.sort === 'updated') {
      const ta = a.statusEntry.updatedAt ? Date.parse(a.statusEntry.updatedAt) : 0;
      const tb = b.statusEntry.updatedAt ? Date.parse(b.statusEntry.updatedAt) : 0;
      if (tb !== ta) return tb - ta;
    }
    const dc = b.report.date.localeCompare(a.report.date);
    if (dc !== 0) return dc;
    return a.idea.index - b.idea.index;
  });

  const summaryHtml = allRejected.length
    ? `
      <section class="rejected-summary-card">
        <div class="rejected-summary-header">
          <div class="rejected-summary-title">放弃方向聚集分析（供 AI 避坑 &amp; 个人复盘）</div>
          <span class="badge ${withNoteCount === allRejected.length ? 'badge-emerald' : 'badge-rose'}">
            已写放弃原因 ${withNoteCount} / ${allRejected.length}
          </span>
        </div>
        <div class="rejected-summary-grid">
          <div class="rejected-summary-col">
            <div class="rejected-summary-label">高频涉及方向 / 领域</div>
            <div class="rejected-chip-list">
              ${
                topDomains.length
                  ? topDomains
                      .map(([d, c]) => `<span class="rejected-count-tag">${escapeHtml(d)} <strong>×${c}</strong></span>`)
                      .join('')
                  : `<span style="font-size:12px;color:var(--text-muted);">暂无统计</span>`
              }
            </div>
          </div>
          <div class="rejected-summary-col">
            <div class="rejected-summary-label">高频涉及论文 (Pxxx)</div>
            <div class="rejected-chip-list">
              ${
                topPapers.length
                  ? topPapers
                      .map(
                        ([pid, c]) =>
                          `<span style="display:inline-flex;align-items:center;gap:3px;"><button type="button" class="ref-chip" data-ref="${escapeHtml(pid)}">${escapeHtml(pid)}</button><span style="font-size:11px;color:var(--text-muted);font-family:var(--font-mono);">×${c}</span></span>`
                      )
                      .join('')
                  : `<span style="font-size:12px;color:var(--text-muted);">暂无统计</span>`
              }
            </div>
          </div>
          <div class="rejected-summary-col">
            <div class="rejected-summary-label">高频涉及模块 (Mxxx)</div>
            <div class="rejected-chip-list">
              ${
                topModules.length
                  ? topModules
                      .map(
                        ([mid, c]) =>
                          `<span style="display:inline-flex;align-items:center;gap:3px;"><button type="button" class="ref-chip is-module" data-ref="${escapeHtml(mid)}">${escapeHtml(mid)}</button><span style="font-size:11px;color:var(--text-muted);font-family:var(--font-mono);">×${c}</span></span>`
                      )
                      .join('')
                  : `<span style="font-size:12px;color:var(--text-muted);">暂无统计</span>`
              }
            </div>
          </div>
        </div>
      </section>`
    : '';

  let bodyHtml;
  if (!allRejected.length) {
    bodyHtml = `
      <div class="empty-state">
        <div style="font-size:24px;margin-bottom:8px;color:var(--rose);">⊘</div>
        <div style="margin-bottom:14px;">目前没有已放弃的 Idea。在任意 Idea 卡片右上角将状态改为 <strong>「已放弃」</strong>，它会自动汇总到这里用于排雷复盘。</div>
        <button type="button" class="btn-primary" id="rejected-goto-ideas">前往每日 Idea 报告</button>
      </div>`;
  } else if (!filtered.length) {
    bodyHtml = `<div class="empty-state">没有符合当前筛选条件的已放弃 Idea。</div>`;
  } else {
    bodyHtml = `<div class="idea-list">
      ${filtered.map(({ report, idea }) => renderIdeaCardHtml(idea, { showOrigin: true, report })).join('')}
    </div>`;
  }

  mainEl.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">已放弃 Idea</h1>
        <p class="page-subtitle">共放弃 ${allRejected.length} 个 Idea · 汇总已排雷的论文、模块与方向，避免重复投入</p>
      </div>
      <span class="badge badge-rose">✕ ${allRejected.length}</span>
    </div>

    ${summaryHtml}

    <div class="toolbar">
      <input class="filter-input" id="rejected-search-input" type="text" placeholder="搜索放弃的 Idea 标题、备注、Pxxx/Mxxx 或日期..." value="${escapeHtml(state.rejectedFilter.query)}" />
      <select class="filter-select" id="rejected-note-select">
        <option value="all" ${state.rejectedFilter.noteFilter === 'all' ? 'selected' : ''}>全部记录</option>
        <option value="with-note" ${state.rejectedFilter.noteFilter === 'with-note' ? 'selected' : ''}>已写放弃原因</option>
        <option value="no-note" ${state.rejectedFilter.noteFilter === 'no-note' ? 'selected' : ''}>待补写放弃原因</option>
      </select>
      <select class="filter-select" id="rejected-sort-select">
        <option value="updated" ${state.rejectedFilter.sort === 'updated' ? 'selected' : ''}>按最近更新</option>
        <option value="date" ${state.rejectedFilter.sort === 'date' ? 'selected' : ''}>按报告日期</option>
      </select>
    </div>

    ${bodyHtml}
  `;

  const gotoBtn = document.getElementById('rejected-goto-ideas');
  if (gotoBtn) {
    gotoBtn.addEventListener('click', () => {
      state.view = 'ideas';
      updateSidebar();
      renderCurrentView();
    });
  }

  document.getElementById('rejected-search-input').addEventListener('input', (e) => {
    state.rejectedFilter.query = e.target.value;
    renderRejectedView();
    const el = document.getElementById('rejected-search-input');
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  });
  document.getElementById('rejected-note-select').addEventListener('change', (e) => {
    state.rejectedFilter.noteFilter = e.target.value;
    renderRejectedView();
  });
  document.getElementById('rejected-sort-select').addEventListener('change', (e) => {
    state.rejectedFilter.sort = e.target.value;
    renderRejectedView();
  });

  bindIdeaCardEvents(renderRejectedView);
  hydrateMermaidDiagrams(mainEl);
}

function getFidelityBadgeClass(fidelity) {
  if (fidelity === 'Full PDF') return 'badge-emerald';
  if (String(fidelity).includes('Web')) return 'badge-accent';
  return 'badge-rose';
}

function renderPapersView() {
  const { papers } = state.data;
  const allDomains = [...new Set(papers.flatMap((p) => p.domains))];
  const q = state.paperFilter.query.trim().toLowerCase();

  const filtered = papers.filter((p) => {
    if (state.paperFilter.fidelity !== 'all' && p.sourceFidelity !== state.paperFilter.fidelity) return false;
    if (state.paperFilter.domain !== 'all' && !p.domains.includes(state.paperFilter.domain)) return false;
    if (q) {
      const hay = `${p.id} ${p.title} ${p.shortTitle} ${p.authors} ${p.venueYear} ${p.tldr} ${p.tags.join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const bodyHtml =
    !filtered.length
      ? `<div class="empty-state">没有匹配的论文，试试放宽筛选条件。</div>`
      : state.paperView === 'table'
        ? `<div class="table-wrap" style="background:var(--bg-surface);">
            <table class="data-table">
              <thead>
                <tr><th>ID</th><th>简题 / 标题</th><th>会议/年份</th><th>完整度</th><th>提炼模块</th><th>操作</th></tr>
              </thead>
              <tbody>
                ${filtered
                  .map(
                    (p) => `
                  <tr>
                    <td><button type="button" class="ref-chip" data-ref="${p.id}">${p.id}</button></td>
                    <td><strong>${escapeHtml(p.shortTitle)}</strong><div style="font-size:11.5px;color:var(--text-muted);">${escapeHtml(p.title)}</div></td>
                    <td>${escapeHtml(p.venueYear)}</td>
                    <td><span class="badge ${getFidelityBadgeClass(p.sourceFidelity)}">${escapeHtml(p.sourceFidelity)}</span></td>
                    <td>${p.moduleIds.map((m) => `<button type="button" class="ref-chip is-module" data-ref="${m}" style="margin:2px;">${m}</button>`).join('')}</td>
                    <td style="white-space:nowrap;">
                      <button type="button" class="btn-secondary" data-ref="${p.id}">精读</button>
                      ${p.pdfExists ? `<a class="btn-ghost" href="${p.pdfUrl}" target="_blank" rel="noopener">PDF ↗</a>` : ''}
                    </td>
                  </tr>`
                  )
                  .join('')}
              </tbody>
            </table>
          </div>`
        : `<div class="paper-grid">
            ${filtered
              .map(
                (p) => `
              <article class="paper-card">
                <div class="paper-card-top">
                  <div style="display:flex;gap:6px;align-items:center;">
                    <span class="ref-chip" data-ref="${p.id}">${p.id}</span>
                    <span class="badge">${escapeHtml(p.venueYear)}</span>
                  </div>
                  <span class="badge ${getFidelityBadgeClass(p.sourceFidelity)}">${escapeHtml(p.sourceFidelity)}</span>
                </div>
                <h3 class="paper-short-title">${escapeHtml(p.shortTitle)}</h3>
                <div class="paper-en-title">${escapeHtml(p.title)}</div>
                <p class="paper-tldr">${renderInlineRich(p.tldr)}</p>
                <div class="paper-tags">
                  ${p.moduleIds.map((m) => `<button type="button" class="ref-chip is-module" data-ref="${m}">${m}</button>`).join('')}
                  ${p.tags.slice(0, 3).map((t) => `<span class="badge">${escapeHtml(t)}</span>`).join('')}
                </div>
                <div class="paper-card-footer">
                  <button type="button" class="btn-primary" data-ref="${p.id}">精读详情</button>
                  ${
                    p.pdfExists
                      ? `<a class="btn-secondary" href="${p.pdfUrl}" target="_blank" rel="noopener" ${state.liveMode ? '' : 'title="离线模式下请先启动 bat 服务"'}>打开本地 PDF ↗</a>`
                      : `<span class="badge">无本地 PDF</span>`
                  }
                  ${p.sourceUrl ? `<a class="btn-ghost" href="${escapeHtml(p.sourceUrl)}" target="_blank" rel="noopener" style="margin-left:auto;">原文 ↗</a>` : ''}
                </div>
              </article>`
              )
              .join('')}
          </div>`;

  mainEl.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">论文知识库</h1>
        <p class="page-subtitle">共 ${papers.length} 篇已归档论文 · 点击任意卡片打开精读笔记或直达本地 PDF</p>
      </div>
      <div class="segmented">
        <button type="button" class="${state.paperView === 'cards' ? 'active' : ''}" data-paper-view="cards">卡片</button>
        <button type="button" class="${state.paperView === 'table' ? 'active' : ''}" data-paper-view="table">表格</button>
      </div>
    </div>

    <div class="toolbar">
      <input class="filter-input" id="paper-search-input" type="text" placeholder="搜索标题、作者、标签或 Pxxx..." value="${escapeHtml(state.paperFilter.query)}" />
      <select class="filter-select" id="paper-domain-select">
        <option value="all">全部领域</option>
        ${allDomains.map((d) => `<option value="${escapeHtml(d)}" ${state.paperFilter.domain === d ? 'selected' : ''}>${escapeHtml(d)}</option>`).join('')}
      </select>
      <select class="filter-select" id="paper-fidelity-select">
        <option value="all">全部完整度</option>
        <option value="Full PDF" ${state.paperFilter.fidelity === 'Full PDF' ? 'selected' : ''}>Full PDF</option>
        <option value="Web Full-Text & Code" ${state.paperFilter.fidelity === 'Web Full-Text & Code' ? 'selected' : ''}>Web Full-Text</option>
        <option value="Abstract/Secondary（建议补传 PDF）" ${state.paperFilter.fidelity.includes('Abstract') ? 'selected' : ''}>需补 PDF</option>
      </select>
    </div>

    ${bodyHtml}
  `;

  document.getElementById('paper-search-input').addEventListener('input', (e) => {
    state.paperFilter.query = e.target.value;
    renderPapersView();
    const el = document.getElementById('paper-search-input');
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  });
  document.getElementById('paper-domain-select').addEventListener('change', (e) => {
    state.paperFilter.domain = e.target.value;
    renderPapersView();
  });
  document.getElementById('paper-fidelity-select').addEventListener('change', (e) => {
    state.paperFilter.fidelity = e.target.value;
    renderPapersView();
  });
  mainEl.querySelectorAll('[data-paper-view]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.paperView = btn.dataset.paperView;
      renderPapersView();
    });
  });
}

function renderModulesView() {
  const { modules } = state.data;
  const categories = [...new Set(modules.map((m) => m.category))];
  const q = state.moduleFilter.query.trim().toLowerCase();

  const filtered = modules.filter((m) => {
    if (state.moduleFilter.category !== 'all' && m.category !== state.moduleFilter.category) return false;
    if (state.moduleFilter.plug !== 'all' && !m.plugAndPlay.startsWith(state.moduleFilter.plug)) return false;
    if (q) {
      const hay = `${m.id} ${m.name} ${m.sourcePaper} ${m.io} ${m.problem} ${m.assumptions}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  const grouped = new Map();
  for (const m of filtered) {
    if (!grouped.has(m.category)) grouped.set(m.category, []);
    grouped.get(m.category).push(m);
  }

  mainEl.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">可复用“乐高模块”库</h1>
        <p class="page-subtitle">勾选任意 2–4 个模块，一键生成跨论文组合推演 Prompt 发回对话深挖新 Idea</p>
      </div>
      <span class="badge badge-amber">已选 ${state.selectedModules.size} 个模块</span>
    </div>

    <div class="toolbar">
      <input class="filter-input" id="module-search-input" type="text" placeholder="搜索模块名、输入输出、解决的问题或 Mxxx..." value="${escapeHtml(state.moduleFilter.query)}" />
      <select class="filter-select" id="module-cat-select">
        <option value="all">全部分类</option>
        ${categories.map((c) => `<option value="${escapeHtml(c)}" ${state.moduleFilter.category === c ? 'selected' : ''}>${escapeHtml(c)}</option>`).join('')}
      </select>
      <select class="filter-select" id="module-plug-select">
        <option value="all">全部即插即用度</option>
        <option value="高" ${state.moduleFilter.plug === '高' ? 'selected' : ''}>高</option>
        <option value="中" ${state.moduleFilter.plug === '中' ? 'selected' : ''}>中</option>
        <option value="低" ${state.moduleFilter.plug === '低' ? 'selected' : ''}>低</option>
      </select>
    </div>

    ${
      !filtered.length
        ? `<div class="empty-state">没有匹配的模块。</div>`
        : [...grouped.entries()]
            .map(
              ([cat, list]) => `
            <section class="module-category-block">
              <h2 class="module-category-title">${escapeHtml(cat)} <span class="badge">${list.length}</span></h2>
              <div class="module-grid">
                ${list
                  .map((m) => {
                    const checked = state.selectedModules.has(m.id);
                    const plugClass = m.plugAndPlay.startsWith('高')
                      ? 'badge-emerald'
                      : m.plugAndPlay.startsWith('中')
                        ? 'badge-amber'
                        : 'badge-rose';
                    return `
                      <article class="module-card ${checked ? 'selected' : ''}" data-module-card="${m.id}">
                        <div class="module-card-top">
                          <input type="checkbox" class="module-check" data-pick-module="${m.id}" ${checked ? 'checked' : ''} aria-label="选择模块 ${m.id}" />
                          <button type="button" class="ref-chip is-module" data-ref="${m.id}">${m.id}</button>
                          <button type="button" class="ref-chip" data-ref="${escapeHtml(m.sourcePaper)}">${escapeHtml(m.sourcePaper)}</button>
                          <span class="badge ${plugClass}" style="margin-left:auto;">即插即用：${escapeHtml(m.plugAndPlay)}</span>
                        </div>
                        <h3 class="module-name">${escapeHtml(m.name)}</h3>
                        <div class="module-io">${escapeHtml(m.io)}</div>
                        <p class="module-desc">${renderInlineRich(m.problem)}</p>
                        <p class="module-caveat"><strong>前置假设 / 开销：</strong>${renderInlineRich(m.assumptions)}</p>
                      </article>`;
                  })
                  .join('')}
              </div>
            </section>`
            )
            .join('')
    }
  `;

  document.getElementById('module-search-input').addEventListener('input', (e) => {
    state.moduleFilter.query = e.target.value;
    renderModulesView();
    const el = document.getElementById('module-search-input');
    el.focus();
    el.setSelectionRange(el.value.length, el.value.length);
  });
  document.getElementById('module-cat-select').addEventListener('change', (e) => {
    state.moduleFilter.category = e.target.value;
    renderModulesView();
  });
  document.getElementById('module-plug-select').addEventListener('change', (e) => {
    state.moduleFilter.plug = e.target.value;
    renderModulesView();
  });

  mainEl.querySelectorAll('[data-pick-module]').forEach((cb) => {
    cb.addEventListener('change', () => {
      const id = cb.dataset.pickModule;
      if (cb.checked) state.selectedModules.add(id);
      else state.selectedModules.delete(id);
      const card = mainEl.querySelector(`[data-module-card="${id}"]`);
      if (card) card.classList.toggle('selected', cb.checked);
      updateCombinatorBar();
      const countBadge = mainEl.querySelector('.page-header .badge-amber');
      if (countBadge) countBadge.textContent = `已选 ${state.selectedModules.size} 个模块`;
    });
  });

  updateCombinatorBar();
}

function updateCombinatorBar() {
  const show = state.selectedModules.size > 0;
  combinatorBarEl.classList.toggle('visible', show);
  combinatorBarEl.setAttribute('aria-hidden', show ? 'false' : 'true');
  if (!show) return;

  combinatorChipsEl.innerHTML = [...state.selectedModules]
    .sort()
    .map(
      (id) =>
        `<span class="ref-chip is-module">${id} <button type="button" data-unpick="${id}" style="border:none;background:none;padding:0 0 0 4px;cursor:pointer;color:inherit;">×</button></span>`
    )
    .join('');

  combinatorChipsEl.querySelectorAll('[data-unpick]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.selectedModules.delete(btn.dataset.unpick);
      if (state.view === 'modules') renderModulesView();
      else updateCombinatorBar();
    });
  });
}

function renderGraphView() {
  const { graph, reports } = state.data;
  const dates = reports.map((r) => r.date);

  const visibleNodeIds = new Set();
  let edges = graph.edges;
  let nodes = graph.nodes;

  if (state.graphFilter === 'cross') {
    edges = graph.edges.filter((e) => e.crossDay);
    edges.forEach((e) => {
      visibleNodeIds.add(e.from);
      visibleNodeIds.add(e.to);
    });
    nodes = graph.nodes.filter((n) => visibleNodeIds.has(n.id));
  } else if (state.graphFilter !== 'all') {
    const targetDate = state.graphFilter;
    const ideaIds = new Set(graph.nodes.filter((n) => n.type === 'idea' && n.date === targetDate).map((n) => n.id));
    edges = graph.edges.filter((e) => ideaIds.has(e.to));
    const modIds = new Set(edges.map((e) => e.from));
    const extractEdges = graph.edges.filter((e) => e.kind === 'extracts' && modIds.has(e.to));
    edges = [...extractEdges, ...edges];
    edges.forEach((e) => {
      visibleNodeIds.add(e.from);
      visibleNodeIds.add(e.to);
    });
    nodes = graph.nodes.filter((n) => visibleNodeIds.has(n.id) || n.date === targetDate);
  }

  const colPapers = nodes.filter((n) => n.type === 'paper');
  const colModules = nodes.filter((n) => n.type === 'module');
  const colIdeas = nodes.filter((n) => n.type === 'idea');

  const nodeW = 196;
  const nodeH = 48;
  const cols = [
    { x: 56, list: colPapers, title: '论文 Papers (Pxxx)' },
    { x: 400, list: colModules, title: '可复用模块 Modules (Mxxx)' },
    { x: 744, list: colIdeas, title: '每日创新 Ideas' },
  ];

  const maxRows = Math.max(1, ...cols.map((c) => c.list.length));
  const rowGap = 68;
  const topPad = 64;
  const svgW = 1000;
  const svgH = Math.max(460, topPad + maxRows * rowGap + 40);

  const posMap = new Map();
  for (const col of cols) {
    const blockH = col.list.length * rowGap;
    const startY = topPad + (svgH - topPad - 24 - blockH) / 2;
    col.list.forEach((n, idx) => {
      posMap.set(n.id, { x: col.x, y: startY + idx * rowGap, node: n });
    });
  }

  const style = getComputedStyle(document.documentElement);
  const cAccent = style.getPropertyValue('--accent').trim();
  const cAmber = style.getPropertyValue('--amber').trim();
  const cEmerald = style.getPropertyValue('--emerald').trim();
  const cSurface = style.getPropertyValue('--bg-surface').trim();
  const cBorder = style.getPropertyValue('--border-strong').trim();

  const typeColor = (type) => (type === 'paper' ? cAccent : type === 'module' ? cAmber : cEmerald);

  const edgesSvg = edges
    .map((e) => {
      const a = posMap.get(e.from);
      const b = posMap.get(e.to);
      if (!a || !b) return '';
      const x1 = a.x + nodeW;
      const y1 = a.y + nodeH / 2;
      const x2 = b.x;
      const y2 = b.y + nodeH / 2;
      const mx = (x1 + x2) / 2;
      const stroke = e.crossDay ? cAmber : e.kind === 'extracts' ? cAccent : cEmerald;
      const dash = e.crossDay ? 'stroke-dasharray="6 4"' : '';
      return `<path class="graph-edge" data-from="${escapeHtml(e.from)}" data-to="${escapeHtml(e.to)}" d="M ${x1} ${y1} C ${mx} ${y1}, ${mx} ${y2}, ${x2} ${y2}" stroke="${stroke}" stroke-width="${e.crossDay ? 2.4 : 1.7}" stroke-opacity="0.65" ${dash} />`;
    })
    .join('');

  const headersSvg = cols
    .map(
      (c) =>
        `<text x="${c.x + nodeW / 2}" y="30" text-anchor="middle" style="font-size:12px;font-weight:700;fill:var(--text-muted);">${escapeHtml(c.title)}</text>`
    )
    .join('');

  const nodesSvg = [...posMap.values()]
    .map(({ x, y, node }) => {
      const col = typeColor(node.type);
      const shortLabel = node.label.length > 21 ? `${node.label.slice(0, 20)}…` : node.label;
      const shortSub = (node.sublabel || '').length > 24 ? `${node.sublabel.slice(0, 23)}…` : node.sublabel || '';
      return `
        <g class="graph-node" data-node-id="${escapeHtml(node.id)}" data-node-type="${node.type}" transform="translate(${x}, ${y})">
          <rect width="${nodeW}" height="${nodeH}" rx="10" fill="${cSurface}" stroke="${col}" stroke-width="1.6" />
          <rect width="5" height="${nodeH}" rx="2.5" fill="${col}" />
          <text class="graph-node-label" x="14" y="21">${escapeHtml(shortLabel)}</text>
          <text class="graph-node-sub" x="14" y="37">${escapeHtml(shortSub)}</text>
        </g>`;
    })
    .join('');

  mainEl.innerHTML = `
    <div class="page-header">
      <div>
        <h1 class="page-title">跨日知识演化图谱</h1>
        <p class="page-subtitle">悬停节点高亮上下游关联路径 · 点击节点打开详情速览 · 支持拖拽与滚轮缩放</p>
      </div>
    </div>

    <div class="graph-shell">
      <div class="graph-toolbar">
        <div class="graph-legend">
          <span><i class="legend-dot" style="background:var(--accent);"></i>论文 (P)</span>
          <span><i class="legend-dot" style="background:var(--amber);"></i>模块 (M)</span>
          <span><i class="legend-dot" style="background:var(--emerald);"></i>Idea</span>
          <span style="color:var(--amber);">┄ 跨日复用边</span>
        </div>
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
          <select class="filter-select" id="graph-filter-select">
            <option value="all" ${state.graphFilter === 'all' ? 'selected' : ''}>全部节点与连线</option>
            <option value="cross" ${state.graphFilter === 'cross' ? 'selected' : ''}>仅看跨日联动</option>
            ${dates.map((d) => `<option value="${escapeHtml(d)}" ${state.graphFilter === d ? 'selected' : ''}>仅看 ${escapeHtml(d)}</option>`).join('')}
          </select>
          <button type="button" class="chip-btn" id="graph-zoom-out">−</button>
          <button type="button" class="chip-btn" id="graph-zoom-reset">居中</button>
          <button type="button" class="chip-btn" id="graph-zoom-in">+</button>
        </div>
      </div>

      <div class="graph-viewport" id="graph-viewport">
        ${
          !nodes.length
            ? `<div class="empty-state" style="margin:64px auto;max-width:460px;">当前筛选下暂无节点（Day 2 起出现跨日复用后，这里会自动点亮跨日金色虚线）。</div>`
            : `<svg id="graph-svg" viewBox="0 0 ${svgW} ${svgH}">
                <g id="graph-transform-layer" transform="translate(${state.graphPan.x}, ${state.graphPan.y}) scale(${state.graphZoom})">
                  ${headersSvg}
                  ${edgesSvg}
                  ${nodesSvg}
                </g>
              </svg>`
        }
      </div>
    </div>
  `;

  document.getElementById('graph-filter-select').addEventListener('change', (e) => {
    state.graphFilter = e.target.value;
    state.graphZoom = 1;
    state.graphPan = { x: 0, y: 0 };
    renderGraphView();
  });

  const layer = document.getElementById('graph-transform-layer');
  const vp = document.getElementById('graph-viewport');
  const applyGraphTransform = () => {
    if (layer) layer.setAttribute('transform', `translate(${state.graphPan.x}, ${state.graphPan.y}) scale(${state.graphZoom})`);
  };

  document.getElementById('graph-zoom-in').addEventListener('click', () => {
    state.graphZoom = Math.min(2.4, state.graphZoom + 0.2);
    applyGraphTransform();
  });
  document.getElementById('graph-zoom-out').addEventListener('click', () => {
    state.graphZoom = Math.max(0.5, state.graphZoom - 0.2);
    applyGraphTransform();
  });
  document.getElementById('graph-zoom-reset').addEventListener('click', () => {
    state.graphZoom = 1;
    state.graphPan = { x: 0, y: 0 };
    applyGraphTransform();
  });

  if (vp && layer) {
    let dragging = false;
    let startX = 0;
    let startY = 0;
    vp.addEventListener('mousedown', (e) => {
      if (e.target.closest('.graph-node')) return;
      dragging = true;
      startX = e.clientX - state.graphPan.x;
      startY = e.clientY - state.graphPan.y;
    });
    window.addEventListener('mousemove', (e) => {
      if (!dragging) return;
      state.graphPan.x = e.clientX - startX;
      state.graphPan.y = e.clientY - startY;
      applyGraphTransform();
    });
    window.addEventListener('mouseup', () => {
      dragging = false;
    });
    vp.addEventListener('wheel', (e) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.12 : -0.12;
      state.graphZoom = Math.min(2.5, Math.max(0.5, state.graphZoom + delta));
      applyGraphTransform();
    });
  }

  // Hover highlight subgraph
  const allNodeEls = mainEl.querySelectorAll('.graph-node');
  const allEdgeEls = mainEl.querySelectorAll('.graph-edge');
  const clearHighlight = () => {
    allNodeEls.forEach((n) => n.classList.remove('graph-dim'));
    allEdgeEls.forEach((ed) => {
      ed.classList.remove('graph-dim');
      ed.setAttribute('stroke-opacity', '0.65');
    });
  };

  allNodeEls.forEach((nodeEl) => {
    const id = nodeEl.dataset.nodeId;
    nodeEl.addEventListener('mouseenter', () => {
      const related = new Set([id]);
      allEdgeEls.forEach((ed) => {
        if (ed.dataset.from === id || ed.dataset.to === id) {
          related.add(ed.dataset.from);
          related.add(ed.dataset.to);
          ed.setAttribute('stroke-opacity', '1');
        } else {
          ed.classList.add('graph-dim');
        }
      });
      allNodeEls.forEach((n) => {
        if (!related.has(n.dataset.nodeId)) n.classList.add('graph-dim');
      });
    });
    nodeEl.addEventListener('mouseleave', clearHighlight);
    nodeEl.addEventListener('click', () => openPreviewForId(id));
  });
}

function renderCurrentView() {
  if (state.view === 'ideas') renderIdeasView();
  else if (state.view === 'starred') renderStarredView();
  else if (state.view === 'rejected') renderRejectedView();
  else if (state.view === 'papers') renderPapersView();
  else if (state.view === 'modules') renderModulesView();
  else if (state.view === 'graph') renderGraphView();
}

function openPreviewForId(id) {
  if (!id) return;

  if (id.startsWith('P')) {
    const p = getPaper(id);
    if (!p) return;
    drawerTitleWrapEl.innerHTML = `
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
        <span class="badge badge-accent">${p.id}</span>
        <span class="badge">${escapeHtml(p.venueYear)}</span>
        <span class="badge ${getFidelityBadgeClass(p.sourceFidelity)}">${escapeHtml(p.sourceFidelity)}</span>
      </div>
      <h2 class="drawer-title">${escapeHtml(p.shortTitle)}</h2>
    `;
    drawerBodyEl.innerHTML = `
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;">
        ${p.pdfExists ? `<a class="btn-primary" href="${p.pdfUrl}" target="_blank" rel="noopener">打开本地 PDF 原件 ↗</a>` : ''}
        ${p.sourceUrl ? `<a class="btn-secondary" href="${escapeHtml(p.sourceUrl)}" target="_blank" rel="noopener">官方链接 ↗</a>` : ''}
        <button type="button" class="btn-ghost" id="drawer-goto-papers">在论文库中定位</button>
      </div>
      <div class="markdown-body">${renderRichMarkdown(p.bodyMarkdown)}</div>
    `;
    document.getElementById('drawer-goto-papers').addEventListener('click', () => {
      closeDrawer();
      state.view = 'papers';
      state.paperFilter.query = p.id;
      updateSidebar();
      renderCurrentView();
    });
    openDrawer();
    hydrateMermaidDiagrams(drawerBodyEl);
    return;
  }

  if (id.startsWith('M')) {
    const m = getModule(id);
    if (!m) return;
    const isPicked = state.selectedModules.has(m.id);
    drawerTitleWrapEl.innerHTML = `
      <div style="display:flex;gap:6px;align-items:center;">
        <span class="badge badge-amber">${m.id}</span>
        <span class="badge">${escapeHtml(m.category)}</span>
      </div>
      <h2 class="drawer-title">${escapeHtml(m.name)}</h2>
    `;
    drawerBodyEl.innerHTML = `
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:16px;">
        <button type="button" class="btn-primary" id="drawer-pick-mod">${isPicked ? '从组合器移除' : '加入模块组合器'}</button>
        <button type="button" class="btn-secondary" data-ref="${escapeHtml(m.sourcePaper)}">查看来源论文 ${escapeHtml(m.sourcePaper)}</button>
      </div>
      <div class="module-io" style="margin-bottom:12px;"><strong>接口：</strong>${escapeHtml(m.io)}</div>
      <p><strong>解决的核心问题：</strong>${renderInlineRich(m.problem)}</p>
      <p><strong>即插即用度：</strong><span class="badge badge-emerald">${escapeHtml(m.plugAndPlay)}</span></p>
      <p><strong>前置假设与开销：</strong>${renderInlineRich(m.assumptions)}</p>
    `;
    document.getElementById('drawer-pick-mod').addEventListener('click', () => {
      if (state.selectedModules.has(m.id)) state.selectedModules.delete(m.id);
      else state.selectedModules.add(m.id);
      updateCombinatorBar();
      showToast(state.selectedModules.has(m.id) ? `已将 ${m.id} 加入组合器` : `已移除 ${m.id}`);
      openPreviewForId(m.id);
    });
    openDrawer();
    return;
  }

  const foundIdea = getIdeaByKey(id);
  if (foundIdea) {
    const { report, idea } = foundIdea;
    drawerTitleWrapEl.innerHTML = `
      <div style="display:flex;gap:6px;align-items:center;">
        <span class="badge badge-emerald">Day ${report.dayIndex} · Idea ${idea.index}</span>
        <span class="badge">${escapeHtml(STATUS_LABELS[getIdeaStatus(idea.key).status])}</span>
      </div>
      <h2 class="drawer-title">${escapeHtml(idea.title)}</h2>
    `;
    drawerBodyEl.innerHTML = `
      <div style="margin-bottom:14px;">
        <button type="button" class="btn-primary" id="drawer-goto-idea">跳转到该日报告视图</button>
      </div>
      <div class="markdown-body">${renderRichMarkdown(idea.bodyMarkdown)}</div>
    `;
    document.getElementById('drawer-goto-idea').addEventListener('click', () => {
      closeDrawer();
      state.view = 'ideas';
      state.selectedDate = report.date;
      updateSidebar();
      renderCurrentView();
    });
    openDrawer();
    hydrateMermaidDiagrams(drawerBodyEl);
  }
}

function openDrawer() {
  drawerEl.classList.add('open');
  drawerBackdropEl.classList.add('open');
  drawerEl.setAttribute('aria-hidden', 'false');
}

function closeDrawer() {
  drawerEl.classList.remove('open');
  drawerBackdropEl.classList.remove('open');
  drawerEl.setAttribute('aria-hidden', 'true');
}

function openSearchModal() {
  searchModalEl.classList.add('open');
  searchModalEl.setAttribute('aria-hidden', 'false');
  searchInputEl.value = '';
  renderSearchResults('');
  setTimeout(() => searchInputEl.focus(), 20);
}

function closeSearchModal() {
  searchModalEl.classList.remove('open');
  searchModalEl.setAttribute('aria-hidden', 'true');
}

function renderSearchResults(rawQuery) {
  const q = rawQuery.trim().toLowerCase();
  const items = [];

  for (const p of state.data?.papers || []) {
    const hay = `${p.id} ${p.shortTitle} ${p.title} ${p.venueYear} ${p.tldr} ${p.tags.join(' ')}`.toLowerCase();
    if (!q || hay.includes(q)) {
      items.push({ type: 'paper', id: p.id, badge: p.id, cls: '', title: p.shortTitle, sub: `${p.venueYear} · ${p.title}` });
    }
  }
  for (const m of state.data?.modules || []) {
    const hay = `${m.id} ${m.name} ${m.sourcePaper} ${m.io} ${m.problem}`.toLowerCase();
    if (!q || hay.includes(q)) {
      items.push({ type: 'module', id: m.id, badge: m.id, cls: 'is-module', title: m.name, sub: `${m.sourcePaper} · ${m.io}` });
    }
  }
  for (const r of state.data?.reports || []) {
    for (const i of r.ideas) {
      const hay = `${i.title} ${i.lineage} ${i.motivation} ${r.date}`.toLowerCase();
      if (!q || hay.includes(q)) {
        const stEntry = getIdeaStatus(i.key);
        const isStarred = Boolean(stEntry.starred);
        const isRejected = stEntry.status === 'rejected';
        items.push({ type: 'idea', id: i.key, badge: `D${r.dayIndex}·I${i.index}`, cls: '', title: i.title, starred: isStarred, rejected: isRejected, sub: `${r.date} · ${i.motivation.slice(0, 72)}` });
      }
    }
  }

  const sliced = items.slice(0, 18);
  searchResultsEl.innerHTML = sliced.length
    ? sliced
        .map(
          (it) => `
        <button type="button" class="search-result-item" data-search-pick="${escapeHtml(it.id)}">
          <div class="search-result-title">
            <span class="ref-chip ${it.cls}">${escapeHtml(it.badge)}</span>
            ${it.starred ? `<span style="color:var(--amber);" title="已收藏">★</span>` : ''}
            ${it.rejected ? `<span class="badge badge-rose" style="font-size:10.5px;padding:0 6px;">已放弃</span>` : ''}
            <span>${escapeHtml(it.title)}</span>
          </div>
          <div class="search-result-sub">${escapeHtml(it.sub)}</div>
        </button>`
        )
        .join('')
    : `<div style="padding:28px;text-align:center;color:var(--text-muted);">未找到匹配内容</div>`;

  searchResultsEl.querySelectorAll('[data-search-pick]').forEach((btn) => {
    btn.addEventListener('click', () => {
      closeSearchModal();
      openPreviewForId(btn.dataset.searchPick);
    });
  });
}

function openMermaidModal(svgEl, title) {
  document.getElementById('mermaid-modal-title').textContent = title || '融合架构图预览';
  state.mermaidModalZoom = 1;
  state.mermaidModalPan = { x: 0, y: 0 };
  mermaidCanvasEl.innerHTML = svgEl.outerHTML;
  const svg = mermaidCanvasEl.querySelector('svg');
  if (svg) {
    svg.style.maxWidth = 'none';
    svg.style.width = 'auto';
    svg.style.height = 'auto';
    svg.style.minWidth = '640px';
  }
  applyMermaidModalTransform();
  mermaidModalEl.classList.add('open');
  mermaidModalEl.setAttribute('aria-hidden', 'false');
}

function closeMermaidModal() {
  mermaidModalEl.classList.remove('open');
  mermaidModalEl.setAttribute('aria-hidden', 'true');
}

function applyMermaidModalTransform() {
  mermaidCanvasEl.style.transform = `translate(${state.mermaidModalPan.x}px, ${state.mermaidModalPan.y}px) scale(${state.mermaidModalZoom})`;
  mmZoomLabelEl.textContent = `${Math.round(state.mermaidModalZoom * 100)}%`;
}

function closeMobileSidebar() {
  document.getElementById('sidebar').classList.remove('open');
  document.getElementById('sidebar-backdrop').classList.remove('open');
}

// ===== Global Event Delegation =====
document.addEventListener('click', (e) => {
  const refBtn = e.target.closest('[data-ref]');
  if (refBtn) {
    e.preventDefault();
    openPreviewForId(refBtn.dataset.ref);
    return;
  }

  const mmBtn = e.target.closest('[data-mermaid-zoom]');
  if (mmBtn) {
    const box = mmBtn.closest('.mermaid-box');
    const svg = box?.querySelector('svg');
    if (svg) openMermaidModal(svg, mmBtn.dataset.mermaidTitle);
    return;
  }
});

document.querySelectorAll('.nav-item').forEach((btn) => {
  btn.addEventListener('click', () => {
    state.view = btn.dataset.view;
    closeMobileSidebar();
    updateSidebar();
    renderCurrentView();
  });
});

document.getElementById('theme-toggle-btn').addEventListener('click', () => {
  applyTheme(getTheme() === 'dark' ? 'light' : 'dark');
  // Re-render current view so Mermaid diagrams pick up the new theme colors
  renderCurrentView();
});

document.getElementById('mobile-theme-btn').addEventListener('click', () => {
  applyTheme(getTheme() === 'dark' ? 'light' : 'dark');
  renderCurrentView();
});

document.getElementById('mobile-menu-btn').addEventListener('click', () => {
  document.getElementById('sidebar').classList.add('open');
  document.getElementById('sidebar-backdrop').classList.add('open');
});

document.getElementById('sidebar-backdrop').addEventListener('click', closeMobileSidebar);
document.getElementById('refresh-btn').addEventListener('click', () => loadData({ silent: false }));
document.getElementById('drawer-close-btn').addEventListener('click', closeDrawer);
drawerBackdropEl.addEventListener('click', closeDrawer);
document.getElementById('open-search-btn').addEventListener('click', openSearchModal);
searchInputEl.addEventListener('input', (e) => renderSearchResults(e.target.value));
searchModalEl.addEventListener('click', (e) => {
  if (e.target === searchModalEl) closeSearchModal();
});
document.getElementById('mermaid-modal-close').addEventListener('click', closeMermaidModal);
mermaidModalEl.addEventListener('click', (e) => {
  if (e.target === mermaidModalEl) closeMermaidModal();
});

document.getElementById('mm-zoom-in').addEventListener('click', () => {
  state.mermaidModalZoom = Math.min(3, state.mermaidModalZoom + 0.2);
  applyMermaidModalTransform();
});
document.getElementById('mm-zoom-out').addEventListener('click', () => {
  state.mermaidModalZoom = Math.max(0.4, state.mermaidModalZoom - 0.2);
  applyMermaidModalTransform();
});
document.getElementById('mm-zoom-reset').addEventListener('click', () => {
  state.mermaidModalZoom = 1;
  state.mermaidModalPan = { x: 0, y: 0 };
  applyMermaidModalTransform();
});

(() => {
  let dragging = false;
  let sx = 0;
  let sy = 0;
  mermaidStageEl.addEventListener('mousedown', (e) => {
    dragging = true;
    sx = e.clientX - state.mermaidModalPan.x;
    sy = e.clientY - state.mermaidModalPan.y;
  });
  window.addEventListener('mousemove', (e) => {
    if (!dragging) return;
    state.mermaidModalPan.x = e.clientX - sx;
    state.mermaidModalPan.y = e.clientY - sy;
    applyMermaidModalTransform();
  });
  window.addEventListener('mouseup', () => {
    dragging = false;
  });
  mermaidStageEl.addEventListener('wheel', (e) => {
    e.preventDefault();
    state.mermaidModalZoom = Math.min(3, Math.max(0.4, state.mermaidModalZoom + (e.deltaY < 0 ? 0.15 : -0.15)));
    applyMermaidModalTransform();
  });
})();

document.getElementById('combinator-clear-btn').addEventListener('click', () => {
  state.selectedModules.clear();
  if (state.view === 'modules') renderModulesView();
  else updateCombinatorBar();
});

document.getElementById('combinator-copy-btn').addEventListener('click', async () => {
  const mods = [...state.selectedModules].sort().map((id) => getModule(id)).filter(Boolean);
  if (!mods.length) return;
  const goal = combinatorGoalInputEl.value.trim() || '请评估这些模块在我当前研究任务上的有效组合方案（不要硬凑缝合怪）';
  const lines = [
    '请基于我知识库中的以下可复用模块，帮我做一次防硬凑的组合可行性诊断与创新 Idea 推演：',
    '',
    '### 已选模块',
    ...mods.map(
      (m) =>
        `- **${m.id} · ${m.name}**（来源 ${m.sourcePaper} | 即插即用：${m.plugAndPlay}）\n  - 接口：\`${m.io}\`\n  - 解决问题：${m.problem}\n  - 前置假设/开销：${m.assumptions}`
    ),
    '',
    `### 目标场景 / 痛点`,
    goal,
    '',
    '### 期望输出',
    '1. 接口兼容性与前置假设冲突诊断（若存在硬伤请直接指出）；',
    '2. 1–2 个超越简单串联的耦合改造方案（含 Mermaid 架构图）；',
    '3. 最小可行消融实验设计（MVP）。',
  ];
  const prompt = lines.join('\n');
  try {
    await navigator.clipboard.writeText(prompt);
    showToast(`已复制 ${mods.length} 个模块的组合推演 Prompt！`);
  } catch {
    window.prompt('请手动复制以下 Prompt：', prompt);
  }
});

document.addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    openSearchModal();
  } else if (e.key === 'Escape') {
    closeSearchModal();
    closeMermaidModal();
    closeDrawer();
  }
});

document.addEventListener('visibilitychange', async () => {
  if (
    document.visibilityState === 'visible' &&
    state.liveMode &&
    modeIndicatorEl.classList.contains('is-offline')
  ) {
    try {
      const res = await fetch('/api/health', { cache: 'no-store' });
      if (res.ok) {
        setConnectionStatus('live');
        showToast('本地服务已重新连接');
      }
    } catch {}
  }
});

// Boot
(() => {
  let savedTheme = 'light';
  try {
    savedTheme = localStorage.getItem('daily-idea-theme') || 'light';
  } catch {}
  applyTheme(savedTheme);
  // Wait briefly for deferred CDN scripts if available
  const start = () => {
    initMermaidForTheme();
    loadData({ silent: true });
  };
  if (document.readyState === 'complete') start();
  else window.addEventListener('load', start);
})();
