import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_ROOT = path.resolve(__dirname, '..');

function normalizeNewlines(str) {
  return String(str ?? '').replace(/\r\n/g, '\n').replace(/\r/g, '\n');
}

function unquote(val) {
  const s = val.trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    return s.slice(1, -1).replace(/\\"/g, '"').replace(/\\\\/g, '\\');
  }
  return s;
}

export function parseFrontmatter(raw) {
  const text = normalizeNewlines(raw);
  if (!text.startsWith('---\n')) {
    return { data: {}, body: text };
  }
  const endIdx = text.indexOf('\n---', 4);
  if (endIdx === -1) {
    return { data: {}, body: text };
  }
  const fmBlock = text.slice(4, endIdx);
  const body = text.slice(endIdx + 4).replace(/^\n+/, '');
  const data = {};
  const lines = fmBlock.split('\n');
  let currentListKey = null;

  for (const line of lines) {
    if (!line.trim() || line.trim().startsWith('#')) continue;

    if (currentListKey && /^\s+-\s+/.test(line)) {
      const item = unquote(line.replace(/^\s+-\s+/, ''));
      data[currentListKey].push(item);
      continue;
    }

    const kv = line.match(/^([A-Za-z0-9_-]+):\s*(.*)$/);
    if (!kv) {
      currentListKey = null;
      continue;
    }
    const key = kv[1];
    const rest = kv[2].trim();

    if (rest === '') {
      data[key] = [];
      currentListKey = key;
    } else if (rest === '[]') {
      data[key] = [];
      currentListKey = null;
    } else if (rest.startsWith('[') && rest.endsWith(']')) {
      const inner = rest.slice(1, -1).trim();
      data[key] = inner ? inner.split(',').map((s) => unquote(s)) : [];
      currentListKey = null;
    } else if (/^-?\d+(\.\d+)?$/.test(rest)) {
      data[key] = Number(rest);
      currentListKey = null;
    } else if (rest === 'true' || rest === 'false') {
      data[key] = rest === 'true';
      currentListKey = null;
    } else {
      data[key] = unquote(rest);
      currentListKey = null;
    }
  }
  return { data, body };
}

function uniqueSorted(arr) {
  return [...new Set(arr)].sort();
}

function extractIds(text, regex) {
  const matches = String(text ?? '').match(regex) || [];
  return uniqueSorted(matches);
}

function toSafePdfUrl(rootDir, pdfPathValue) {
  if (!pdfPathValue || typeof pdfPathValue !== 'string') {
    return { pdfExists: false, pdfUrl: null };
  }
  const cleaned = pdfPathValue.trim().replace(/\\/g, '/');
  if (!cleaned || cleaned === '无' || !cleaned.toLowerCase().endsWith('.pdf')) {
    return { pdfExists: false, pdfUrl: null };
  }
  const pdfsRoot = path.resolve(rootDir, 'pdfs');
  const resolved = path.resolve(rootDir, cleaned);
  if (!resolved.startsWith(pdfsRoot + path.sep) && resolved !== pdfsRoot) {
    return { pdfExists: false, pdfUrl: null };
  }
  if (!fs.existsSync(resolved) || !fs.statSync(resolved).isFile()) {
    return { pdfExists: false, pdfUrl: null };
  }
  const relFromPdfs = path.relative(pdfsRoot, resolved).split(path.sep);
  const encoded = relFromPdfs.map((seg) => encodeURIComponent(seg)).join('/');
  return { pdfExists: true, pdfUrl: `/pdfs/${encoded}` };
}

function parsePapers(rootDir) {
  const papersDir = path.join(rootDir, 'knowledge-base', 'papers');
  if (!fs.existsSync(papersDir)) return [];

  const files = fs.readdirSync(papersDir).filter((f) => f.endsWith('.md')).sort();
  const papers = [];

  for (const file of files) {
    const fullPath = path.join(papersDir, file);
    const raw = fs.readFileSync(fullPath, 'utf-8');
    const { data, body } = parseFrontmatter(raw);

    const h1Match = body.match(/^#\s+(.+)$/m);
    const h1 = h1Match ? h1Match[1].trim() : data.id || file;
    const shortTitle = h1.replace(/^P\d+\s*[·\-:]\s*/, '').trim();

    const tldrMatch = body.match(/^>\s*\*\*一句话定位[^*]*\*\*[：:]\s*(.+)$/m);
    const tldr = tldrMatch ? tldrMatch[1].trim() : '';

    const { pdfExists, pdfUrl } = toSafePdfUrl(rootDir, data.pdf_path);
    const moduleIds = extractIds(body, /\bM\d{3}\b/g);

    const id = data.id || (file.match(/^(P\d{3})/)?.[1] ?? file);

    papers.push({
      id,
      file: `knowledge-base/papers/${file}`,
      dateAdded: data.date_added || '',
      title: data.title || shortTitle,
      shortTitle,
      authors: data.authors || '',
      venueYear: data.venue_year || '',
      sourceUrl: data.source_url || '',
      pdfPath: data.pdf_path || '',
      pdfExists,
      pdfUrl,
      sourceFidelity: data.source_fidelity || 'Unknown',
      domains: Array.isArray(data.domains) ? data.domains : [],
      tags: Array.isArray(data.tags) ? data.tags : [],
      tldr,
      moduleIds,
      bodyMarkdown: body,
    });
  }

  return papers.sort((a, b) => a.id.localeCompare(b.id, 'en', { numeric: true }));
}

function splitMarkdownRow(row) {
  const trimmed = row.trim().replace(/^\|/, '').replace(/\|$/, '');
  const cells = [];
  let current = '';
  let inBacktick = false;
  for (let i = 0; i < trimmed.length; i++) {
    const ch = trimmed[i];
    if (ch === '`') {
      inBacktick = !inBacktick;
      current += ch;
    } else if (ch === '|' && !inBacktick) {
      cells.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  cells.push(current.trim());
  return cells;
}

function parseModuleBank(rootDir) {
  const bankPath = path.join(rootDir, 'knowledge-base', 'module-bank.md');
  if (!fs.existsSync(bankPath)) return [];

  const text = normalizeNewlines(fs.readFileSync(bankPath, 'utf-8'));
  const lines = text.split('\n');
  let currentCategory = '未分类';
  const modules = [];

  for (const line of lines) {
    const catMatch = line.match(/^##\s+(.+)$/);
    if (catMatch) {
      currentCategory = catMatch[1].trim();
      continue;
    }
    if (/^\|\s*M\d{3}\s*\|/.test(line.trim())) {
      const cells = splitMarkdownRow(line);
      if (cells.length >= 7) {
        modules.push({
          id: cells[0],
          name: cells[1],
          sourcePaper: cells[2],
          category: currentCategory,
          io: cells[3],
          problem: cells[4],
          plugAndPlay: cells[5],
          assumptions: cells[6],
        });
      }
    }
  }

  return modules.sort((a, b) => a.id.localeCompare(b.id, 'en', { numeric: true }));
}

function parseIdeaScores(ideaBody) {
  const scores = [];
  const tableMatch = ideaBody.match(/\|\s*创新性\s*\|\s*工程可行性\s*\|[\s\S]*?(?=\n\n|\n---|$)/);
  if (!tableMatch) return scores;
  const rows = tableMatch[0].trim().split('\n').filter((l) => l.trim().startsWith('|'));
  if (rows.length >= 3) {
    const headers = splitMarkdownRow(rows[0]);
    const values = splitMarkdownRow(rows[2]);
    for (let i = 0; i < headers.length; i++) {
      scores.push({ label: headers[i], value: values[i] || '' });
    }
  }
  return scores;
}

function parseIdeasFromReport(reportBody, date, newPapers) {
  const startMatch = reportBody.match(/^##\s+三、[^\n]*\n/m);
  if (!startMatch || startMatch.index === undefined) return [];
  const afterStart = reportBody.slice(startMatch.index + startMatch[0].length);
  const nextSecMatch = afterStart.match(/^##\s+四、/m);
  const sectionText = nextSecMatch && nextSecMatch.index !== undefined
    ? afterStart.slice(0, nextSecMatch.index)
    : afterStart;
  const parts = sectionText.split(/(?=^###\s+Idea\s+)/m).filter((p) => /^###\s+Idea\s+/.test(p.trim()));
  const newPaperSet = new Set(newPapers);
  const ideas = [];

  for (const part of parts) {
    const cleanPart = part.trim();
    const headerMatch = cleanPart.match(/^###\s+Idea\s+(\d+)[（(]?([^：:\n]*?)[）)]?[：:]\s*(.+)$/m);
    let index = ideas.length + 1;
    let priorityTag = '';
    let rawTitle = cleanPart.split('\n')[0].replace(/^###\s+/, '').trim();

    if (headerMatch) {
      index = Number(headerMatch[1]);
      priorityTag = headerMatch[2].trim();
      rawTitle = headerMatch[3].trim();
    }

    const badges = [];
    if (priorityTag) badges.push(priorityTag);

    const badgeCodeMatch = rawTitle.match(/`\[([^\]]+)\]`\s*$/);
    let title = rawTitle;
    if (badgeCodeMatch) {
      title = rawTitle.slice(0, badgeCodeMatch.index).trim();
      for (const b of badgeCodeMatch[1].split('|')) {
        const trimmed = b.trim();
        if (trimmed) badges.push(trimmed);
      }
    }

    const bodyAfterHeader = cleanPart.replace(/^###[^\n]*\n+/, '').replace(/\n+---\s*$/, '').trim();
    const lineageMatch = bodyAfterHeader.match(/^-\s*\*\*来源血统\*\*[：:]\s*(.+)$/m);
    const motivationMatch = bodyAfterHeader.match(/^-\s*\*\*目标痛点与动机\*\*[：:]\s*(.+)$/m);
    const mermaidMatch = bodyAfterHeader.match(/```mermaid\s*\n([\s\S]*?)```/);

    const referencedPapers = extractIds(bodyAfterHeader, /\bP\d{3}\b/g);
    const referencedModules = extractIds(bodyAfterHeader, /\bM\d{3}\b/g);
    const isCrossDay =
      badges.some((b) => b.includes('跨日')) ||
      referencedPapers.some((pid) => !newPaperSet.has(pid));

    ideas.push({
      key: `${date}#idea-${index}`,
      reportDate: date,
      index,
      title,
      badges,
      lineage: lineageMatch ? lineageMatch[1].trim() : '',
      motivation: motivationMatch ? motivationMatch[1].trim() : '',
      mermaid: mermaidMatch ? mermaidMatch[1].trim() : '',
      scores: parseIdeaScores(bodyAfterHeader),
      referencedPapers,
      referencedModules,
      isCrossDay,
      bodyMarkdown: bodyAfterHeader,
    });
  }

  return ideas;
}

function parseDailyReports(rootDir) {
  const dir = path.join(rootDir, 'daily-ideas');
  if (!fs.existsSync(dir)) return [];

  const files = fs.readdirSync(dir).filter((f) => f.endsWith('.md')).sort().reverse();
  const reports = [];

  for (const file of files) {
    const raw = fs.readFileSync(path.join(dir, file), 'utf-8');
    const { data, body } = parseFrontmatter(raw);
    const date = String(data.date || file.replace(/\.md$/, ''));
    const newPapers = Array.isArray(data.new_papers) ? data.new_papers : [];
    const reusedPapers = Array.isArray(data.reused_papers) ? data.reused_papers : [];

    const h1Match = body.match(/^#\s+(.+)$/m);
    const title = h1Match ? h1Match[1].trim() : `每日论文 Idea 报告 · ${date}`;

    const summaryMatch = body.match(/^>\s*\*\*今日总览\*\*[：:]\s*(.+)$/m);
    const summary = summaryMatch ? summaryMatch[1].trim() : '';

    const verdictMatch = body.match(/^-\s*\*\*总体判定\*\*[：:]\s*(.+)$/m);
    const verdict = verdictMatch ? verdictMatch[1].trim() : '';

    const ideas = parseIdeasFromReport(body, date, newPapers);

    reports.push({
      id: file.replace(/\.md$/, ''),
      file: `daily-ideas/${file}`,
      date,
      dayIndex: Number(data.day_index || 1),
      title,
      summary,
      verdict,
      newPapers,
      reusedPapers,
      ideasCount: ideas.length,
      ideas,
      bodyMarkdown: body,
    });
  }

  return reports.sort((a, b) => b.date.localeCompare(a.date));
}

function readIdeaStatus(rootDir) {
  const statusPath = path.join(rootDir, 'knowledge-base', 'idea-status.json');
  if (!fs.existsSync(statusPath)) {
    fs.mkdirSync(path.dirname(statusPath), { recursive: true });
    fs.writeFileSync(statusPath, '{}\n', 'utf-8');
    return {};
  }
  try {
    const parsed = JSON.parse(fs.readFileSync(statusPath, 'utf-8'));
    return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function buildGraph(papers, modules, reports) {
  const nodes = [];
  const edges = [];
  const edgeKeys = new Set();

  const addEdge = (from, to, kind, crossDay = false) => {
    const k = `${from}->${to}:${kind}`;
    if (edgeKeys.has(k)) return;
    edgeKeys.add(k);
    edges.push({ from, to, kind, crossDay });
  };

  const paperMap = new Map(papers.map((p) => [p.id, p]));
  const moduleMap = new Map(modules.map((m) => [m.id, m]));

  for (const p of papers) {
    nodes.push({
      id: p.id,
      type: 'paper',
      label: `${p.id} · ${p.shortTitle.split(/[（(:：]/)[0].trim()}`,
      sublabel: p.venueYear,
      date: p.dateAdded,
    });
  }

  for (const m of modules) {
    nodes.push({
      id: m.id,
      type: 'module',
      label: `${m.id} · ${m.name.split(/[（(]/)[0].trim()}`,
      sublabel: m.sourcePaper,
      plugAndPlay: m.plugAndPlay,
      date: paperMap.get(m.sourcePaper)?.dateAdded || '',
    });
    if (paperMap.has(m.sourcePaper)) {
      addEdge(m.sourcePaper, m.id, 'extracts', false);
    }
  }

  for (const r of reports) {
    const newPaperSet = new Set(r.newPapers);
    for (const idea of r.ideas) {
      const shortIdeaLabel = idea.title.split(/[—\-:：]/)[0].trim();
      nodes.push({
        id: idea.key,
        type: 'idea',
        label: `D${r.dayIndex}·Idea ${idea.index}`,
        sublabel: shortIdeaLabel,
        date: r.date,
        crossDay: idea.isCrossDay,
      });

      const linkedModules = idea.referencedModules.filter((mid) => moduleMap.has(mid));
      const coveredPapers = new Set();

      for (const mid of linkedModules) {
        const mod = moduleMap.get(mid);
        const isCross = Boolean(mod.sourcePaper && !newPaperSet.has(mod.sourcePaper));
        addEdge(mid, idea.key, 'inspires', isCross);
        if (mod.sourcePaper) coveredPapers.add(mod.sourcePaper);
      }

      for (const pid of idea.referencedPapers) {
        if (!paperMap.has(pid) || coveredPapers.has(pid)) continue;
        addEdge(pid, idea.key, 'inspires', !newPaperSet.has(pid));
      }
    }
  }

  return { nodes, edges };
}

export function buildKnowledgeBaseData(rootDir = DEFAULT_ROOT) {
  const papers = parsePapers(rootDir);
  const modules = parseModuleBank(rootDir);
  const reports = parseDailyReports(rootDir);
  const ideaStatus = readIdeaStatus(rootDir);
  const graph = buildGraph(papers, modules, reports);

  const allIdeas = reports.flatMap((r) => r.ideas);
  const crossDayIdeaCount = allIdeas.filter((i) => i.isCrossDay).length;
  const starredCount = allIdeas.filter((i) => Boolean(ideaStatus[i.key]?.starred)).length;
  const validatedCount = allIdeas.filter((i) => ideaStatus[i.key]?.status === 'validated').length;
  const runningCount = allIdeas.filter((i) => ideaStatus[i.key]?.status === 'running').length;

  return {
    generatedAt: new Date().toISOString(),
    stats: {
      paperCount: papers.length,
      moduleCount: modules.length,
      reportCount: reports.length,
      ideaCount: allIdeas.length,
      crossDayIdeaCount,
      starredCount,
      runningCount,
      validatedCount,
    },
    papers,
    modules,
    reports,
    ideaStatus,
    graph,
  };
}

export function writeWebDataFiles(data, rootDir = DEFAULT_ROOT) {
  const webDir = path.join(rootDir, 'web');
  fs.mkdirSync(webDir, { recursive: true });
  const jsonText = JSON.stringify(data, null, 2);
  fs.writeFileSync(path.join(webDir, 'data.json'), `${jsonText}\n`, 'utf-8');
  fs.writeFileSync(
    path.join(webDir, 'data.js'),
    `window.__DAILY_IDEA_DATA__ = ${jsonText};\n`,
    'utf-8'
  );
}

const isMain = process.argv[1] && path.resolve(process.argv[1]) === __filename;
if (isMain) {
  const data = buildKnowledgeBaseData(DEFAULT_ROOT);
  writeWebDataFiles(data, DEFAULT_ROOT);
  console.log(
    `[build-data] 已更新 web/data.json 与 web/data.js | 论文 ${data.stats.paperCount} · 模块 ${data.stats.moduleCount} · 报告 ${data.stats.reportCount} · Idea ${data.stats.ideaCount}`
  );
}
