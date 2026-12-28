import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { buildKnowledgeBaseData, writeWebDataFiles } from './build-data.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = path.resolve(__dirname, '..');
const WEB_DIR = path.join(ROOT_DIR, 'web');
const PDFS_DIR = path.join(ROOT_DIR, 'pdfs');
const STATUS_PATH = path.join(ROOT_DIR, 'knowledge-base', 'idea-status.json');

const HOST = '127.0.0.1';
const BASE_PORT = Number(process.env.PORT || 4173);
const SHOULD_OPEN = process.argv.includes('--open');
const VALID_STATUSES = new Set(['pending', 'running', 'validated', 'rejected']);

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.pdf': 'application/pdf',
};

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(statusCode, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > 1024 * 1024) {
        reject(new Error('Payload too large'));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf-8').trim();
        resolve(raw ? JSON.parse(raw) : {});
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

function loadStatusMap() {
  if (!fs.existsSync(STATUS_PATH)) return {};
  try {
    const data = JSON.parse(fs.readFileSync(STATUS_PATH, 'utf-8'));
    return data && typeof data === 'object' && !Array.isArray(data) ? data : {};
  } catch {
    return {};
  }
}

function saveStatusMapAtomic(map) {
  fs.mkdirSync(path.dirname(STATUS_PATH), { recursive: true });
  const tmpPath = `${STATUS_PATH}.tmp.${process.pid}`;
  fs.writeFileSync(tmpPath, `${JSON.stringify(map, null, 2)}\n`, 'utf-8');
  fs.renameSync(tmpPath, STATUS_PATH);
}

function serveFileSafe(res, baseDir, relUrlPath, { inlinePdf = false } = {}) {
  let decoded;
  try {
    decoded = decodeURIComponent(relUrlPath);
  } catch {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad Request');
    return;
  }

  const normalized = path.normalize(decoded).replace(/^(\.\.(\/|\\|$))+/, '');
  const fullPath = path.resolve(baseDir, normalized);
  if (!fullPath.startsWith(baseDir + path.sep) && fullPath !== baseDir) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Forbidden');
    return;
  }
  if (!fs.existsSync(fullPath) || !fs.statSync(fullPath).isFile()) {
    res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Not Found');
    return;
  }

  const ext = path.extname(fullPath).toLowerCase();
  const headers = {
    'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
    'Cache-Control': ext === '.json' || ext === '.js' ? 'no-cache' : 'public, max-age=300',
  };
  if (inlinePdf && ext === '.pdf') {
    headers['Content-Disposition'] = `inline; filename*=UTF-8''${encodeURIComponent(path.basename(fullPath))}`;
  }
  res.writeHead(200, headers);
  fs.createReadStream(fullPath).pipe(res);
}

const server = http.createServer(async (req, res) => {
  const url = new URL(req.url || '/', `http://${req.headers.host || HOST}`);
  const pathname = url.pathname;

  try {
    if (req.method === 'GET' && pathname === '/api/data') {
      const data = buildKnowledgeBaseData(ROOT_DIR);
      writeWebDataFiles(data, ROOT_DIR);
      sendJson(res, 200, data);
      return;
    }

    if (req.method === 'POST' && pathname === '/api/rebuild') {
      const data = buildKnowledgeBaseData(ROOT_DIR);
      writeWebDataFiles(data, ROOT_DIR);
      sendJson(res, 200, { ok: true, stats: data.stats, generatedAt: data.generatedAt });
      return;
    }

    if (req.method === 'POST' && pathname === '/api/idea-status') {
      const body = await readJsonBody(req);
      const key = typeof body.key === 'string' ? body.key.trim() : '';
      if (!key) {
        sendJson(res, 400, { error: 'Missing idea key' });
        return;
      }

      const statusMap = loadStatusMap();
      const prev = statusMap[key] || { status: 'pending', note: '', starred: false };
      const nextStatus =
        body.status !== undefined
          ? VALID_STATUSES.has(body.status)
            ? body.status
            : null
          : prev.status;

      if (nextStatus === null) {
        sendJson(res, 400, { error: 'Invalid status value' });
        return;
      }

      const nextEntry = {
        status: nextStatus,
        note: body.note !== undefined ? String(body.note) : prev.note || '',
        starred: body.starred !== undefined ? Boolean(body.starred) : Boolean(prev.starred),
        updatedAt: new Date().toISOString(),
      };

      statusMap[key] = nextEntry;
      saveStatusMapAtomic(statusMap);

      const data = buildKnowledgeBaseData(ROOT_DIR);
      writeWebDataFiles(data, ROOT_DIR);

      sendJson(res, 200, { ok: true, key, entry: nextEntry, stats: data.stats });
      return;
    }

    if (req.method === 'GET' && pathname.startsWith('/pdfs/')) {
      const rel = pathname.slice('/pdfs/'.length);
      serveFileSafe(res, PDFS_DIR, rel, { inlinePdf: true });
      return;
    }

    if (req.method === 'GET') {
      const rel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
      serveFileSafe(res, WEB_DIR, rel);
      return;
    }

    sendJson(res, 405, { error: 'Method Not Allowed' });
  } catch (err) {
    console.error('[serve] error:', err);
    sendJson(res, 500, { error: err.message || 'Internal Server Error' });
  }
});

function startListening(port, maxPort = BASE_PORT + 10) {
  server.once('error', (err) => {
    if (err.code === 'EADDRINUSE' && port < maxPort) {
      startListening(port + 1, maxPort);
    } else {
      console.error('[serve] 无法启动服务:', err.message);
      process.exit(1);
    }
  });
  server.listen(port, HOST, () => {
    const initialData = buildKnowledgeBaseData(ROOT_DIR);
    writeWebDataFiles(initialData, ROOT_DIR);
    const url = `http://${HOST}:${port}`;
    console.log('');
    console.log('======================================================');
    console.log('  每日计算机论文 Idea 知识库 · 本地可视化服务已启动');
    console.log(`  访问地址: ${url}`);
    console.log(`  已加载: ${initialData.stats.paperCount} 篇论文 · ${initialData.stats.moduleCount} 个模块 · ${initialData.stats.ideaCount} 个 Idea`);
    console.log('  提示: 按 Ctrl+C 即可停止服务');
    console.log('======================================================');
    console.log('');
    if (SHOULD_OPEN) {
      try {
        spawn('cmd', ['/c', 'start', '', url], {
          detached: true,
          stdio: 'ignore',
          windowsHide: true,
        }).unref();
      } catch {}
    }
  });
}

startListening(BASE_PORT);
