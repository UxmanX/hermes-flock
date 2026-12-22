/**
 * Read-only Antigravity Sidecar backend for hermes-flock.
 *
 * Reads flock_live.json and flock_state.json strictly on HTTP request using
 * mtime/size caching (zero idle timers, zero background daemons).
 */

import { existsSync, readFileSync, statSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SidecarApp, Response } from 'sidecar_sdk';
import { buildDemoSnapshot, buildSnapshot, buildWorkerDetail } from './snapshot.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const MAX_STATE_BYTES = 16 * 1024 * 1024;
const MAX_RAW_BYTES = 512 * 1024;

function defaultStateDir() {
  const envDir = process.env.HERMES_FLOCK_STATE_DIR;
  if (envDir && envDir.trim()) {
    return envDir.trim().replace(/^~(?=$|[\\/])/, homedir());
  }
  const home = homedir();
  if (process.platform === 'win32') {
    const base = process.env.LOCALAPPDATA || join(home, 'AppData', 'Local');
    return join(base, 'hermes-flock');
  }
  if (process.platform === 'darwin') {
    return join(home, 'Library', 'Application Support', 'hermes-flock');
  }
  const xdg = process.env.XDG_STATE_HOME || join(home, '.local', 'state');
  return join(xdg, 'hermes-flock');
}

function resolvePaths() {
  const home = homedir();
  const baseDir = defaultStateDir();
  const stateOverride = process.env.HERMES_FLOCK_STATE_PATH;
  const statePath = stateOverride
    ? stateOverride.replace(/^~(?=$|[\\/])/, home)
    : join(baseDir, 'flock_state.json');

  const liveOverride = process.env.HERMES_FLOCK_LIVE_PATH;
  const livePath = liveOverride
    ? liveOverride.replace(/^~(?=$|[\\/])/, home)
    : join(dirname(statePath), 'flock_live.json');

  return { statePath, livePath };
}

const { statePath: STATE_PATH, livePath: LIVE_PATH } = resolvePaths();
const cache = new Map();

function statInfo(path) {
  try {
    const s = statSync(path);
    return { exists: true, mtimeMs: Math.trunc(s.mtimeMs), size: s.size, sig: `${Math.trunc(s.mtimeMs)}:${s.size}` };
  } catch {
    return { exists: false, mtimeMs: 0, size: 0, sig: '0:0' };
  }
}

function readJsonCached(path, fallback) {
  const st = statInfo(path);
  if (!st.exists || st.size === 0 || st.size > MAX_STATE_BYTES) {
    return { sig: st.sig, size: st.size, data: fallback };
  }
  const hit = cache.get(path);
  if (hit && hit.sig === st.sig) {
    return { sig: st.sig, size: st.size, data: hit.data };
  }
  try {
    const parsed = JSON.parse(readFileSync(path, 'utf-8'));
    if (parsed && typeof parsed === 'object') {
      cache.set(path, { sig: st.sig, data: parsed });
      return { sig: st.sig, size: st.size, data: parsed };
    }
  } catch {
    if (hit) return { sig: hit.sig, size: st.size, data: hit.data };
  }
  return { sig: st.sig, size: st.size, data: fallback };
}

const STATIC_ASSETS = {
  '/styles.css': [join(__dirname, 'styles.css'), 'text/css; charset=utf-8'],
  '/app.js': [join(__dirname, 'app.js'), 'application/javascript; charset=utf-8'],
  '/logo.svg': [join(__dirname, '..', '..', 'assets', 'logo.svg'), 'image/svg+xml'],
};

const app = new SidecarApp();

app.page('/', () => readFileSync(join(__dirname, 'index.html'), 'utf-8'));

for (const [route, [filePath, contentType]] of Object.entries(STATIC_ASSETS)) {
  app.api(
    route,
    () => new Response(readFileSync(filePath, 'utf-8'), { contentType }),
    'GET',
  );
}

app.api('/api/health', () => ({
  ok: true,
  version: '0.1.0',
  mode: 'live',
  telemetry_path: LIVE_PATH,
  has_live_data: existsSync(LIVE_PATH),
}), 'GET');

function handleSnapshot(data = {}) {
  const runId = typeof (data.run_id || data.swarmId) === 'string' ? (data.run_id || data.swarmId) : '';
  const demoFlag = String(data.demo || '').toLowerCase();
  const useDemo = demoFlag === '1' || demoFlag === 'true';

  if (useDemo) {
    const etag = `demo|${runId}`;
    if (data.etag && data.etag === etag) return { unchanged: true, etag };
    return { unchanged: false, etag, ...buildDemoSnapshot(runId || null) };
  }

  const stateStat = statInfo(STATE_PATH);
  const liveStat = statInfo(LIVE_PATH);
  const etag = `${stateStat.sig}|${liveStat.sig}|${runId}`;
  if (data.etag && data.etag === etag) {
    return { unchanged: true, etag };
  }

  const stateEntry = readJsonCached(STATE_PATH, { version: 1, workers: {}, swarms: {} });
  const liveEntry = readJsonCached(LIVE_PATH, { version: 1, runs: {}, workers: {} });
  const snap = buildSnapshot(stateEntry.data, liveEntry.data, runId || null, {
    telemetry_path: LIVE_PATH,
    state_path: STATE_PATH,
    bytes: liveStat.size,
    exists: existsSync(LIVE_PATH),
  });

  return {
    unchanged: false,
    etag: `${stateEntry.sig}|${liveEntry.sig}|${runId}`,
    ...snap,
  };
}

app.api('/api/snapshot', handleSnapshot, 'GET');
app.api('/api/state', handleSnapshot, 'GET');

app.api('/api/worker', (data = {}) => {
  const wid = typeof data.id === 'string' ? data.id.trim() : '';
  if (!wid) return { worker: null, error: 'Missing worker id' };
  const stateEntry = readJsonCached(STATE_PATH, { version: 1, workers: {}, swarms: {} });
  const liveEntry = readJsonCached(LIVE_PATH, { version: 1, runs: {}, workers: {} });
  const detail = buildWorkerDetail(stateEntry.data, liveEntry.data, wid);
  if (!detail) return { worker: null, error: 'Worker not found' };
  return { worker: detail };
}, 'GET');

app.api('/api/raw', (data = {}) => {
  const kind = String(data.kind || 'telemetry').toLowerCase();
  const target = (kind === 'registry' || kind === 'state') ? STATE_PATH : LIVE_PATH;
  const st = statInfo(target);
  if (!st.exists) {
    return { kind, path: target, exists: false, size: 0, truncated: false, text: '' };
  }
  try {
    const raw = readFileSync(target, 'utf-8');
    const truncated = raw.length > MAX_RAW_BYTES;
    return {
      kind,
      path: target,
      exists: true,
      size: st.size,
      truncated,
      text: truncated ? raw.slice(0, MAX_RAW_BYTES) + '\n... [truncated]' : raw,
    };
  } catch (err) {
    return { kind, path: target, exists: true, size: st.size, truncated: false, error: String(err), text: '' };
  }
}, 'GET');

console.log(`[flock_board] reading telemetry from ${LIVE_PATH}`);
app.run();
