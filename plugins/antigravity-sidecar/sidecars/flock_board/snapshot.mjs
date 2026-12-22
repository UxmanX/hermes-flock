/**
 * Pure read-only snapshot projection for Hermes Flock Board Antigravity sidecar.
 * Zero Node I/O imports — trivially testable and schema-aligned with ui_server.py.
 */

const FAMILY_LABELS = {
  anthropic: 'Anthropic',
  openai: 'OpenAI',
  google: 'Google',
  deepseek: 'DeepSeek',
  xai: 'xAI',
  meta: 'Meta',
  mistral: 'Mistral',
  qwen: 'Qwen',
  local: 'Local',
  other: 'Other',
};

export function inferFamilyBadge(model, provider = '') {
  const m = String(model || '').trim().toLowerCase();
  const p = String(provider || '').trim().toLowerCase();
  if (!m && !p) return { family: 'other', label: 'Other' };
  if (/^(ollama|lmstudio|vllm|llamacpp|llama\.cpp|local)[/:]/.test(m) || ['ollama', 'lmstudio', 'vllm', 'local'].includes(p)) {
    return { family: 'local', label: 'Local' };
  }
  if (m.includes('claude') || m.includes('opus') || m.includes('sonnet') || m.includes('haiku') || p.includes('anthropic')) {
    return { family: 'anthropic', label: 'Anthropic' };
  }
  if (m.includes('deepseek') || p.includes('deepseek')) return { family: 'deepseek', label: 'DeepSeek' };
  if (m.includes('gemini') || m.includes('gemma') || p.includes('google')) return { family: 'google', label: 'Google' };
  if (m.includes('grok') || p.includes('xai') || p.includes('x.ai')) return { family: 'xai', label: 'xAI' };
  if (m.includes('mistral') || m.includes('mixtral') || m.includes('codestral') || p.includes('mistral')) {
    return { family: 'mistral', label: 'Mistral' };
  }
  if (m.includes('qwen') || m.includes('qwq') || p.includes('qwen')) return { family: 'qwen', label: 'Qwen' };
  if (m.includes('llama') || p.includes('meta')) return { family: 'meta', label: 'Meta' };
  if (
    m.includes('gpt-') || m.includes('gpt4') || m.includes('gpt5') || m.includes('codex') || m.includes('chatgpt')
    || /(^|[-_/:.])o[134]($|[-_/:.])/.test(m) || p.includes('openai')
  ) {
    return { family: 'openai', label: 'OpenAI' };
  }
  return { family: 'other', label: FAMILY_LABELS.other };
}

function tokenTotal(tokens) {
  if (!tokens || typeof tokens !== 'object') return 0;
  const total = Number(tokens.total || 0);
  if (total > 0) return total;
  return Number(tokens.input || 0) + Number(tokens.output || 0);
}

function statusRank(status) {
  const s = String(status || '').toLowerCase();
  if (s === 'starting' || s === 'running') return 0;
  if (s === 'idle' || s === 'completed' || s === 'done') return 1;
  if (s === 'standby') return 2;
  if (s === 'interrupted_or_recovered') return 3;
  if (s === 'failed' || s === 'cancelled' || s === 'error') return 4;
  return 5;
}

function normalizeMode(mode) {
  const raw = String(mode || 'flock').trim().toLowerCase().replace(/-/g, '_');
  if (raw === 'swarm_loop') return 'flock_loop';
  if (raw === 'swarm') return 'flock';
  return raw || 'flock';
}

function normalizeWorker(raw, liveEntry = null, { capResponse = 3000, capEvents = 20 } = {}) {
  const wid = String(raw.worker_id || '');
  const status = String(raw.status || liveEntry?.status || 'unknown');
  const isRunning = status === 'starting' || status === 'running';
  const live = liveEntry && typeof liveEntry === 'object' ? liveEntry : null;
  const liveMatches = Boolean(
    live && (!raw.run_id || !live.turn_run_id || String(live.turn_run_id) === String(raw.run_id)),
  );

  const modelDisplay = String(
    raw.resolved_model || raw.model || raw.requested_model || live?.resolved_model || live?.model || 'default',
  );
  const inferred = inferFamilyBadge(modelDisplay, raw.provider || live?.provider || '');
  const family = String(raw.family || live?.family || inferred.family).toLowerCase();
  const famLabel = String(raw.family_label || live?.family_label || FAMILY_LABELS[family] || inferred.label);

  const fullResp = String(raw.last_response || live?.last_response || '');
  const respTruncated = capResponse > 0 && fullResp.length > capResponse;
  const eventsSrc = (isRunning && liveMatches && Array.isArray(live?.recent_events))
    ? live.recent_events
    : (Array.isArray(raw.recent_events) ? raw.recent_events : (Array.isArray(live?.recent_events) ? live.recent_events : []));
  const tokens = raw.tokens || live?.tokens || {};

  return {
    worker_id: wid,
    run_id: raw.swarm_id || raw.orchestration_run_id || live?.swarm_id || raw.run_id || null,
    turn_run_id: raw.turn_run_id || raw.run_id || null,
    name: String(raw.name || live?.name || wid),
    role: raw.role || live?.role || null,
    profile: String(raw.profile || live?.profile || 'default'),
    model: modelDisplay,
    family,
    family_label: famLabel,
    status,
    current_activity: String((isRunning && liveMatches && live?.current_activity) || raw.current_activity || status),
    live_text: (isRunning && liveMatches && live) ? String(live.live_text || '') : '',
    session_id: raw.session_id || live?.session_id || null,
    cwd: raw.worktree_path || raw.cwd || live?.worktree_path || null,
    worktree_path: raw.worktree_path || live?.worktree_path || null,
    worktree_branch: raw.worktree_branch || live?.worktree_branch || null,
    turn_count: Number(raw.turn_count || live?.turn_count || 0),
    created_at: raw.created_at || live?.turn_started_at || null,
    updated_at: raw.updated_at || live?.updated_at || null,
    turn_started_at: raw.turn_started_at || live?.turn_started_at || null,
    finished_at: raw.finished_at || live?.finished_at || null,
    duration_ms: raw.duration_ms ?? live?.duration_ms ?? null,
    tokens,
    token_total: tokenTotal(tokens),
    last_error: raw.last_error || live?.last_error || null,
    last_response: respTruncated
      ? `${fullResp.slice(0, capResponse)}\n... [truncated — click worker to load full output]`
      : fullResp,
    response_truncated: respTruncated,
    response_chars: fullResp.length,
    recent_events: capEvents > 0 ? eventsSrc.slice(-capEvents) : eventsSrc,
  };
}

function enrichSummary(run) {
  const summ = run.summary && typeof run.summary === 'object' ? { ...run.summary } : {};
  const mode = normalizeMode(run.mode);
  if (mode === 'race') {
    if (run.diffs && typeof run.diffs === 'object' && !summ.candidates) summ.candidates = run.diffs;
    if (run.verdict && typeof run.verdict === 'object') {
      if (!summ.winner_label) summ.winner_label = run.verdict.winner_label || run.verdict.winner || null;
      if (!summ.winner_model) summ.winner_model = run.verdict.winner_model || null;
      if (!summ.winner_family) summ.winner_family = run.verdict.winner_family || null;
      if (!summ.merge_command) summ.merge_command = run.verdict.merge_command || null;
      if (!summ.judge) {
        summ.judge = run.verdict.judge || {
          model: run.verdict.judge_model || run.verdict.model || null,
          family: run.verdict.judge_family || run.verdict.family || null,
          status: run.verdict.status || 'completed',
          verdict: run.verdict.summary || run.verdict.verdict || '',
        };
      }
    }
  } else if (mode === 'council' && run.verdict && typeof run.verdict === 'object') {
    if (!summ.winner) summ.winner = run.verdict.winner || run.verdict.winner_label || null;
    if (!summ.ranking) summ.ranking = run.verdict.ranking || [];
    if (!summ.judge) {
      summ.judge = run.verdict.judge || {
        model: run.verdict.judge_model || run.verdict.model || null,
        family: run.verdict.judge_family || run.verdict.family || null,
        status: run.verdict.status || 'completed',
        verdict_and_synthesis: run.verdict.summary || run.verdict.synthesized_plan || '',
      };
    }
    if (!summ.anonymized_map && run.verdict.model_map) summ.anonymized_map = run.verdict.model_map;
  } else if (mode === 'build_verify' && run.verdict && typeof run.verdict === 'object') {
    if (!summ.verdict) summ.verdict = run.verdict.verdict || run.verdict.status || null;
    if (!summ.verifier_model) summ.verifier_model = run.verdict.judge_model || run.verdict.verifier_model || null;
    if (!summ.verifier_family) summ.verifier_family = run.verdict.judge_family || run.verdict.verifier_family || null;
    if (!summ.rounds) summ.rounds = run.verdict.rounds || [];
  }
  return summ;
}

export function buildDemoSnapshot(selectedRunId = null) {
  const baseTs = 1766350000;
  const runs = [
    {
      run_id: 'race-rate-limiter',
      title: 'Async Token-Bucket Rate Limiter',
      mode: 'race',
      preset: 'balanced',
      status: 'completed',
      goal: 'Implement a cancellation-safe async token bucket with deterministic tests.',
      created_at: baseTs,
      updated_at: baseTs + 24,
      duration_ms: 24100,
      badge_text: '★ Winner: A',
      badge_tone: 'pass',
      summary: {
        winner_label: 'Candidate A',
        winner_model: 'claude-opus-4',
        winner_family: 'anthropic',
        verify_cmd: 'pytest -q',
        base_sha: '7c4e91a',
        merge_command: 'hermes-flock merge racer-a',
        judge: {
          model: 'gemini-2.5-pro',
          family: 'google',
          status: 'completed',
          duration_ms: 4800,
          verdict: '**Candidate A (`claude-opus-4`) wins** with `+142 / -31` diff and 24/24 tests passing in 1.4s.',
        },
        candidates: {
          'Candidate A': {
            model: 'claude-opus-4',
            family: 'anthropic',
            worktree_branch: 'flock/race-a-claude-opus-4',
            diff_additions: 142,
            diff_deletions: 31,
            duration_ms: 14200,
            verify: { passed: true, exit_code: 0, summary: '24 passed', elapsed_s: 1.4 },
          },
          'Candidate B': {
            model: 'gpt-5',
            family: 'openai',
            worktree_branch: 'flock/race-b-gpt-5',
            diff_additions: 188,
            diff_deletions: 44,
            duration_ms: 16800,
            verify: { passed: true, exit_code: 0, summary: '24 passed', elapsed_s: 1.9 },
          },
          'Candidate C': {
            model: 'deepseek-r1',
            family: 'deepseek',
            worktree_branch: 'flock/race-c-deepseek-r1',
            diff_additions: 96,
            diff_deletions: 18,
            duration_ms: 18400,
            verify: { passed: false, exit_code: 1, summary: '2 failed', elapsed_s: 2.1 },
          },
        },
      },
      board: [
        { seq: 1, ts: baseTs + 1, kind: 'brief', sender: 'coordinator', to: '@all', text: '@all 3 isolated worktrees hydrated from 7c4e91a.' },
        { seq: 2, ts: baseTs + 14, kind: 'handoff', sender: 'racer-a', to: '@judge', text: '@judge Patch ready (+142/-31). pytest -q: 24 passed.' },
        { seq: 3, ts: baseTs + 24, kind: 'verdict', sender: 'judge', to: '@coordinator', text: '@coordinator [done] Winner: @racer-a (claude-opus-4).' },
      ],
    },
    {
      run_id: 'council-cache-invalidation',
      title: 'Event-Driven Cache Invalidation',
      mode: 'council',
      preset: 'balanced',
      status: 'completed',
      goal: 'Design a multi-region cache invalidation architecture.',
      created_at: baseTs - 420,
      updated_at: baseTs - 392,
      duration_ms: 27600,
      badge_text: '3 Families',
      badge_tone: 'run',
      summary: {
        winner: 'Proposal A',
        ranking: ['Proposal A', 'Proposal B', 'Proposal C'],
        judge: {
          model: 'grok-3',
          family: 'xai',
          status: 'completed',
          duration_ms: 5400,
          verdict_and_synthesis: 'Blind ranking: **Proposal A > Proposal B > Proposal C**. Adopted versioned invalidation bus with regional circuit breakers.',
        },
        anonymized_map: {
          'Proposal A': { model: 'claude-opus-4', family: 'anthropic', status: 'completed', duration_ms: 11200, tokens: { total: 4580 }, response: 'Monotonic version tokens with bounded invalidation stream.' },
          'Proposal B': { model: 'gpt-5', family: 'openai', status: 'completed', duration_ms: 12800, tokens: { total: 4720 }, response: 'Regional stream fan-out with jittered TTLs and circuit breakers.' },
          'Proposal C': { model: 'deepseek-r1', family: 'deepseek', status: 'completed', duration_ms: 15900, tokens: { total: 4990 }, response: 'Write-behind invalidation tombstones with probabilistic refresh.' },
        },
      },
      board: [
        { seq: 1, ts: baseTs - 420, kind: 'brief', sender: 'coordinator', to: '@all', text: '@all Blind cross-family council started.' },
        { seq: 2, ts: baseTs - 392, kind: 'done', sender: 'redteam-judge', to: '@coordinator', text: '@coordinator [done] Ranking finalized: A > B > C.' },
      ],
    },
  ];

  const workers = [
    { worker_id: 'w-racer-a', run_id: 'race-rate-limiter', name: 'racer-a', role: 'builder', profile: 'default', model: 'claude-opus-4', family: 'anthropic', family_label: 'Anthropic', status: 'idle', current_activity: 'Winner ★ · 24 passed', duration_ms: 14200, tokens: { total: 10640 }, token_total: 10640, last_response: 'Implemented cancellation-safe token bucket.', recent_events: [] },
    { worker_id: 'w-racer-b', run_id: 'race-rate-limiter', name: 'racer-b', role: 'builder', profile: 'default', model: 'gpt-5', family: 'openai', family_label: 'OpenAI', status: 'idle', current_activity: 'Completed · 24 passed', duration_ms: 16800, tokens: { total: 11310 }, token_total: 11310, last_response: 'Implemented token bucket with lock wrapper.', recent_events: [] },
    { worker_id: 'w-racer-c', run_id: 'race-rate-limiter', name: 'racer-c', role: 'reasoner', profile: 'default', model: 'deepseek-r1', family: 'deepseek', family_label: 'DeepSeek', status: 'failed', current_activity: 'Verify FAIL · 2 failed', duration_ms: 18400, tokens: { total: 11520 }, token_total: 11520, last_error: '2 deadline tests failed', last_response: '', recent_events: [] },
    { worker_id: 'w-judge', run_id: 'race-rate-limiter', name: 'diff-judge', role: 'verifier', profile: 'default', model: 'gemini-2.5-pro', family: 'google', family_label: 'Google', status: 'idle', current_activity: 'Crowned Candidate A', duration_ms: 4800, tokens: { total: 7220 }, token_total: 7220, last_response: 'Candidate A selected.', recent_events: [] },
    { worker_id: 'w-redteam', run_id: 'council-cache-invalidation', name: 'redteam-judge', role: 'redteam', profile: 'default', model: 'grok-3', family: 'xai', family_label: 'xAI', status: 'idle', current_activity: 'Council judged · A > B > C', duration_ms: 5400, tokens: { total: 10440 }, token_total: 10440, last_response: 'Synthesized proposals A/B/C.', recent_events: [] },
  ];

  const selectedRun = runs.find((r) => r.run_id === selectedRunId) || runs[0];
  return {
    version: '0.1.0',
    mode: 'demo',
    demo: true,
    has_live_data: false,
    telemetry_path: 'built-in://demo',
    kpis: {
      running: 0,
      idle: 4,
      failed: 1,
      total_workers: workers.length,
      total_tokens: workers.reduce((acc, w) => acc + w.token_total, 0),
      run_count: runs.length,
      families: ['anthropic', 'deepseek', 'google', 'openai', 'xai'],
    },
    focus_run_id: selectedRun.run_id,
    runs: runs.map((r) => ({
      run_id: r.run_id,
      title: r.title,
      mode: r.mode,
      preset: r.preset,
      status: r.status,
      board_count: r.board.length,
      running_count: 0,
      badge_text: r.badge_text,
      badge_tone: r.badge_tone,
    })),
    selected_run: selectedRun,
    sibling_highlights: [],
    workers,
    raw_meta: { telemetry_path: 'built-in://demo', state_path: 'built-in://demo', bytes: 0, exists: true },
  };
}

export function buildSnapshot(stateObj, liveObj, selectedRunId = null, rawMeta = null) {
  const stateWorkers = (stateObj && stateObj.workers) || {};
  const liveWorkers = (liveObj && liveObj.workers) || {};

  const merged = [];
  const seen = new Set();
  for (const [wid, raw] of Object.entries(stateWorkers)) {
    if (!raw || raw.status === 'deleted') continue;
    seen.add(wid);
    merged.push(normalizeWorker(raw, liveWorkers[wid] || null));
  }
  for (const [wid, liveW] of Object.entries(liveWorkers)) {
    if (seen.has(wid) || !liveW || liveW.status === 'deleted') continue;
    merged.push(normalizeWorker(liveW, liveW));
  }
  merged.sort((a, b) => {
    const r = statusRank(a.status) - statusRank(b.status);
    if (r !== 0) return r;
    return Number(b.created_at || 0) - Number(a.created_at || 0);
  });

  let running = 0;
  let idle = 0;
  let failed = 0;
  let totalTokens = 0;
  const runningByRun = new Map();
  for (const w of merged) {
    if (w.status === 'starting' || w.status === 'running') {
      running += 1;
      if (w.run_id) runningByRun.set(w.run_id, (runningByRun.get(w.run_id) || 0) + 1);
    } else if (w.status === 'idle' || w.status === 'completed') {
      idle += 1;
    } else if (w.status === 'failed' || w.status === 'cancelled') {
      failed += 1;
    }
    totalTokens += w.token_total;
  }

  const combinedRuns = new Map();
  for (const [sid, sw] of Object.entries((stateObj && stateObj.swarms) || {})) {
    if (!sw || typeof sw !== 'object') continue;
    const rid = String(sw.swarm_id || sid);
    combinedRuns.set(rid, {
      run_id: rid,
      title: sw.title || rid,
      mode: normalizeMode(sw.mode),
      preset: sw.preset || null,
      status: sw.status || 'active',
      goal: sw.goal || '',
      created_at: sw.created_at || null,
      updated_at: sw.updated_at || null,
      roster: Array.isArray(sw.roster) ? sw.roster : [],
      board: Array.isArray(sw.board) ? sw.board : [],
      summary: sw.summary || null,
      diffs: sw.diffs || null,
      verdict: sw.verdict || null,
    });
  }

  for (const [rid, lr] of Object.entries((liveObj && liveObj.runs) || {})) {
    if (!lr || typeof lr !== 'object') continue;
    const key = String(lr.run_id || rid);
    const base = combinedRuns.get(key) || {};
    combinedRuns.set(key, {
      ...base,
      run_id: key,
      title: lr.title || base.title || key,
      mode: normalizeMode(lr.mode || base.mode),
      preset: lr.preset ?? base.preset ?? null,
      status: lr.status || base.status || 'running',
      goal: lr.goal || base.goal || '',
      created_at: lr.created_at || base.created_at || null,
      updated_at: lr.updated_at || base.updated_at || null,
      roster: Array.isArray(lr.roster) && lr.roster.length ? lr.roster : (base.roster || []),
      board: Array.isArray(lr.board) && lr.board.length ? lr.board : (base.board || []),
      summary: lr.summary ?? base.summary ?? null,
      diffs: lr.diffs ?? base.diffs ?? null,
      verdict: lr.verdict ?? base.verdict ?? null,
    });
  }

  const runs = Array.from(combinedRuns.values()).map((r) => {
    const rCount = runningByRun.get(r.run_id) || 0;
    return {
      ...r,
      status: rCount > 0 ? 'running' : r.status,
      summary: enrichSummary(r),
    };
  });
  runs.sort((a, b) => Number(b.updated_at || b.created_at || 0) - Number(a.updated_at || a.created_at || 0));

  const runHeaders = runs.map((r) => ({
    run_id: r.run_id,
    title: r.title,
    mode: r.mode,
    preset: r.preset,
    status: r.status,
    created_at: r.created_at,
    updated_at: r.updated_at,
    board_count: (r.board || []).length,
    running_count: runningByRun.get(r.run_id) || 0,
  }));

  const focusId = selectedRunId || liveObj?.active_run_id || (runs[0]?.run_id || '__all__');
  let selectedRun = null;
  if (focusId === '__standalone__') {
    selectedRun = null;
  } else if (focusId === '__all__') {
    selectedRun = runs[0] || null;
  } else {
    selectedRun = runs.find((r) => r.run_id === focusId) || runs[0] || null;
  }

  let viewWorkers;
  if (focusId === '__standalone__') {
    viewWorkers = merged.filter((w) => !w.run_id);
  } else if (focusId === '__all__' || !selectedRun) {
    viewWorkers = merged;
  } else {
    const matched = merged.filter((w) => w.run_id === selectedRun.run_id);
    viewWorkers = matched.length ? matched : merged;
  }

  const families = Array.from(new Set(merged.map((w) => w.family || 'other'))).sort();
  return {
    version: '0.1.0',
    mode: 'live',
    demo: false,
    has_live_data: Boolean(runs.length || merged.length),
    telemetry_path: rawMeta?.telemetry_path || '',
    kpis: {
      running,
      idle,
      failed,
      total_workers: merged.length,
      total_tokens: totalTokens,
      run_count: runs.length,
      families,
    },
    focus_run_id: focusId,
    runs: runHeaders,
    selected_run: selectedRun,
    sibling_highlights: [],
    workers: viewWorkers,
    raw_meta: rawMeta || {},
  };
}

export function buildWorkerDetail(stateObj, liveObj, workerId) {
  const stateWorkers = (stateObj && stateObj.workers) || {};
  const liveWorkers = (liveObj && liveObj.workers) || {};
  const raw = stateWorkers[workerId] || liveWorkers[workerId];
  if (!raw) return null;
  return {
    ...normalizeWorker(raw, liveWorkers[workerId] || null, { capResponse: 0, capEvents: 0 }),
    last_prompt_preview: raw.last_prompt_preview || '',
    stderr_tail: raw.stderr_tail || '',
  };
}
