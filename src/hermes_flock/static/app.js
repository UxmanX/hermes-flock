(() => {
  const $ = (id) => document.getElementById(id);

  const urlParams = new URLSearchParams(window.location.search);
  const initialDemoParam = urlParams.get('demo');

  const state = {
    etag: '',
    selectedRunId: '',
    demoMode: initialDemoParam === '1' || initialDemoParam === 'true' ? true : null,
    tab: 'overview',
    snap: null,
    expandedWorkers: new Set(),
    workerDetails: new Map(),
    rawKind: 'snapshot',
    boardSearch: '',
    followBoard: true,
    pollTimer: null,
    inFlight: false,
    themeManual: false,
  };

  /* -------------------- Theme -------------------- */
  function applyTheme(theme, persist = false) {
    const t = theme === 'light' ? 'light' : 'dark';
    document.documentElement.dataset.theme = t;
    const sun = $('theme-icon-sun');
    const moon = $('theme-icon-moon');
    if (sun && moon) {
      sun.classList.toggle('hidden', t === 'light');
      moon.classList.toggle('hidden', t === 'dark');
    }
    if (persist) {
      try { localStorage.setItem('hf_theme', t); } catch { /* ignore */ }
    }
  }

  function syncHostTheme() {
    if (state.themeManual) return;
    if (window.sidecar) {
      const probe = document.createElement('span');
      probe.style.cssText = 'position:absolute;visibility:hidden;color:var(--background,#080e1c)';
      document.documentElement.appendChild(probe);
      const c = getComputedStyle(probe).color;
      probe.remove();
      const nums = (c.match(/[\d.]+/g) || []).map(Number);
      if (nums.length >= 3) {
        const scale = c.startsWith('color(') ? 1 : 255;
        const [r, g, b] = nums.slice(0, 3).map((v) => v / scale);
        const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        applyTheme(lum < 0.5 ? 'dark' : 'light', false);
        return;
      }
    }
    let saved = null;
    try { saved = localStorage.getItem('hf_theme'); } catch { /* ignore */ }
    applyTheme(saved || 'dark', false);
  }

  syncHostTheme();
  if (window.sidecar) {
    new MutationObserver(syncHostTheme).observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['style'],
    });
  }

  /* -------------------- API Helpers -------------------- */
  async function apiGet(path, { etag = '' } = {}) {
    const isSidecar = Boolean(window.sidecar?.fetch);
    const fetcher = isSidecar ? window.sidecar.fetch.bind(window.sidecar) : fetch;
    const headers = {};
    if (etag && !isSidecar) headers['If-None-Match'] = etag;
    const res = await fetcher(path, { method: 'GET', headers });
    if (res.status === 304) {
      return { unchanged: true, etag: res.headers?.get?.('ETag') || etag };
    }
    if (!res.ok) throw new Error(`${path}: ${res.status}`);
    const data = await res.json();
    const resEtag = res.headers?.get?.('ETag') || data.etag || '';
    if (resEtag && !data.etag) data.etag = resEtag;
    return data;
  }

  /* -------------------- Formatters -------------------- */
  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (ch) => (
      { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]
    ));
  }

  function fmtTokens(tokens, preTotal) {
    const n = Number(
      preTotal
      || (tokens && (tokens.total || ((tokens.input || 0) + (tokens.output || 0))))
      || 0,
    );
    if (!n) return '--';
    return n >= 1000 ? `${(n / 1000).toFixed(1)}k tok` : `${n} tok`;
  }

  function fmtDur(ms, startedAt, isRunning) {
    let val = ms;
    if (isRunning && startedAt) {
      val = Math.max(0, Date.now() - Number(startedAt) * 1000);
    }
    if (val === null || val === undefined) return '--';
    const sec = Number(val) / 1000;
    if (sec < 60) return `${sec.toFixed(1)}s${isRunning ? '…' : ''}`;
    const mins = Math.floor(sec / 60);
    const rem = Math.floor(sec % 60);
    return `${mins}m ${String(rem).padStart(2, '0')}s${isRunning ? '…' : ''}`;
  }

  function fmtClock(tsSec) {
    if (!tsSec) return '';
    return new Date(Number(tsSec) * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  }

  function formatModeLabel(mode) {
    const m = String(mode || 'flock').toLowerCase();
    if (m === 'swarm_loop' || m === 'flock_loop' || m === 'flock-loop') return 'flock-loop';
    if (m === 'build_verify' || m === 'build-verify') return 'build-verify';
    if (m === 'swarm') return 'flock';
    return m;
  }

  function famClass(family) {
    const f = String(family || 'other').toLowerCase();
    const known = new Set(['anthropic', 'openai', 'deepseek', 'xai', 'google', 'meta', 'mistral', 'qwen', 'local']);
    return `fam-${known.has(f) ? f : 'other'}`;
  }

  function familyLabel(family, fallback) {
    if (fallback) return fallback;
    const labels = {
      anthropic: 'Anthropic',
      openai: 'OpenAI',
      deepseek: 'DeepSeek',
      xai: 'xAI',
      google: 'Google',
      meta: 'Meta',
      mistral: 'Mistral',
      qwen: 'Qwen',
      local: 'Local',
    };
    return labels[String(family || '').toLowerCase()] || 'Model';
  }

  function showToast(msg) {
    const el = $('toast');
    if (!el) return;
    el.textContent = msg;
    el.classList.remove('hidden');
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add('hidden'), 1800);
  }

  async function copyText(txt, label = 'Copied') {
    try {
      await navigator.clipboard.writeText(String(txt || ''));
      showToast(label);
    } catch {
      showToast('Clipboard unavailable');
    }
  }

  // Safe Markdown-lite renderer (escapes all HTML before formatting)
  function mdToHtml(raw) {
    const text = String(raw || '').trim();
    if (!text) return '<p class="card-sub">(empty)</p>';
    const parts = [];
    const fenceRe = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
    let last = 0;
    let match;
    while ((match = fenceRe.exec(text)) !== null) {
      if (match.index > last) parts.push({ type: 'md', val: text.slice(last, match.index) });
      parts.push({ type: 'code', lang: match[1] || '', val: match[2] });
      last = fenceRe.lastIndex;
    }
    if (last < text.length) parts.push({ type: 'md', val: text.slice(last) });

    const inlineFmt = (s) => esc(s)
      .replace(/`([^`\n]+)`/g, '<code>$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

    return parts.map((p) => {
      if (p.type === 'code') return `<pre><code>${esc(p.val)}</code></pre>`;
      const lines = p.val.split('\n');
      const out = [];
      let inList = false;
      for (const ln of lines) {
        const trimmed = ln.trim();
        if (!trimmed) {
          if (inList) { out.push('</ul>'); inList = false; }
          continue;
        }
        const hMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
        if (hMatch) {
          if (inList) { out.push('</ul>'); inList = false; }
          const tag = `h${Math.min(4, Math.max(2, hMatch[1].length))}`;
          out.push(`<${tag}>${inlineFmt(hMatch[2])}</${tag}>`);
          continue;
        }
        const liMatch = /^[-*•]\s+(.+)$/.exec(trimmed);
        if (liMatch) {
          if (!inList) { out.push('<ul>'); inList = true; }
          out.push(`<li>${inlineFmt(liMatch[1])}</li>`);
          continue;
        }
        if (inList) { out.push('</ul>'); inList = false; }
        out.push(`<p>${inlineFmt(trimmed)}</p>`);
      }
      if (inList) out.push('</ul>');
      return out.join('');
    }).join('');
  }

  function formatBoardText(raw) {
    return esc(raw)
      .replace(/(\[done\])/gi, '<span class="done-tag">$1</span>')
      .replace(/(^|[\s(])(@[a-zA-Z0-9_-]+)/g, '$1<span class="mention">$2</span>');
  }

  function kindClass(k) {
    const up = String(k || '').toUpperCase();
    if (up === 'DONE' || up === 'PASS' || up === 'VERDICT') return 'badge-pass';
    if (up === 'FAILED' || up === 'CANCELLED' || up === 'FAIL') return 'badge-fail';
    if (up === 'HANDOFF' || up === 'BRIEF') return 'badge-run';
    if (up === 'WARN' || up === 'WAKE') return 'badge-warn';
    return '';
  }

  function dotClass(st) {
    const s = String(st || '').toLowerCase();
    if (s === 'starting' || s === 'running') return 'dot-running';
    if (s === 'idle' || s === 'completed' || s === 'done') return 'dot-idle';
    if (s === 'failed' || s === 'cancelled' || s === 'error') return 'dot-failed';
    return 'dot-warn';
  }

  /* -------------------- Header & Controls -------------------- */
  function renderHeader(snap) {
    const k = snap.kpis || {};
    const run = snap.selected_run;
    const isDemo = Boolean(snap.demo || snap.mode === 'demo');

    $('header-title').textContent = run ? run.title : 'Hermes Flock';
    $('header-sub').textContent = isDemo
      ? 'Interactive multi-family demo telemetry · zero API keys required'
      : `Live telemetry · ${snap.telemetry_path || 'flock_live.json'}`;

    const modePill = $('mode-pill');
    if (run && run.mode) {
      const mLabel = formatModeLabel(run.mode);
      modePill.textContent = run.preset ? `${mLabel} · ${run.preset}` : mLabel;
      modePill.classList.remove('hidden');
    } else {
      modePill.classList.add('hidden');
    }

    $('demo-badge').classList.toggle('hidden', !isDemo);
    const demoBtn = $('demo-toggle');
    demoBtn.classList.toggle('active', isDemo);
    $('demo-toggle-label').textContent = isDemo ? 'Exit Demo' : 'Demo Preview';

    const livePill = $('live-pill');
    if ((k.running || 0) > 0) {
      livePill.classList.add('is-running');
      $('live-label').textContent = `${k.running} streaming`;
    } else if (isDemo) {
      livePill.classList.remove('is-running');
      $('live-label').textContent = 'Demo Live';
    } else {
      livePill.classList.remove('is-running');
      $('live-label').textContent = 'Idle';
    }

    const famCount = Array.isArray(k.families) ? k.families.length : 0;
    $('kpi-strip').innerHTML = [
      `<span class="kpi-chip"><span class="kpi-val">${k.running || 0}</span> active</span>`,
      `<span class="kpi-chip"><span class="kpi-val">${k.total_workers || 0}</span> workers</span>`,
      famCount ? `<span class="kpi-chip"><span class="kpi-val">${famCount}</span> families</span>` : '',
      `<span class="kpi-chip"><span class="kpi-val">${esc(fmtTokens(null, k.total_tokens))}</span></span>`,
      `<span class="kpi-chip"><span class="kpi-val">${k.run_count || 0}</span> runs</span>`,
    ].filter(Boolean).join('');

    const sel = $('run-select');
    const curFocus = state.selectedRunId || snap.focus_run_id || '__all__';
    const runs = snap.runs || [];
    const opts = [
      ...runs.map((r) => ({
        value: r.run_id,
        text: `${r.title} [${formatModeLabel(r.mode)}${r.running_count ? ' · LIVE' : ''}]`,
      })),
      { value: '__all__', text: `All Workers (${k.total_workers || 0})` },
      { value: '__standalone__', text: 'Standalone Workers' },
    ];
    sel.innerHTML = opts.map((o) => `<option value="${esc(o.value)}">${esc(o.text)}</option>`).join('');
    if (opts.some((o) => o.value === curFocus)) sel.value = curFocus;

    // Quick run switcher ribbon
    const ribbon = $('run-ribbon');
    if (runs.length > 1) {
      ribbon.classList.remove('hidden');
      ribbon.innerHTML = runs.map((r) => {
        const active = run && run.run_id === r.run_id;
        const toneCls = r.badge_tone ? `badge-${r.badge_tone}` : '';
        return `
          <button type="button" class="run-chip ${active ? 'active' : ''}" data-select-run="${esc(r.run_id)}">
            <span class="run-chip-mode">${esc(formatModeLabel(r.mode))}</span>
            <span>${esc(r.title)}</span>
            ${r.badge_text ? `<span class="badge ${toneCls}">${esc(r.badge_text)}</span>` : ''}
          </button>
        `;
      }).join('');
      ribbon.querySelectorAll('[data-select-run]').forEach((btn) => {
        btn.addEventListener('click', () => selectRun(btn.getAttribute('data-select-run')));
      });
    } else {
      ribbon.classList.add('hidden');
      ribbon.innerHTML = '';
    }

    $('count-board').textContent = String((run?.board || []).length);
    $('count-workers').textContent = String((snap.workers || []).length);
  }

  function selectRun(runId) {
    state.selectedRunId = runId || '';
    state.etag = '';
    pollOnce();
  }

  /* -------------------- Overview Renderers -------------------- */
  function renderRaceOverview(run) {
    const summ = run.summary || {};
    const winner = summ.winner_label || summ.winner || '';
    const j = summ.judge || {};
    const candidates = summ.candidates || {};
    const candEntries = Object.entries(candidates);
    const blocks = [];

    const mergeCmd = summ.merge_command || (winner ? `hermes-flock merge ${winner}` : '');
    const judgeFam = j.family || 'other';
    blocks.push(`
      <div class="card ${winner ? 'card-crown' : 'card-fail'}">
        <div class="card-head">
          <div>
            <div class="section-kicker">Isolated Git-Worktree Race · Judge Verdict</div>
            <div class="card-title">
              ${winner ? '★ ' : ''}Winner: ${esc(winner || 'No Passing Candidate')}
              ${summ.winner_model ? `<span class="badge ${famClass(summ.winner_family)}">${esc(summ.winner_model)} · ${esc(familyLabel(summ.winner_family))}</span>` : ''}
            </div>
          </div>
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            <span class="badge ${famClass(judgeFam)}">Judge: ${esc(j.model || 'pending')} (${esc(familyLabel(judgeFam))})</span>
            ${mergeCmd ? `<button type="button" class="ghost-btn" data-copy-text="${esc(mergeCmd)}" data-copy-label="Merge command copied"><code>${esc(mergeCmd)}</code></button>` : ''}
          </div>
        </div>
        <div class="md-body">${mdToHtml(j.verdict || j.verdict_and_synthesis || j.error || '(evaluating diffs and verify logs…)')}</div>
      </div>
    `);

    if (candEntries.length) {
      const gridCls = candEntries.length >= 3 ? 'cols-3' : (candEntries.length === 2 ? 'cols-2' : '');
      const cardsHtml = candEntries.map(([label, c]) => {
        const isWin = Boolean(winner && (label === winner || c.worker_name === winner || c.label === winner));
        const v = c.verify || null;
        const vBadge = v
          ? `<span class="badge ${v.passed ? 'badge-pass' : 'badge-fail'}">${v.passed ? 'PASS' : 'FAIL'}${v.summary ? ' · ' + esc(v.summary) : ''}</span>`
          : `<span class="badge">no verify</span>`;
        const adds = Number(c.diff_additions ?? c.insertions ?? c.additions ?? 0);
        const dels = Number(c.diff_deletions ?? c.deletions ?? 0);
        const hasDiffStats = adds > 0 || dels > 0 || Boolean(c.diff_stat);
        const branchLabel = c.worktree_branch || c.branch || c.worktree_path || 'worktree';
        const diffPill = hasDiffStats
          ? `<span class="diff-stat"><span class="diff-add">+${adds}</span><span class="diff-del">-${dels}</span></span>`
          : '';
        return `
          <div class="cand-card ${isWin ? 'is-winner' : ''}">
            <div class="cand-top">
              <span class="cand-name">${isWin ? '★ ' : ''}${esc(label)}</span>
              ${isWin ? '<span class="badge badge-crown">WINNER</span>' : vBadge}
            </div>
            <div class="cand-meta">
              <span class="badge ${famClass(c.family)}">${esc(c.model || '?')} · ${esc(familyLabel(c.family))}</span>
              ${diffPill}
            </div>
            <div class="cand-meta">
              ${isWin ? vBadge : ''}
              ${v && v.elapsed_s != null ? `<span>${esc(Number(v.elapsed_s).toFixed(1))}s verify</span>` : ''}
              ${c.duration_ms != null ? `<span>· ${esc(fmtDur(c.duration_ms))}</span>` : ''}
            </div>
            <div class="cand-branch" title="${esc(branchLabel)}">
              ${esc(branchLabel)}
            </div>
          </div>
        `;
      }).join('');

      blocks.push(`
        <div class="card">
          <div class="card-head">
            <div class="card-title">Worktree Candidates (${candEntries.length})</div>
            <span class="card-sub">Deterministic <code>${esc(summ.verify_cmd || 'pytest -q')}</code> · base_sha <code>${esc(summ.base_sha || 'HEAD')}</code></span>
          </div>
          <div class="race-grid ${gridCls}">${cardsHtml}</div>
        </div>
      `);

      // Expandable diffs for candidates that have diff_preview
      const withDiff = candEntries.filter(([, c]) => c.diff_preview);
      if (withDiff.length) {
        const [firstLabel, firstCand] = withDiff.find(([l]) => l === winner) || withDiff[0];
        blocks.push(`
          <details class="card collapsible">
            <summary>
              <span>Inspect Unified Diff · ${esc(firstLabel)} (${esc(firstCand.model || '')})</span>
              <span class="card-sub">${esc(firstCand.worktree_branch || '')}</span>
            </summary>
            <div class="md-body">${mdToHtml('```diff\n' + firstCand.diff_preview + '\n```')}</div>
          </details>
        `);
      }
    }
    return blocks;
  }

  function renderCouncilOverview(run) {
    const summ = run.summary || {};
    const j = summ.judge || {};
    const anonMap = summ.anonymized_map || summ.model_map || {};
    const ranking = Array.isArray(summ.ranking) ? summ.ranking : [];
    const blocks = [];

    // Blind A/B/C -> Revealed Family Strip
    const mapEntries = Object.entries(anonMap);
    if (mapEntries.length) {
      const blindCards = mapEntries.map(([label, p]) => {
        const rankIdx = ranking.indexOf(label);
        const isTop = rankIdx === 0 || summ.winner === label;
        return `
          <div class="blind-card ${isTop ? 'is-top' : ''}">
            <div class="blind-row">
              <span class="blind-tag">${esc(label)}</span>
              ${isTop ? '<span class="badge badge-pass">#1 Top Ranked</span>' : (rankIdx >= 0 ? `<span class="badge">#${rankIdx + 1}</span>` : '')}
            </div>
            <div class="blind-row">
              <span class="badge ${famClass(p.family)}">${esc(p.model || '?')} · ${esc(familyLabel(p.family))}</span>
            </div>
            <div class="card-sub">${esc(p.status || 'completed')} · ${esc(fmtDur(p.duration_ms))} · ${esc(fmtTokens(p.tokens))}</div>
          </div>
        `;
      }).join('');

      blocks.push(`
        <div class="card">
          <div class="card-head">
            <div>
              <div class="section-kicker">Blind Anonymization → Post-Verdict Family Reveal</div>
              <div class="card-title">Cross-Family Council Proposals (${mapEntries.length})</div>
            </div>
            <span class="badge badge-run">Blind A/B/C Verified</span>
          </div>
          <div class="blind-strip">${blindCards}</div>
        </div>
      `);
    }

    const verdictText = j.verdict_and_synthesis || summ.synthesized_plan || j.verdict || j.error || '(red-team judge pending…)';
    const jFam = j.family || 'other';
    blocks.push(`
      <div class="card card-accent">
        <div class="card-head">
          <div>
            <div class="section-kicker">Independent Red-Team Judge</div>
            <div class="card-title">
              Judge Synthesis
              <span class="badge ${famClass(jFam)}">${esc(j.model || 'pending')} · ${esc(familyLabel(jFam))}</span>
            </div>
            <div class="card-sub">${esc(j.status || 'completed')} · ${esc(fmtDur(j.duration_ms))} · ${esc(fmtTokens(j.tokens))}</div>
          </div>
          <button type="button" class="ghost-btn" data-copy-text="${esc(verdictText)}" data-copy-label="Judge synthesis copied">Copy Synthesis</button>
        </div>
        <div class="md-body">${mdToHtml(verdictText)}</div>
      </div>
    `);

    for (const [label, p] of mapEntries) {
      blocks.push(`
        <details class="card collapsible">
          <summary>
            <span>${esc(label)} · <span class="badge ${famClass(p.family)}">${esc(p.model || '?')} (${esc(familyLabel(p.family))})</span></span>
            <span class="card-sub">${esc(p.status || 'done')} · ${esc(fmtDur(p.duration_ms))} · ${esc(fmtTokens(p.tokens))}</span>
          </summary>
          <div class="md-body">${mdToHtml(p.response || p.error || '(empty)')}</div>
        </details>
      `);
    }
    return blocks;
  }

  function renderBuildVerifyOverview(run) {
    const summ = run.summary || {};
    const verdict = String(summ.verdict || 'PENDING').toUpperCase();
    const b = summ.builder || {};
    const blocks = [];

    blocks.push(`
      <div class="card ${verdict === 'PASS' ? 'card-pass' : 'card-fail'}">
        <div class="card-head">
          <div>
            <div class="section-kicker">Enforced Cross-Family Audit Gate</div>
            <div class="card-title">Build-Verify Verdict: ${esc(verdict)}</div>
          </div>
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
            <span class="badge ${famClass(b.family)}">Builder: ${esc(b.model || 'builder')}</span>
            <span class="card-sub">→</span>
            <span class="badge ${famClass(summ.verifier_family)}">Auditor: ${esc(summ.verifier_model || 'verifier')}</span>
            <span class="badge ${verdict === 'PASS' ? 'badge-pass' : 'badge-fail'}">${esc(verdict)}</span>
          </div>
        </div>
        <div class="md-body">${mdToHtml(b.last_response || b.summary || b.error || '(building…)')}</div>
      </div>
    `);

    for (const rnd of summ.rounds || []) {
      const vr = rnd.verifier || {};
      const rVerdict = String(vr.verdict || 'FAIL').toUpperCase();
      blocks.push(`
        <details class="card collapsible" ${rnd.round === (summ.rounds || []).length ? 'open' : ''}>
          <summary>
            <span>Audit Round ${esc(rnd.round)} · <span class="badge ${famClass(vr.family)}">${esc(vr.model || 'auditor')}</span></span>
            <span class="badge ${rVerdict === 'PASS' ? 'badge-pass' : 'badge-fail'}">${esc(rVerdict)}</span>
          </summary>
          <div class="md-body">${mdToHtml(vr.audit || vr.error || '(empty)')}</div>
        </details>
      `);
    }
    return blocks;
  }

  function renderFlockLoopOverview(run) {
    const summ = run.summary || {};
    const stop = summ.stop_reason || run.status || 'running';
    const rounds = summ.rounds_executed ?? '--';
    const rosterPills = (run.roster || []).map((r) => (
      `<span class="badge ${famClass(r.family)}">@${esc(r.name)} · ${esc(r.model || 'default')}${r.standby ? ' [standby]' : ''}</span>`
    )).join(' ');

    return [`
      <div class="card card-accent">
        <div class="card-head">
          <div>
            <div class="section-kicker">Peer-to-Peer Autonomous Swarm</div>
            <div class="card-title">Autonomous @mention Flock-Loop</div>
          </div>
          <span class="badge ${stop === 'completed' || stop === 'done' ? 'badge-pass' : 'badge-run'}">${esc(stop)} · ${esc(rounds)} round(s)</span>
        </div>
        <div class="md-body">${mdToHtml(summ.goal || run.goal || '')}</div>
        ${rosterPills ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:9px">${rosterPills}</div>` : ''}
      </div>
    `];
  }

  function renderSiblingHighlightCard(item) {
    if (!item) return '';
    const isCouncil = formatModeLabel(item.mode) === 'council';
    const pills = (item.blind_reveals || []).map((p) => (
      `<span class="badge ${famClass(p.family)}">${esc(p.label)} → ${esc(p.model)} (${esc(familyLabel(p.family))})</span>`
    )).join('');

    return `
      <div class="card card-accent">
        <div class="card-head">
          <div>
            <div class="section-kicker">${isCouncil ? 'Recent Blind Council · A/B/C → Family Reveal' : 'Sibling Topology Run'}</div>
            <div class="card-title">${esc(item.title)}</div>
          </div>
          <div style="display:flex;align-items:center;gap:6px">
            ${item.judge_model ? `<span class="badge ${famClass(item.judge_family)}">Judge: ${esc(item.judge_model)}</span>` : ''}
            <button type="button" class="ghost-btn" data-select-run="${esc(item.run_id)}">Inspect →</button>
          </div>
        </div>
        ${pills ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:7px">${pills}</div>` : ''}
        <div class="card-sub" style="line-height:1.45;color:var(--hf-fg-2)">${esc(item.excerpt || '')}</div>
      </div>
    `;
  }

  function renderOverviewRail(snap) {
    const rail = $('overview-rail');
    const layout = $('overview-layout');
    const run = snap.selected_run;
    const workers = snap.workers || [];
    const board = run?.board || [];

    if (!run && !workers.length) {
      layout.classList.remove('has-rail');
      rail.innerHTML = '';
      return;
    }

    layout.classList.add('has-rail');

    const workersHtml = workers.slice(0, 5).map((w) => {
      const isRun = w.status === 'starting' || w.status === 'running';
      return `
        <div class="worker-row compact">
          <button type="button" class="worker-btn compact-btn" data-jump-worker="${esc(w.worker_id)}">
            <div class="worker-top">
              <span class="status-dot ${dotClass(w.status)}"></span>
              <strong>@${esc(w.name)}</strong>
              <span class="badge ${famClass(w.family)}">${esc(w.model)} · ${esc(familyLabel(w.family, w.family_label))}</span>
              <span class="spacer"></span>
              <span class="card-sub">${esc(fmtDur(w.duration_ms, w.turn_started_at, isRun))}</span>
            </div>
            <div class="worker-meta">
              <span class="${isRun ? 'shimmer' : ''}">${esc(w.current_activity)}</span>
              <span>· ${esc(fmtTokens(w.tokens, w.token_total))}</span>
            </div>
          </button>
        </div>
      `;
    }).join('');

    const boardHtml = board.slice(-3).map((m) => `
      <div class="msg compact-msg">
        <div class="msg-head">
          <span class="msg-seq">#${esc(m.seq)}</span>
          <span class="badge ${kindClass(m.kind)}">${esc(String(m.kind || 'note').toUpperCase())}</span>
          <span class="msg-sender">${esc(m.sender)}</span>
          <span class="msg-to">→ ${esc(m.to)}</span>
          <span class="msg-time">${esc(fmtClock(m.ts))}</span>
        </div>
        <div class="msg-text">${formatBoardText(m.text || '')}</div>
      </div>
    `).join('');

    rail.innerHTML = `
      <div class="card rail-card">
        <div class="card-head">
          <div>
            <div class="section-kicker">Cross-Family Roster</div>
            <div class="card-title">Live Workers (${workers.length})</div>
          </div>
          <button type="button" class="ghost-btn" data-open-tab="workers">All Workers</button>
        </div>
        <div class="stack" style="gap:5px">${workersHtml || '<div class="card-sub">No active workers.</div>'}</div>
      </div>

      <div class="card rail-card">
        <div class="card-head">
          <div>
            <div class="section-kicker">Shared #seq Feed</div>
            <div class="card-title">Message Board (${board.length})</div>
          </div>
          <button type="button" class="ghost-btn" data-open-tab="board">Full Board</button>
        </div>
        <div class="board-feed" style="gap:5px">${boardHtml || '<div class="card-sub">No board posts recorded yet.</div>'}</div>
      </div>
    `;

    rail.querySelectorAll('[data-open-tab]').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.getAttribute('data-open-tab')));
    });
    rail.querySelectorAll('[data-jump-worker]').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.expandedWorkers.add(btn.getAttribute('data-jump-worker'));
        switchTab('workers');
        if (state.snap) renderWorkers(state.snap);
      });
    });
  }

  function renderOverview(snap) {
    const primary = $('overview-primary');
    const run = snap.selected_run;

    if (!run) {
      $('overview-layout').classList.remove('has-rail');
      $('overview-rail').innerHTML = '';
      primary.innerHTML = `
        <div class="empty-state">
          <div style="font-size:15px;font-weight:700;color:var(--hf-fg);margin-bottom:6px">No live Hermes Flock run recorded yet</div>
          <div class="card-sub">Start a run with <code>hermes-flock council</code>, <code>hermes-flock race --mock</code>, or preview the interactive multi-family showcase now.</div>
          <div class="empty-actions">
            <button type="button" class="primary-btn" id="empty-demo-btn">Launch Demo Preview</button>
          </div>
        </div>
      `;
      const btn = $('empty-demo-btn');
      if (btn) btn.addEventListener('click', () => toggleDemoMode(true));
      return;
    }

    const mode = formatModeLabel(run.mode);
    let blocks = [];

    if (mode === 'race') {
      blocks = renderRaceOverview(run);
    } else if (mode === 'council') {
      blocks = renderCouncilOverview(run);
    } else if (mode === 'build-verify') {
      blocks = renderBuildVerifyOverview(run);
    } else if (mode === 'flock-loop') {
      blocks = renderFlockLoopOverview(run);
    } else {
      blocks = [`
        <div class="card card-accent">
          <div class="card-head">
            <div class="card-title">${esc(run.title)}</div>
            <span class="badge">${esc(run.status)}</span>
          </div>
          ${run.goal ? `<div class="md-body">${mdToHtml(run.goal)}</div>` : ''}
          <div class="card-sub" style="margin-top:6px">${(run.board || []).length} board post(s) · ${(snap.workers || []).length} worker(s)</div>
        </div>
      `];
    }

    // Sibling topology highlight (e.g., Council Blind A/B/C card right underneath Race)
    const siblings = Array.isArray(snap.sibling_highlights) ? snap.sibling_highlights : [];
    for (const sib of siblings.slice(0, 1)) {
      blocks.push(renderSiblingHighlightCard(sib));
    }

    primary.innerHTML = blocks.join('');

    primary.querySelectorAll('[data-copy-text]').forEach((btn) => {
      btn.addEventListener('click', () => {
        copyText(btn.getAttribute('data-copy-text'), btn.getAttribute('data-copy-label') || 'Copied');
      });
    });
    primary.querySelectorAll('[data-select-run]').forEach((btn) => {
      btn.addEventListener('click', () => selectRun(btn.getAttribute('data-select-run')));
    });

    renderOverviewRail(snap);
  }

  /* -------------------- Board Tab -------------------- */
  function renderBoard(snap) {
    const feed = $('board-feed');
    const msgs = snap.selected_run?.board || [];
    const needle = state.boardSearch.trim().toLowerCase();
    const filtered = needle
      ? msgs.filter((m) => (
          String(m.sender || '').toLowerCase().includes(needle)
          || String(m.to || '').toLowerCase().includes(needle)
          || String(m.text || '').toLowerCase().includes(needle)
          || String(m.seq || '').includes(needle)
        ))
      : msgs;

    if (!filtered.length) {
      feed.innerHTML = `<div class="empty-state">No #seq board messages match this filter.</div>`;
      return;
    }

    feed.innerHTML = filtered.map((m) => `
      <div class="msg">
        <div class="msg-head">
          <span class="msg-seq">#${esc(m.seq)}</span>
          <span class="badge ${kindClass(m.kind)}">${esc(String(m.kind || 'note').toUpperCase())}</span>
          <span class="msg-sender">${esc(m.sender)}</span>
          <span class="msg-to">→ ${esc(m.to)}</span>
          <span class="msg-time">${esc(fmtClock(m.ts))}</span>
        </div>
        <div class="msg-text">${formatBoardText(m.text || '')}</div>
      </div>
    `).join('');

    if (state.followBoard && state.tab === 'board') {
      feed.lastElementChild?.scrollIntoView({ block: 'end' });
    }
  }

  /* -------------------- Workers Tab -------------------- */
  function renderWorkers(snap) {
    const list = $('workers-list');
    const workers = snap.workers || [];
    if (!workers.length) {
      list.innerHTML = `<div class="empty-state">No workers recorded for this filter.</div>`;
      return;
    }

    list.innerHTML = workers.map((w) => {
      const isRun = w.status === 'starting' || w.status === 'running';
      const expanded = state.expandedWorkers.has(w.worker_id);
      const detail = state.workerDetails.get(w.worker_id);
      const shown = detail && !isRun ? detail : w;
      const bodyText = isRun
        ? (w.live_text || '(streaming… awaiting first token)')
        : (shown.last_response || shown.last_error || '(no response text)');
      const eventsHtml = (shown.recent_events || []).slice(-15).map((ev) => {
        if (ev.type === 'tool_use') {
          return `<div class="ev-use">▶ ${esc(ev.name)} ${esc(ev.input_preview || '')}</div>`;
        }
        if (ev.type === 'tool_result') {
          return `<div class="${ev.is_error ? 'ev-err' : 'ev-ok'}">✓ ${esc(ev.name)}${ev.is_error ? ' [ERR]' : ''} (${esc(ev.duration_ms ?? '?')}ms)</div>`;
        }
        return `<div class="card-sub">● ${esc(ev.type)}: ${esc(ev.model || ev.session_id || ev.message || '')}</div>`;
      }).join('');

      return `
        <div class="worker-row" data-wid="${esc(w.worker_id)}">
          <button type="button" class="worker-btn" data-toggle-worker="${esc(w.worker_id)}" aria-expanded="${expanded}">
            <div class="worker-top">
              <span class="status-dot ${dotClass(w.status)}"></span>
              <strong>@${esc(w.name)}</strong>
              <span class="badge ${famClass(w.family)}">${esc(w.model)} · ${esc(familyLabel(w.family, w.family_label))}</span>
              ${w.role ? `<span class="badge">${esc(w.role)}</span>` : ''}
              <span class="spacer"></span>
              <span class="card-sub">${esc(fmtDur(w.duration_ms, w.turn_started_at, isRun))}</span>
            </div>
            <div class="worker-meta">
              <span class="${isRun ? 'shimmer' : ''}">${esc(w.current_activity)}</span>
              <span>· profile=${esc(w.profile || 'default')}</span>
              <span>· ${esc(fmtTokens(w.tokens, w.token_total))}</span>
              ${w.worktree_branch ? `<span>· ${esc(w.worktree_branch)}</span>` : ''}
            </div>
          </button>
          ${expanded ? `
            <div class="worker-detail">
              <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
                <div class="kv-line">ID: ${esc(w.worker_id)} · Session: ${esc(w.session_id || '(ephemeral)')} · CWD: ${esc(w.cwd || 'workspace')}</div>
                <button type="button" class="ghost-btn" data-copy-worker="${esc(w.worker_id)}">Copy Output</button>
              </div>
              <div class="md-body">${mdToHtml(bodyText)}</div>
              ${eventsHtml ? `<div class="events-list">${eventsHtml}</div>` : ''}
            </div>
          ` : ''}
        </div>
      `;
    }).join('');

    list.querySelectorAll('[data-toggle-worker]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        const wid = btn.getAttribute('data-toggle-worker');
        if (state.expandedWorkers.has(wid)) {
          state.expandedWorkers.delete(wid);
          renderWorkers(state.snap);
          return;
        }
        state.expandedWorkers.add(wid);
        renderWorkers(state.snap);
        if (!state.workerDetails.has(wid) && !state.snap?.demo) {
          try {
            const res = await apiGet(`/api/worker?id=${encodeURIComponent(wid)}`);
            if (res.worker) {
              state.workerDetails.set(wid, res.worker);
              renderWorkers(state.snap);
            }
          } catch { /* ignore */ }
        }
      });
    });

    list.querySelectorAll('[data-copy-worker]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const wid = btn.getAttribute('data-copy-worker');
        const w = state.workerDetails.get(wid) || (state.snap?.workers || []).find((x) => x.worker_id === wid);
        if (w) copyText(w.last_response || w.live_text || w.last_error || '', 'Worker output copied');
      });
    });
  }

  /* -------------------- Raw Tab -------------------- */
  async function refreshRaw() {
    if (state.tab !== 'raw') return;
    if (state.rawKind === 'snapshot' && state.snap) {
      const txt = JSON.stringify(state.snap, null, 2);
      $('raw-meta').textContent = `Live normalized snapshot (${txt.length} chars · mode=${state.snap.mode})`;
      $('raw-code').textContent = txt;
      return;
    }
    try {
      const q = new URLSearchParams({ kind: state.rawKind });
      if (state.demoMode !== null) q.set('demo', state.demoMode ? '1' : '0');
      const res = await apiGet(`/api/raw?${q.toString()}`);
      $('raw-meta').textContent = `${res.path || state.rawKind} (${res.size || 0} bytes${res.truncated ? ', truncated' : ''})`;
      $('raw-code').textContent = res.exists ? (res.text || '(empty)') : '(file does not exist yet)';
    } catch (err) {
      $('raw-meta').textContent = String(err);
    }
  }

  /* -------------------- Master Render & Polling -------------------- */
  function renderAll(snap) {
    state.snap = snap;
    $('loading').classList.add('hidden');
    $('app').classList.remove('hidden');
    renderHeader(snap);
    renderOverview(snap);
    renderBoard(snap);
    renderWorkers(snap);
    if (state.tab === 'raw') refreshRaw();
  }

  function switchTab(target) {
    state.tab = target;
    document.querySelectorAll('.tab').forEach((b) => {
      const active = b.getAttribute('data-tab') === target;
      b.classList.toggle('active', active);
      b.setAttribute('aria-selected', String(active));
    });
    document.querySelectorAll('.tab-body').forEach((sec) => {
      sec.classList.toggle('active', sec.id === `tab-${target}`);
    });
    if (target === 'raw') refreshRaw();
  }

  function toggleDemoMode(forceVal = null) {
    const currentlyDemo = Boolean(state.snap?.demo || state.snap?.mode === 'demo');
    state.demoMode = forceVal !== null ? Boolean(forceVal) : !currentlyDemo;
    state.selectedRunId = '';
    state.etag = '';
    pollOnce();
  }

  async function pollOnce() {
    if (state.inFlight || document.hidden) return;
    state.inFlight = true;
    try {
      const q = new URLSearchParams();
      if (state.selectedRunId) q.set('run_id', state.selectedRunId);
      if (state.demoMode !== null) q.set('demo', state.demoMode ? '1' : '0');
      if (window.sidecar && state.etag) q.set('etag', state.etag);
      const qs = q.toString();
      const data = await apiGet(`/api/snapshot${qs ? '?' + qs : ''}`, { etag: state.etag });
      if (!data.unchanged) {
        state.etag = data.etag || '';
        renderAll(data);
      }
    } catch {
      // Preserve last healthy render silently
    } finally {
      state.inFlight = false;
      scheduleNextPoll();
    }
  }

  function scheduleNextPoll() {
    clearTimeout(state.pollTimer);
    if (document.hidden) return;
    const isRunning = (state.snap?.kpis?.running || 0) > 0;
    state.pollTimer = setTimeout(pollOnce, isRunning ? 750 : 3000);
  }

  /* -------------------- Event Listeners -------------------- */
  document.querySelectorAll('.tab').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.getAttribute('data-tab')));
  });

  $('run-select').addEventListener('change', (e) => selectRun(e.target.value));
  $('demo-toggle').addEventListener('click', () => toggleDemoMode());

  $('theme-toggle').addEventListener('click', () => {
    state.themeManual = true;
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    applyTheme(next, true);
  });

  $('board-search').addEventListener('input', (e) => {
    state.boardSearch = e.target.value || '';
    if (state.snap) renderBoard(state.snap);
  });

  $('board-follow').addEventListener('change', (e) => {
    state.followBoard = Boolean(e.target.checked);
  });

  document.querySelectorAll('[data-raw]').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.rawKind = btn.getAttribute('data-raw');
      document.querySelectorAll('[data-raw]').forEach((b) => {
        b.classList.toggle('on', b.getAttribute('data-raw') === state.rawKind);
      });
      refreshRaw();
    });
  });

  $('raw-copy').addEventListener('click', () => copyText($('raw-code').textContent, 'JSON copied'));

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      clearTimeout(state.pollTimer);
    } else {
      pollOnce();
    }
  });

  pollOnce();
})();
