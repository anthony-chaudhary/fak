use crate::json::JsonValue;
use crate::rsi::RsiLedger;
use crate::super_agent::SuperAgent;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

const INDEX_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Swarm</title>
<style>
  :root {
    --bg: #ffffff; --surface: #f8fafc; --border: #e5e7eb;
    --text: #0f172a; --muted: #64748b; --btn: #111827; --btn-text: #ffffff;
    --green: #059669; --yellow: #d97706; --red: #dc2626;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); }
  .wrap { max-width: 640px; margin: 0 auto; padding: 36px 20px 64px; }
  .topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 18px; position: relative; }
  .p-pill { background: var(--surface); border: 1px solid var(--border); color: var(--text); padding: 5px 12px; border-radius: 999px; font-size: 13px; font-weight: 600; cursor: pointer; }
  .p-pill:hover { border-color: #cbd5e1; }
  .p-menu { position: absolute; top: 38px; left: 0; z-index: 20; width: 260px; background: var(--bg); border: 1px solid var(--border); border-radius: 12px; padding: 10px; box-shadow: 0 12px 28px rgba(15,23,42,.1); display: grid; gap: 6px; }
  .p-item { width: 100%; text-align: left; background: transparent; border: 1px solid transparent; color: var(--text); padding: 6px 10px; border-radius: 8px; font-size: 13px; font-weight: 500; cursor: pointer; }
  .p-item[aria-current="true"] { background: var(--surface); border-color: var(--border); font-weight: 600; }
  .p-add { display: flex; gap: 6px; padding-top: 6px; border-top: 1px solid var(--border); }
  .p-add input { flex: 1; min-width: 0; padding: 6px 8px; font-size: 12px; border-radius: 8px; border: 1px solid var(--border); }
  .p-add button { padding: 6px 10px; font-size: 12px; border-radius: 8px; }
  .conn-pill { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); padding: 4px 10px; border: 1px solid var(--border); border-radius: 999px; background: var(--surface); }
  .conn-pill::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--green); }
  .conn-pill.local::before { background: var(--muted); }
  .composer { display: flex; gap: 8px; margin-bottom: 18px; }
  input[type=text] { flex: 1; padding: 12px 14px; border-radius: 10px; border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 15px; outline: none; }
  input[type=text]:focus { border-color: #94a3b8; }
  input[type=text]:disabled { background: #f1f5f9; color: #94a3b8; cursor: not-allowed; }
  button { padding: 10px 18px; border-radius: 10px; border: 1px solid transparent; background: var(--btn); color: var(--btn-text); font-weight: 600; font-size: 14px; cursor: pointer; }
  button:disabled { opacity: 0.55; cursor: wait; }
  button.stop-btn { background: #fee2e2; color: #b91c1c; border-color: #fecaca; }
  button.stop-btn:hover { background: #fecaca; }
  button.ghost { background: var(--bg); border-color: var(--border); color: var(--muted); padding: 6px 12px; font-size: 12px; font-weight: 500; }
  button.ghost:hover { color: var(--text); border-color: #cbd5e1; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; margin-bottom: 12px; }
  .status-line { font-size: 16px; font-weight: 600; margin-bottom: 10px; color: var(--green); }
  .status-line.running { color: var(--yellow); }
  .status-line.warn { color: var(--red); }
  .status-line.stopped { color: var(--muted); }
  .loader-track { position: relative; height: 3px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: 2px 0 12px; }
  .loader-bar { position: absolute; top: 0; left: 0; height: 100%; border-radius: 999px; background: #38bdf8; transition: width 0.55s ease, background-color 0.6s ease; }
  .loader-bar.indeterminate { width: 38%; animation: glide 2.2s ease-in-out infinite; }
  .loader-bar.determinate { animation: breathe 2.4s ease-in-out infinite; }
  .loader-bar.slow { background: #f59e0b; }
  @keyframes glide { 0% { left: -38%; } 50% { left: 45%; } 100% { left: 100%; } }
  @keyframes breathe { 0%, 100% { opacity: 0.95; } 50% { opacity: 0.55; } }
  ul.findings { margin: 0; padding-left: 18px; line-height: 1.55; font-size: 14px; color: var(--text); }
  ul.findings li { margin: 4px 0; }
  .next-line { font-size: 13px; color: var(--muted); margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .why-bar { display: flex; align-items: center; gap: 10px; margin-top: 8px; }
  .why-pane { margin-top: 8px; padding-top: 8px; border-top: 1px dashed var(--border); font-size: 12px; color: var(--muted); line-height: 1.5; }
  .more-bar { display: flex; justify-content: flex-end; margin-top: 6px; }
  .link-btn { background: none; border: none; color: var(--muted); font-size: 12px; padding: 4px 0; cursor: pointer; font-weight: 500; }
  .link-btn:hover { color: var(--text); }
  .more-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; font-size: 12px; color: var(--muted); }
  .label { font-size: 11px; font-weight: 600; color: var(--muted); margin: 12px 0 6px; }
  .roster { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 8px; margin-bottom: 12px; }
  .worker { border: 1px solid var(--border); border-radius: 8px; padding: 10px; background: var(--bg); }
  .worker .head { display: flex; justify-content: space-between; align-items: center; font-weight: 600; font-size: 12px; margin-bottom: 4px; }
  .state { font-size: 11px; }
  .done, .ready { color: var(--green); } .running { color: var(--yellow); } .stopped { color: var(--red); } .idle, .paused { color: var(--muted); }
  .meta { font-size: 11px; color: var(--muted); margin-bottom: 4px; }
  .board { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--muted); max-height: 200px; overflow-y: auto; line-height: 1.5; }
  .goal-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; padding-bottom: 8px; border-bottom: 1px solid var(--border); }
  .goal-pin-wrap { display: flex; align-items: baseline; gap: 8px; min-width: 0; }
  .goal-tag { font-size: 10px; font-weight: 700; letter-spacing: 0.06em; color: var(--muted); flex-shrink: 0; }
  .goal-pin { font-size: 13px; font-weight: 600; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .goal-badge { font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); background: var(--bg); color: var(--muted); flex-shrink: 0; }
  .goal-badge.achieved { color: var(--green); }
  .goal-badge.active { color: var(--yellow); }
  .goal-badge.needs_attention { color: var(--red); }
  .goal-list { display: grid; gap: 6px; margin-bottom: 12px; }
  .goal-row { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12px; padding: 6px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--bg); }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <button id="personalityBtn" class="p-pill" type="button" onclick="togglePersonalityMenu()">Primary</button>
    <div id="personalityMenu" class="p-menu hidden">
      <div id="personalityList"></div>
      <form class="p-add" onsubmit="addPersonality(event)">
        <input id="personalityName" type="text" placeholder="New personality..." />
        <button type="submit">Add</button>
      </form>
    </div>
    <span id="connPill" class="conn-pill">Swarm · On</span>
  </div>
  <div id="reportCard" class="card">
    <div id="goalHeader" class="goal-head hidden">
      <div class="goal-pin-wrap"><span class="goal-tag">GOAL</span><span id="goalPin" class="goal-pin"></span></div>
      <span id="goalBadge" class="goal-badge">Ready</span>
    </div>
    <div id="verdict" class="status-line">Ready</div>
    <div id="loaderTrack" class="loader-track hidden"><div id="loaderBar" class="loader-bar indeterminate"></div></div>
    <ul id="findings" class="findings hidden"></ul>
    <div id="nextWrap" class="next-line hidden"><span id="nextMove"></span><button id="retryBtn" class="ghost hidden" type="button" onclick="retryGoal()">Retry</button></div>
    <div id="whyBar" class="why-bar hidden"><button id="whyBtn" class="link-btn" type="button" onclick="toggleWhy()">Why?</button></div>
    <div id="whyPane" class="hidden"><div id="whyList" class="why-pane"></div></div>
  </div>
  <form class="composer" onsubmit="submitGoal(event)">
    <input id="goalInput" type="text" placeholder="Set a goal..." autofocus />
    <button id="sendBtn" type="submit">Set Goal</button>
  </form>
  <div class="more-bar">
    <button id="moreBtn" class="link-btn" onclick="toggleMore()">More</button>
  </div>
  <div id="morePane" class="card hidden" style="margin-top:8px;">
    <div class="more-head">
      <span id="backendInfo">Swarm always on</span>
      <button class="ghost" onclick="resetSwarm()">New</button>
    </div>
    <div class="label" style="margin-top:0;">Goals</div>
    <div id="goalHistory" class="goal-list"></div>
    <div class="label">Agents</div>
    <div id="roster" class="roster"></div>
    <div class="label">Messages</div>
    <div id="board" class="board"></div>
  </div>
</div>
<script>
let activePersonality = localStorage.getItem('fak_personality') || 'Primary';
let personalities = JSON.parse(localStorage.getItem('fak_personalities') || '["Primary"]');
if (!personalities.includes(activePersonality)) personalities.unshift(activePersonality);
function renderPersonalities() {
  document.getElementById('personalityBtn').textContent = activePersonality;
  const list = document.getElementById('personalityList');
  list.innerHTML = '';
  personalities.forEach(name => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'p-item';
    b.textContent = name;
    b.setAttribute('aria-current', name === activePersonality ? 'true' : 'false');
    b.onclick = () => {
      activePersonality = name;
      localStorage.setItem('fak_personality', name);
      document.getElementById('personalityMenu').classList.add('hidden');
      renderPersonalities();
    };
    list.appendChild(b);
  });
}
function togglePersonalityMenu() {
  document.getElementById('personalityMenu').classList.toggle('hidden');
}
function addPersonality(e) {
  e.preventDefault();
  const input = document.getElementById('personalityName');
  const name = input.value.trim();
  if (!name) return;
  if (!personalities.includes(name)) personalities.push(name);
  activePersonality = name;
  localStorage.setItem('fak_personalities', JSON.stringify(personalities));
  localStorage.setItem('fak_personality', name);
  input.value = '';
  document.getElementById('personalityMenu').classList.add('hidden');
  renderPersonalities();
}
renderPersonalities();
let moreVisible = false;
function toggleMore() {
  moreVisible = !moreVisible;
  document.getElementById('morePane').classList.toggle('hidden', !moreVisible);
  document.getElementById('moreBtn').textContent = moreVisible ? 'Less' : 'More';
}
let whyVisible = false;
function toggleWhy() {
  whyVisible = !whyVisible;
  document.getElementById('whyPane').classList.toggle('hidden', !whyVisible);
  document.getElementById('whyBtn').textContent = whyVisible ? 'Hide why' : 'Why?';
}
function escapeHtml(s) {
  return String(s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
function humanState(member, board) {
  if (member.state === 'working') return { text: 'Running', cls: 'running' };
  if (member.state === 'stopped') return { text: 'Paused', cls: 'paused' };
  if (member.state === 'killed') return { text: 'Stopped', cls: 'stopped' };
  if (member.name === 'coordinator') return { text: 'Ready', cls: 'ready' };
  const posted = board.some(p => p.kind === 'message' && p.author === member.name);
  return posted ? { text: 'Done', cls: 'done' } : { text: 'Idle', cls: 'idle' };
}
async function refresh() {
  const res = await fetch('/api/state');
  render(await res.json());
}
function renderProgress(p) {
  const track = document.getElementById('loaderTrack');
  const bar = document.getElementById('loaderBar');
  const verdictEl = document.getElementById('verdict');
  if (!p || !p.active) {
    track.classList.add('hidden');
    return;
  }
  track.classList.remove('hidden');
  verdictEl.className = 'status-line running';
  const secs = Math.floor((p.elapsed_ms || 0) / 1000);
  const slow = (p.elapsed_ms || 0) >= 12000;
  const done = p.done_workers || 0;
  const total = p.total_workers || 0;
  if (p.phase === 'fetching') {
    verdictEl.textContent = slow ? `Fetching URLs... (${secs}s)` : 'Fetching URLs...';
    bar.className = 'loader-bar indeterminate' + (slow ? ' slow' : '');
    bar.style.width = '';
  } else if (p.phase === 'summarizing') {
    verdictEl.textContent = slow ? `Still working... (${secs}s)` : 'Summarizing...';
    bar.className = 'loader-bar determinate' + (slow ? ' slow' : '');
    bar.style.width = '90%';
  } else if (total > 0 && done > 0) {
    verdictEl.textContent = slow ? `Working (${done}/${total})... (${secs}s)` : `Working (${done}/${total})...`;
    const pct = Math.min(85, Math.max(15, Math.round((done / total) * 85)));
    bar.className = 'loader-bar determinate' + (slow ? ' slow' : '');
    bar.style.width = pct + '%';
  } else {
    verdictEl.textContent = slow ? `Still working... (${secs}s)` : (total > 0 ? `Working (0/${total})...` : 'Working...');
    bar.className = 'loader-bar indeterminate' + (slow ? ' slow' : '');
    bar.style.width = '';
  }
}
let activeCtrl = null;
let stoppedByUser = false;
let lastSubmittedGoal = '';
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && activeCtrl) {
    stopRun();
  }
});
function stopRun() {
  if (!activeCtrl) return;
  stoppedByUser = true;
  activeCtrl.abort();
  fetch('/api/cancel', { method: 'POST' }).then(r => r.json()).then(render).catch(() => {});
  document.getElementById('loaderTrack').classList.add('hidden');
  const verdictEl = document.getElementById('verdict');
  verdictEl.textContent = 'Stopped';
  verdictEl.className = 'status-line stopped';
  const input = document.getElementById('goalInput');
  if (input && !input.value && lastSubmittedGoal) {
    input.value = lastSubmittedGoal;
  }
}
function retryGoal() {
  if (!lastSubmittedGoal || activeCtrl) return;
  document.getElementById('goalInput').value = lastSubmittedGoal;
  submitGoal({ preventDefault: () => {} });
}
async function submitGoal(e) {
  e.preventDefault();
  if (activeCtrl) return;
  const input = document.getElementById('goalInput');
  const btn = document.getElementById('sendBtn');
  const verdictEl = document.getElementById('verdict');
  const goal = input.value.trim();
  if (!goal) return;
  lastSubmittedGoal = goal;
  input.value = '';
  input.disabled = true;
  stoppedByUser = false;
  btn.type = 'button';
  btn.textContent = 'Stop';
  btn.title = 'Stop (Esc)';
  btn.classList.add('stop-btn');
  btn.onclick = stopRun;
  const findingsEl = document.getElementById('findings');
  findingsEl.innerHTML = '';
  findingsEl.classList.add('hidden');
  document.getElementById('nextWrap').classList.add('hidden');
  document.getElementById('retryBtn').classList.add('hidden');
  document.getElementById('whyBar').classList.add('hidden');
  whyVisible = false;
  document.getElementById('whyPane').classList.add('hidden');
  const goalHeader = document.getElementById('goalHeader');
  const goalPinEl = document.getElementById('goalPin');
  const goalBadgeEl = document.getElementById('goalBadge');
  goalPinEl.textContent = goal;
  goalBadgeEl.textContent = 'Active';
  goalBadgeEl.className = 'goal-badge active';
  goalHeader.classList.remove('hidden');
  renderProgress({ active: true, phase: 'starting', done_workers: 0, total_workers: 3, elapsed_ms: 0 });
  const poller = setInterval(async () => {
    try {
      const sres = await fetch('/api/state');
      const sdata = await sres.json();
      if (sdata && sdata.progress && sdata.progress.active && !stoppedByUser) {
        renderProgress(sdata.progress);
      }
    } catch (_) {}
  }, 600);
  const ctrl = new AbortController();
  activeCtrl = ctrl;
  const timer = setTimeout(() => ctrl.abort(), 65000);
  try {
    const res = await fetch('/api/goal', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ goal }),
      signal: ctrl.signal
    });
    if (!stoppedByUser) {
      render(await res.json());
    }
  } catch (err) {
    if (stoppedByUser) {
      verdictEl.textContent = 'Stopped';
      verdictEl.className = 'status-line stopped';
    } else {
      verdictEl.textContent = "Couldn't run";
      verdictEl.className = 'status-line warn';
      const f = document.getElementById('findings');
      f.innerHTML = '';
      const li = document.createElement('li');
      li.textContent = err && err.name === 'AbortError' ? 'Request timed out after 65s.' : String(err);
      f.appendChild(li);
      f.classList.remove('hidden');
    }
  } finally {
    clearInterval(poller);
    clearTimeout(timer);
    activeCtrl = null;
    document.getElementById('loaderTrack').classList.add('hidden');
    input.disabled = false;
    btn.type = 'submit';
    btn.textContent = 'Set Goal';
    btn.title = '';
    btn.classList.remove('stop-btn');
    btn.onclick = null;
    input.focus();
  }
}
async function resetSwarm() {
  const res = await fetch('/api/reset', { method: 'POST' });
  render(await res.json());
}
async function killWorker(name) {
  await fetch('/api/kill', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name, landed: true })
  });
  refresh();
}
function humanGoalStatus(status) {
  if (status === 'achieved') return 'Achieved';
  if (status === 'active') return 'Active';
  if (status === 'needs_attention') return 'Needs attention';
  if (status === 'stopped') return 'Stopped';
  return 'Ready';
}
function render(data) {
  const r = data.rollup;
  const s = data.swarm;
  const isLocal = !data.backend || data.backend === 'local' || data.backend === 'local-sim';
  const connPill = document.getElementById('connPill');
  connPill.textContent = isLocal ? 'Swarm · Local' : 'Swarm · On';
  connPill.classList.toggle('local', isLocal);
  document.getElementById('backendInfo').textContent = 'Swarm always on · ' + (data.backend || 'local') + (data.rsi_summary ? ' · ' + data.rsi_summary : '');
  const goalHeader = document.getElementById('goalHeader');
  const goalPinEl = document.getElementById('goalPin');
  const goalBadgeEl = document.getElementById('goalBadge');
  const activeGoalText = r.goal || '';
  if (activeGoalText) {
    goalPinEl.textContent = activeGoalText;
    goalBadgeEl.textContent = humanGoalStatus(r.goal_status);
    goalBadgeEl.className = 'goal-badge ' + (r.goal_status || 'ready');
    goalHeader.classList.remove('hidden');
  } else {
    goalHeader.classList.add('hidden');
  }
  const goalHistory = document.getElementById('goalHistory');
  goalHistory.innerHTML = '';
  const goalList = (data.goals && Array.isArray(data.goals.goals)) ? data.goals.goals : [];
  if (goalList.length === 0) {
    goalHistory.innerHTML = '<div class="meta">No goals yet</div>';
  } else {
    goalList.slice().reverse().forEach(g => {
      const row = document.createElement('div');
      row.className = 'goal-row';
      const obj = document.createElement('span');
      obj.textContent = g.objective;
      const badge = document.createElement('span');
      badge.className = 'goal-badge ' + (g.status || 'ready');
      badge.textContent = humanGoalStatus(g.status);
      row.appendChild(obj);
      row.appendChild(badge);
      goalHistory.appendChild(row);
    });
  }
  const verdictEl = document.getElementById('verdict');
  verdictEl.textContent = r.verdict;
  const isWarn = r.stalled_workers > 0 || r.verdict.startsWith("Couldn't") || r.verdict.startsWith('Needs attention');
  const isStopped = r.verdict === 'Stopped';
  verdictEl.className = 'status-line' + (isWarn ? ' warn' : isStopped ? ' stopped' : r.active_workers > 0 ? ' running' : '');
  const nextWrap = document.getElementById('nextWrap');
  const retryBtn = document.getElementById('retryBtn');
  document.getElementById('nextMove').textContent = r.next_move || '';
  const showRetry = r.goal_status === 'needs_attention' && !!activeGoalText;
  if (showRetry) lastSubmittedGoal = activeGoalText;
  retryBtn.classList.toggle('hidden', !showRetry);
  nextWrap.classList.toggle('hidden', !r.next_move && !showRetry);
  const f = document.getElementById('findings');
  f.innerHTML = '';
  r.findings.forEach(item => { const li = document.createElement('li'); li.textContent = item; f.appendChild(li); });
  f.classList.toggle('hidden', r.findings.length === 0);
  const prov = Array.isArray(r.provenance) ? r.provenance : [];
  const whyBar = document.getElementById('whyBar');
  const whyPane = document.getElementById('whyPane');
  const whyList = document.getElementById('whyList');
  whyList.innerHTML = '';
  prov.forEach(p => { const d = document.createElement('div'); d.textContent = p; whyList.appendChild(d); });
  whyBar.classList.toggle('hidden', prov.length === 0);
  if (prov.length === 0) {
    whyVisible = false;
    whyPane.classList.add('hidden');
    document.getElementById('whyBtn').textContent = 'Why?';
  }
  const roster = document.getElementById('roster');
  roster.innerHTML = '';
  s.members.forEach(m => {
    const div = document.createElement('div');
    div.className = 'worker';
    const st = humanState(m, s.board);
    const stopBtn = (m.name !== 'coordinator' && m.state !== 'killed') ? `<button class="ghost" style="padding:2px 6px;font-size:11px;" onclick="killWorker('${escapeHtml(m.name)}')">Stop</button>` : '';
    div.innerHTML = `<div class="head"><span>${escapeHtml(m.name)}</span><span class="state ${st.cls}">${st.text}</span></div>
      <div class="meta">${escapeHtml(m.model)}</div>
      <div style="font-size:11px;color:var(--muted);margin-bottom:4px;">${escapeHtml(m.brief || 'Coordinator')}</div>${stopBtn}`;
    roster.appendChild(div);
  });
  const board = document.getElementById('board');
  board.innerHTML = s.board.map(p => `<div>#${p.seq} <b>${escapeHtml(p.author)}</b>: ${escapeHtml(p.body)}</div>`).join('');
}
refresh();
</script>
</body>
</html>
"#;

pub fn bind_and_serve(addr: &str, agent: Arc<SuperAgent>) -> Result<(), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    for stream in listener.incoming().flatten() {
        let agent = Arc::clone(&agent);
        thread::spawn(move || {
            let _ = handle_connection(stream, &agent);
        });
    }
    Ok(())
}

pub fn start_background_server(
    addr: &str,
    agent: Arc<SuperAgent>,
) -> Result<(SocketAddr, JoinHandle<()>), String> {
    let listener = TcpListener::bind(addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    let local_addr = listener.local_addr().map_err(|e| e.to_string())?;
    let handle = thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let agent = Arc::clone(&agent);
            thread::spawn(move || {
                let _ = handle_connection(stream, &agent);
            });
        }
    });
    Ok((local_addr, handle))
}

fn handle_connection(mut stream: TcpStream, agent: &SuperAgent) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return write_response(&mut stream, 400, "text/plain", b"bad request");
    }
    let method = parts[0];
    let path = parts[1];

    let mut content_len = 0usize;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 || header == "\r\n" || header == "\n" {
            break;
        }
        if let Some((k, v)) = header.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_len.min(1_048_576)];
    if !body.is_empty() {
        reader.read_exact(&mut body)?;
    }
    let body_str = String::from_utf8_lossy(&body);

    match (method, path) {
        ("GET", "/") => write_response(&mut stream, 200, "text/html; charset=utf-8", INDEX_HTML.as_bytes()),
        ("GET", "/api/state") => {
            let payload = state_payload(agent).to_compact_string();
            write_response(&mut stream, 200, "application/json", payload.as_bytes())
        }
        ("POST", "/api/reset") => match agent.reset_swarm() {
            Ok(_) => {
                let payload = state_payload(agent).to_compact_string();
                write_response(&mut stream, 200, "application/json", payload.as_bytes())
            }
            Err(err) => {
                let err_json = JsonValue::obj(vec![("error", JsonValue::Str(err))]).to_compact_string();
                write_response(&mut stream, 400, "application/json", err_json.as_bytes())
            }
        },
        ("POST", "/api/cancel") => match agent.cancel_run() {
            Ok(_) => {
                let payload = state_payload(agent).to_compact_string();
                write_response(&mut stream, 200, "application/json", payload.as_bytes())
            }
            Err(err) => {
                let err_json = JsonValue::obj(vec![("error", JsonValue::Str(err))]).to_compact_string();
                write_response(&mut stream, 400, "application/json", err_json.as_bytes())
            }
        },
        ("POST", "/api/goal") => match JsonValue::parse(&body_str)
            .map_err(|e| e.to_string())
            .and_then(|v| {
                v.get("goal")
                    .and_then(|g| g.as_str())
                    .map(|s| s.to_string())
                    .ok_or_else(|| "missing goal".to_string())
            })
            .and_then(|goal| agent.submit_goal(&goal))
        {
            Ok(_) => {
                let payload = state_payload(agent).to_compact_string();
                write_response(&mut stream, 200, "application/json", payload.as_bytes())
            }
            Err(err) => {
                let err_json = JsonValue::obj(vec![("error", JsonValue::Str(err))]).to_compact_string();
                write_response(&mut stream, 400, "application/json", err_json.as_bytes())
            }
        },
        ("POST", "/api/post") => match JsonValue::parse(&body_str)
            .map_err(|e| e.to_string())
            .and_then(|v| {
                let author = v.get("author").and_then(|a| a.as_str()).unwrap_or("coordinator");
                let text = v
                    .get("body")
                    .and_then(|b| b.as_str())
                    .ok_or_else(|| "missing body".to_string())?;
                agent.post_message(author, text)
            }) {
            Ok(()) => {
                let payload = state_payload(agent).to_compact_string();
                write_response(&mut stream, 200, "application/json", payload.as_bytes())
            }
            Err(err) => {
                let err_json = JsonValue::obj(vec![("error", JsonValue::Str(err))]).to_compact_string();
                write_response(&mut stream, 400, "application/json", err_json.as_bytes())
            }
        },
        ("POST", "/api/kill") => match JsonValue::parse(&body_str)
            .map_err(|e| e.to_string())
            .and_then(|v| {
                let name = v
                    .get("name")
                    .and_then(|n| n.as_str())
                    .ok_or_else(|| "missing name".to_string())?;
                let landed = v.get("landed").and_then(|b| b.as_bool()).unwrap_or(false);
                agent.kill_worker(name, landed)
            }) {
            Ok(_) => {
                let payload = state_payload(agent).to_compact_string();
                write_response(&mut stream, 200, "application/json", payload.as_bytes())
            }
            Err(err) => {
                let err_json = JsonValue::obj(vec![("error", JsonValue::Str(err))]).to_compact_string();
                write_response(&mut stream, 400, "application/json", err_json.as_bytes())
            }
        },
        _ => write_response(&mut stream, 404, "text/plain", b"not found"),
    }
}

pub fn index_html() -> &'static str {
    INDEX_HTML
}

pub fn state_payload(agent: &SuperAgent) -> JsonValue {
    let snap = agent.snapshot();
    let rollup = agent.rollup();
    let goals = agent.goals_snapshot();
    let rsi_summary = RsiLedger::load_or_init(agent.swarm_dir()).summary_line();
    JsonValue::obj(vec![
        ("mode", JsonValue::Str("swarm".to_string())),
        ("swarm_always_on", JsonValue::Bool(agent.is_swarm_always_on())),
        ("interaction_mode", JsonValue::Str(agent.interaction_mode().to_string())),
        ("backend", JsonValue::Str(agent.backend_label())),
        ("rsi_summary", JsonValue::Str(rsi_summary)),
        ("progress", agent.progress().to_json_value()),
        ("rollup", rollup.to_json_value()),
        ("goals", goals.to_json_value()),
        ("swarm", snap.to_json_value()),
    ])
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        reason,
        content_type,
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}
