use crate::json::JsonValue;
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
<title>fak native agent — Swarm Command Center</title>
<style>
  :root {
    --bg: #0b0f17; --card: #121826; --border: #232d42;
    --text: #e6edf7; --muted: #8b9bb4; --accent: #38bdf8;
    --green: #34d399; --yellow: #fbbf24; --red: #f87171;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); }
  .wrap { max-width: 980px; margin: 0 auto; padding: 24px 18px 48px; }
  .top { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 18px; }
  .badge { display: inline-flex; align-items: center; gap: 8px; padding: 6px 12px; border-radius: 999px; background: rgba(56,189,248,0.12); border: 1px solid rgba(56,189,248,0.35); color: var(--accent); font-weight: 700; font-size: 12px; letter-spacing: 0.04em; }
  .composer { display: flex; gap: 10px; margin-bottom: 18px; }
  input[type=text] { flex: 1; padding: 12px 14px; border-radius: 10px; border: 1px solid var(--border); background: var(--card); color: var(--text); font-size: 14px; }
  button { padding: 10px 16px; border-radius: 10px; border: 1px solid var(--border); background: var(--accent); color: #06121e; font-weight: 700; cursor: pointer; }
  button.ghost { background: transparent; color: var(--muted); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-bottom: 16px; }
  .card h2 { margin: 0 0 12px; font-size: 13px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .thing { margin-bottom: 10px; font-size: 15px; line-height: 1.45; }
  .thing strong { color: var(--accent); }
  ul.findings { margin: 6px 0 8px 18px; padding: 0; }
  ul.findings li { margin: 4px 0; }
  .roster { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px; }
  .worker { border: 1px solid var(--border); border-radius: 10px; padding: 12px; background: rgba(255,255,255,0.02); }
  .worker .head { display: flex; justify-content: space-between; align-items: center; font-weight: 700; margin-bottom: 4px; }
  .state { font-size: 11px; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); text-transform: uppercase; }
  .waiting { color: var(--green); } .working { color: var(--yellow); } .killed { color: var(--red); }
  .meta { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .board { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); max-height: 260px; overflow-y: auto; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <div class="badge">SWARM MODE · SUPER-AGENT DEFAULT</div>
      <h1 style="margin:8px 0 2px;font-size:22px;">fak native agent v1</h1>
      <div id="subtitle" style="color:var(--muted);font-size:13px;">Loading swarm state...</div>
    </div>
    <button class="ghost" onclick="toggleBoard()">Toggle Raw Board (<span id="boardCount">0</span>)</button>
  </div>
  <form class="composer" onsubmit="submitGoal(event)">
    <input id="goalInput" type="text" placeholder="Give the Super-Agent a goal (delegates to scout / builder / verifier)..." />
    <button type="submit">Dispatch Swarm</button>
  </form>
  <div class="card">
    <h2>The 3 Things</h2>
    <div class="thing"><strong>1. Verdict:</strong> <span id="verdict">-</span></div>
    <div class="thing"><strong>2. Findings:</strong><ul id="findings" class="findings"></ul></div>
    <div class="thing" style="margin-bottom:0;"><strong>3. Next Move:</strong> <span id="nextMove">-</span></div>
  </div>
  <div class="card">
    <h2>Swarm Roster</h2>
    <div id="roster" class="roster"></div>
  </div>
  <div id="boardCard" class="card hidden">
    <h2>Raw Shared Board (Hidden By Default)</h2>
    <div id="board" class="board"></div>
  </div>
</div>
<script>
let boardVisible = false;
function toggleBoard() {
  boardVisible = !boardVisible;
  document.getElementById('boardCard').classList.toggle('hidden', !boardVisible);
}
async function refresh() {
  const res = await fetch('/api/state');
  const data = await res.json();
  render(data);
}
async function submitGoal(e) {
  e.preventDefault();
  const input = document.getElementById('goalInput');
  const goal = input.value.trim();
  if (!goal) return;
  input.value = '';
  const res = await fetch('/api/goal', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ goal })
  });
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
function render(data) {
  const r = data.rollup;
  const s = data.swarm;
  document.getElementById('subtitle').textContent = (s.title || 'untitled swarm') + ' · schema ' + s.schema;
  document.getElementById('boardCount').textContent = r.hidden_board_posts;
  document.getElementById('verdict').textContent = r.verdict;
  document.getElementById('nextMove').textContent = r.next_move;
  const f = document.getElementById('findings');
  f.innerHTML = '';
  r.findings.forEach(item => { const li = document.createElement('li'); li.textContent = item; f.appendChild(li); });
  const roster = document.getElementById('roster');
  roster.innerHTML = '';
  s.members.forEach(m => {
    const div = document.createElement('div');
    div.className = 'worker';
    const killBtn = (m.name !== 'coordinator' && m.state !== 'killed') ? `<button class="ghost" style="padding:4px 8px;font-size:11px;" onclick="killWorker('${m.name}')">Kill</button>` : '';
    div.innerHTML = `<div class="head"><span>${m.name}</span><span class="state ${m.state}">${m.state}</span></div>
      <div class="meta">${m.workspace} · ${m.model}</div>
      <div style="font-size:12px;margin-bottom:8px;">${m.brief || 'super-agent coordinator'}</div>${killBtn}`;
    roster.appendChild(div);
  });
  const board = document.getElementById('board');
  board.innerHTML = s.board.map(p => `<div>#${p.seq} [${p.kind}] <b>${p.author}</b>: ${p.body}</div>`).join('');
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

fn state_payload(agent: &SuperAgent) -> JsonValue {
    let snap = agent.snapshot();
    let rollup = agent.rollup();
    JsonValue::obj(vec![
        ("mode", JsonValue::Str("swarm".to_string())),
        ("rollup", rollup.to_json_value()),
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
