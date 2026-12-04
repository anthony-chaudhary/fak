use fak_agent_ui::json::JsonValue;
use fak_agent_ui::rollup::synthesize_rollup;
use fak_agent_ui::super_agent::{Backend, SuperAgent};
use fak_agent_ui::swarm::{MemberState, SwarmState, SWARM_COORDINATOR_NAME, SWARM_SCHEMA_VERSION};
use fak_agent_ui::tui::render_frame;
use fak_agent_ui::web::start_background_server;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_swarm_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = env::temp_dir().join(format!("fak-agent-ui-{}-{}", tag, nanos));
    let _ = fs::remove_dir_all(&dir);
    dir
}

#[test]
fn super_agent_defaults_to_swarm_and_three_thing_rollup() {
    let dir = temp_swarm_dir("delegation");
    let agent = SuperAgent::new(dir.clone(), "fak-pro", Backend::LocalSim, 120).unwrap();
    let rollup = agent.submit_goal("Implement native Rust UI").unwrap();
    assert_eq!(rollup.mode, "swarm");
    assert!(rollup.verdict.starts_with("DONE"));
    assert!((1..=3).contains(&rollup.findings.len()));
    assert!(!rollup.next_move.is_empty());

    let snap = agent.snapshot();
    assert_eq!(snap.schema, SWARM_SCHEMA_VERSION);
    assert_eq!(snap.members.len(), 4);
    assert_eq!(snap.members[0].name, SWARM_COORDINATOR_NAME);
    assert!(snap.members.iter().any(|m| m.name == "scout"));
    assert!(snap.members.iter().any(|m| m.name == "builder"));
    assert!(snap.members.iter().any(|m| m.name == "verifier"));

    let reloaded = SwarmState::load_from_dir(&dir).unwrap();
    assert_eq!(reloaded.members.len(), 4);
    assert_eq!(reloaded.board.len(), 6);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tui_render_hides_board_by_default_and_reveals_on_drilldown() {
    let dir = temp_swarm_dir("tui");
    let agent = SuperAgent::new(dir.clone(), "fak-pro", Backend::LocalSim, 120).unwrap();
    let rollup = agent.submit_goal("Render witness check").unwrap();
    let snap = agent.snapshot();

    let compact = render_frame(&snap, &rollup, false, false);
    assert!(compact.contains("SWARM MODE (SUPER-AGENT)"));
    assert!(compact.contains("THE 3 THINGS"));
    assert!(compact.contains("1. VERDICT:"));
    assert!(compact.contains("2. FINDINGS:"));
    assert!(compact.contains("3. NEXT MOVE:"));
    assert!(!compact.contains("RAW SHARED BOARD"));

    let expanded = render_frame(&snap, &rollup, true, false);
    assert!(expanded.contains("RAW SHARED BOARD (DRILL-DOWN)"));
    assert!(expanded.contains("#1 [brief] coordinator:"));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn stall_detection_surfaces_in_rollup() {
    let mut s = SwarmState::new("stall", "fak-pro", 1_000);
    s.add_worker(
        "coordinator",
        "builder",
        "Work slice",
        None,
        fak_agent_ui::swarm::WorkspaceMode::Share,
        None,
        1_001,
    )
    .unwrap();
    s.set_state("builder", MemberState::Working, 1_005).unwrap();
    let rollup = synthesize_rollup(&s, 1_200, 60);
    assert_eq!(rollup.stalled_workers, 1);
    assert!(rollup.verdict.starts_with("STALLED"));
    assert!(rollup.next_move.contains("@builder"));
}

#[test]
fn web_ui_serves_html_and_dispatches_swarm_goals() {
    let dir = temp_swarm_dir("web");
    let agent = Arc::new(SuperAgent::new(dir.clone(), "fak-pro", Backend::LocalSim, 120).unwrap());
    let (addr, _handle) = start_background_server("127.0.0.1:0", Arc::clone(&agent)).unwrap();

    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut html_resp = String::new();
    stream.read_to_string(&mut html_resp).unwrap();
    assert!(html_resp.contains("200 OK"));
    assert!(html_resp.contains("SWARM MODE"));
    assert!(html_resp.contains("The 3 Things"));

    let body = r#"{"goal":"Verify HTTP swarm dispatch"}"#;
    let req = format!(
        "POST /api/goal HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    let mut post_stream = TcpStream::connect(addr).unwrap();
    post_stream.write_all(req.as_bytes()).unwrap();
    let mut json_resp = String::new();
    post_stream.read_to_string(&mut json_resp).unwrap();
    let (_, json_body) = json_resp.split_once("\r\n\r\n").unwrap();
    let parsed = JsonValue::parse(json_body).unwrap();
    assert_eq!(parsed.get("mode").and_then(|v| v.as_str()), Some("swarm"));
    assert!(parsed
        .get("rollup")
        .and_then(|r| r.get("verdict"))
        .and_then(|v| v.as_str())
        .unwrap()
        .starts_with("DONE"));
    let _ = fs::remove_dir_all(&dir);
}
