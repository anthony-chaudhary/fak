use fak_agent_ui::eval::run_eval;
use fak_agent_ui::json::JsonValue;
use fak_agent_ui::rollup::synthesize_rollup;
use fak_agent_ui::router::RouterConfig;
use fak_agent_ui::super_agent::{Backend, SuperAgent};
use fak_agent_ui::swarm::{MemberState, SwarmState, SWARM_COORDINATOR_NAME, SWARM_SCHEMA_VERSION};
use fak_agent_ui::tui::render_frame;
use fak_agent_ui::web::start_background_server;
use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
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
    assert!(rollup.verdict.starts_with("Done"));
    assert!((1..=3).contains(&rollup.findings.len()));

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
fn tui_render_hides_board_by_default_and_uses_plain_labels() {
    let dir = temp_swarm_dir("tui");
    let agent = SuperAgent::new(dir.clone(), "fak-pro", Backend::LocalSim, 120).unwrap();
    let rollup = agent.submit_goal("Render witness check").unwrap();
    let snap = agent.snapshot();

    let compact = render_frame(&snap, &rollup, false, false);
    assert!(compact.contains("THE 3 THINGS"));
    assert!(compact.contains("READY"));
    assert!(compact.contains("DONE"));
    assert!(!compact.contains("WAITING"));
    assert!(!compact.contains("converged"));
    assert!(!compact.contains("RAW MESSAGES"));

    let expanded = render_frame(&snap, &rollup, true, false);
    assert!(expanded.contains("RAW MESSAGES"));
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
    assert!(rollup.verdict.starts_with("Needs attention"));
    assert!(rollup.next_move.contains("builder"));
}

#[test]
fn web_ui_serves_clean_html_dispatches_and_resets() {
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
    assert!(html_resp.contains("--bg: #ffffff"));
    assert!(!html_resp.contains("<h1>fak</h1>"));
    assert!(html_resp.contains("input[type=text]:disabled"));
    assert!(html_resp.contains("input.disabled = true"));
    assert!(html_resp.contains("loaderTrack"));
    assert!(html_resp.contains("@keyframes glide"));
    assert!(html_resp.contains("renderProgress"));
    assert!(html_resp.contains("stopRun"));
    assert!(html_resp.contains("Escape"));
    assert!(html_resp.contains("/api/cancel"));
    assert!(html_resp.contains(">Set Goal<"));
    assert!(html_resp.contains("Set a goal..."));
    assert!(html_resp.contains("goalPin"));
    assert!(html_resp.contains(">More<"));
    assert!(html_resp.contains(">New<"));
    assert!(html_resp.contains("connPill"));
    assert!(html_resp.contains("personalityBtn"));

    let mut state_stream = TcpStream::connect(addr).unwrap();
    state_stream
        .write_all(b"GET /api/state HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut state_resp = String::new();
    state_stream.read_to_string(&mut state_resp).unwrap();
    let (_, state_body) = state_resp.split_once("\r\n\r\n").unwrap();
    let state_parsed = JsonValue::parse(state_body).unwrap();
    assert_eq!(state_parsed.get("swarm_always_on").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(state_parsed.get("interaction_mode").and_then(|v| v.as_str()), Some("goal"));
    assert!(state_parsed.get("goals").and_then(|g| g.get("goals")).and_then(|a| a.as_array()).is_some());
    assert_eq!(
        state_parsed
            .get("progress")
            .and_then(|p| p.get("active"))
            .and_then(|v| v.as_bool()),
        Some(false)
    );
    assert_eq!(
        state_parsed
            .get("progress")
            .and_then(|p| p.get("phase"))
            .and_then(|v| v.as_str()),
        Some("idle")
    );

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
    assert!(parsed
        .get("rollup")
        .and_then(|r| r.get("verdict"))
        .and_then(|v| v.as_str())
        .unwrap()
        .starts_with("Done"));
    assert_eq!(
        parsed
            .get("rollup")
            .and_then(|r| r.get("goal_status"))
            .and_then(|v| v.as_str()),
        Some("achieved")
    );
    assert_eq!(
        parsed
            .get("rollup")
            .and_then(|r| r.get("goal"))
            .and_then(|v| v.as_str()),
        Some("Verify HTTP swarm dispatch")
    );

    let mut reset_stream = TcpStream::connect(addr).unwrap();
    reset_stream
        .write_all(b"POST /api/reset HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut reset_resp = String::new();
    reset_stream.read_to_string(&mut reset_resp).unwrap();
    let (_, reset_body) = reset_resp.split_once("\r\n\r\n").unwrap();
    let reset_parsed = JsonValue::parse(reset_body).unwrap();
    assert_eq!(
        reset_parsed
            .get("rollup")
            .and_then(|r| r.get("verdict"))
            .and_then(|v| v.as_str()),
        Some("Ready")
    );
    assert_eq!(
        reset_parsed
            .get("swarm")
            .and_then(|s| s.get("members"))
            .and_then(|m| m.as_array())
            .map(|a| a.len()),
        Some(1)
    );

    let mut cancel_stream = TcpStream::connect(addr).unwrap();
    cancel_stream
        .write_all(b"POST /api/cancel HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut cancel_resp = String::new();
    cancel_stream.read_to_string(&mut cancel_resp).unwrap();
    let (_, cancel_body) = cancel_resp.split_once("\r\n\r\n").unwrap();
    let cancel_parsed = JsonValue::parse(cancel_body).unwrap();
    assert_eq!(
        cancel_parsed
            .get("rollup")
            .and_then(|r| r.get("verdict"))
            .and_then(|v| v.as_str()),
        Some("Stopped")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn router_backend_dispatches_workers_and_synthesizes_rollup() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        for idx in 0..4 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let content = if idx < 3 {
                "worker verified endpoint"
            } else {
                "VERDICT: Done (3/3 finished)\nFINDING: scout mapped endpoint\nFINDING: builder wired HTTP\nFINDING: verifier passed\nNEXT: dogfood live"
            };
            let body = JsonValue::obj(vec![
                ("model", JsonValue::Str("aegis/inkling2-mini".into())),
                (
                    "choices",
                    JsonValue::Array(vec![JsonValue::obj(vec![(
                        "message",
                        JsonValue::obj(vec![("content", JsonValue::Str(content.into()))]),
                    )])]),
                ),
                (
                    "usage",
                    JsonValue::obj(vec![
                        ("prompt_tokens", JsonValue::UInt(10)),
                        ("completion_tokens", JsonValue::UInt(8)),
                    ]),
                ),
            ])
            .to_compact_string();
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).unwrap();
        }
    });

    let dir = temp_swarm_dir("router");
    let agent = SuperAgent::new(
        dir.clone(),
        "aegis/inkling2-mini",
        Backend::RouterHttp(RouterConfig {
            base_url: format!("http://{}", addr),
            model: "aegis/inkling2-mini".into(),
            key_file: None,
            timeout_secs: 5,
        }),
        120,
    )
    .unwrap();
    let rollup = agent.submit_goal("Implement live router").unwrap();
    assert_eq!(rollup.verdict, "Done (3/3 finished)");
    assert_eq!(rollup.findings.len(), 3);
    assert_eq!(rollup.next_move, "dogfood live");
    assert_eq!(agent.rollup().verdict, "Done (3/3 finished)");
    handle.join().unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn eval_suite_passes_offline() {
    let report = run_eval(Backend::LocalSim, "fak-pro").unwrap();
    assert!(report.all_passed());
    assert_eq!(report.total, 14);
    assert_eq!(report.overall_score, 100);
    assert_eq!(report.eval_debt, 0);
}

#[test]
fn web_ui_escapes_xss_and_exposes_retry_and_why_drilldown() {
    let html = fak_agent_ui::web::index_html();
    assert!(html.contains("function escapeHtml"));
    assert!(!html.contains("${m.brief ||"));
    assert!(!html.contains("${p.body}"));
    assert!(html.contains("id=\"retryBtn\""));
    assert!(html.contains("function retryGoal"));
    assert!(html.contains("lastSubmittedGoal"));
    assert!(html.contains("id=\"whyBtn\""));
    assert!(html.contains("id=\"whyPane\" class=\"hidden\""));
}

#[test]
fn rsi_loop_climbs_degraded_policy_and_records_keep_revert_ledger() {
    let dir = temp_swarm_dir("rsi-climb");
    let degraded = fak_agent_ui::policy::AgentUiPolicy {
        schema: fak_agent_ui::policy::POLICY_SCHEMA_VERSION.to_string(),
        max_findings: 3,
        max_finding_chars: 160,
        worker_synthesis_chars: 115,
        strip_internal_jargon: false,
        include_prior_goal_context: false,
        enable_provenance: false,
    };
    degraded.save_to_dir(&dir).unwrap();

    let report = fak_agent_ui::rsi::run_rsi_loop(&dir, Backend::LocalSim, "fak-pro", 6, true).unwrap();
    assert!(report.baseline_score < 100);
    assert_eq!(report.final_score, 100);
    assert!(report.kept >= 4);
    assert!(report.holdout_passed);
    assert!(report.applied);
    assert!(fak_agent_ui::policy::AgentUiPolicy::file_path(&dir).is_file());
    assert!(fak_agent_ui::rsi::RsiLedger::file_path(&dir).is_file());

    let reloaded = fak_agent_ui::policy::AgentUiPolicy::load_or_default(&dir);
    assert!(reloaded.strip_internal_jargon);
    assert!(reloaded.include_prior_goal_context);
    assert!(reloaded.enable_provenance);
    assert!(reloaded.worker_synthesis_chars >= 600);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn goal_ledger_persists_across_restarts_and_swarm_is_always_on() {
    let dir = temp_swarm_dir("goals-persist");
    {
        let agent = SuperAgent::new(dir.clone(), "fak-pro", Backend::LocalSim, 120).unwrap();
        assert!(agent.is_swarm_always_on());
        assert_eq!(agent.interaction_mode(), "goal");
        let rollup = agent.submit_goal("Audit goal persistence across restarts").unwrap();
        assert!(rollup.swarm_always_on);
        assert_eq!(rollup.interaction_mode, "goal");
        assert_eq!(rollup.goal, "Audit goal persistence across restarts");
        assert_eq!(rollup.goal_status, "achieved");
    }

    let reloaded = SuperAgent::new(dir.clone(), "fak-pro", Backend::LocalSim, 120).unwrap();
    assert!(reloaded.is_swarm_always_on());
    let ledger = reloaded.goals_snapshot();
    assert_eq!(ledger.goals.len(), 1);
    assert_eq!(ledger.goals[0].objective, "Audit goal persistence across restarts");
    assert_eq!(ledger.goals[0].status, fak_agent_ui::goals::GoalStatus::Achieved);
    let _ = fs::remove_dir_all(&dir);
}
