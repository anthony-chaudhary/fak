use fak_agent_ui::json::JsonValue;
use fak_agent_ui::super_agent::{Backend, SuperAgent};
use fak_agent_ui::tui::{render_frame, run_interactive};
use fak_agent_ui::web::bind_and_serve;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

const USAGE: &str = "\
fak-agent-ui v1 (pure Rust, Swarm-default Super-Agent)

Usage:
  fak-agent-ui [flags]

Modes:
  (default)             Interactive Swarm-mode TUI
  --goal <text>         Delegate one goal to the Super-Agent Swarm and print 3-thing rollup
  --demo                Run deterministic offline Swarm demo and print 3-thing rollup
  --web                 Launch local Web UI (Swarm Command Center)
  --selfcheck           Run offline end-to-end verification

Flags:
  --dir <path>          Swarm state dir (default: .fak/ultracode/swarm/default)
  --backend <local|fak> Worker execution backend (default: local)
  --fak-bin <path>      fak binary for --backend fak (default: fak)
  --model <name>        Default model (default: fak-pro)
  --addr <host:port>    Web UI listen address (default: 127.0.0.1:7788)
  --board               Show raw shared board drawer in TUI output
  --json                Emit JSON rollup + swarm state
  --no-color            Disable ANSI colors
  -h, --help            Show this help";

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if let Err(err) = run(&args) {
        eprintln!("fak-agent-ui: {}", err);
        process::exit(1);
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let mut goal: Option<String> = None;
    let mut demo = false;
    let mut web = false;
    let mut selfcheck = false;
    let mut show_board = false;
    let mut as_json = false;
    let mut ansi = true;
    let mut dir = PathBuf::from(".fak/ultracode/swarm/default");
    let mut backend_kind = "local".to_string();
    let mut fak_bin = "fak".to_string();
    let mut model = "fak-pro".to_string();
    let mut addr = "127.0.0.1:7788".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{}", USAGE);
                return Ok(());
            }
            "--demo" => demo = true,
            "--web" => web = true,
            "--selfcheck" => selfcheck = true,
            "--board" => show_board = true,
            "--json" => as_json = true,
            "--no-color" => ansi = false,
            "--goal" => {
                i += 1;
                goal = Some(args.get(i).ok_or("--goal requires a value")?.clone());
            }
            "--dir" => {
                i += 1;
                dir = PathBuf::from(args.get(i).ok_or("--dir requires a value")?);
            }
            "--backend" => {
                i += 1;
                backend_kind = args.get(i).ok_or("--backend requires a value")?.clone();
            }
            "--fak-bin" => {
                i += 1;
                fak_bin = args.get(i).ok_or("--fak-bin requires a value")?.clone();
            }
            "--model" => {
                i += 1;
                model = args.get(i).ok_or("--model requires a value")?.clone();
            }
            "--addr" => {
                i += 1;
                addr = args.get(i).ok_or("--addr requires a value")?.clone();
            }
            other => return Err(format!("unknown flag {:?}", other)),
        }
        i += 1;
    }

    if selfcheck {
        return run_selfcheck();
    }

    let backend = match backend_kind.as_str() {
        "local" => Backend::LocalSim,
        "fak" => Backend::FakCli {
            binary: fak_bin,
            model: model.clone(),
        },
        other => return Err(format!("unknown backend {:?} (expected local or fak)", other)),
    };

    if demo {
        let demo_dir = env::temp_dir().join(format!("fak-agent-ui-demo-{}", process::id()));
        let _ = fs::remove_dir_all(&demo_dir);
        let agent = SuperAgent::new(demo_dir.clone(), &model, Backend::LocalSim, 120)?;
        let rollup = agent.submit_goal("Ship pure-Rust v1 Swarm UI/UX for fak native agent")?;
        let snap = agent.snapshot();
        if as_json {
            let out = JsonValue::obj(vec![
                ("mode", JsonValue::Str("swarm".into())),
                ("rollup", rollup.to_json_value()),
                ("swarm", snap.to_json_value()),
            ]);
            print!("{}", out.to_pretty_string());
        } else {
            print!("{}", render_frame(&snap, &rollup, show_board, ansi));
        }
        let _ = fs::remove_dir_all(&demo_dir);
        return Ok(());
    }

    let agent = Arc::new(SuperAgent::new(dir, &model, backend, 120)?);

    if let Some(goal_text) = goal {
        let rollup = agent.submit_goal(&goal_text)?;
        let snap = agent.snapshot();
        if as_json {
            let out = JsonValue::obj(vec![
                ("mode", JsonValue::Str("swarm".into())),
                ("rollup", rollup.to_json_value()),
                ("swarm", snap.to_json_value()),
            ]);
            print!("{}", out.to_pretty_string());
        } else {
            print!("{}", render_frame(&snap, &rollup, show_board, ansi));
        }
        return Ok(());
    }

    if web {
        println!("fak-agent-ui: Swarm Command Center listening on http://{}", addr);
        return bind_and_serve(&addr, agent);
    }

    run_interactive(&agent, ansi)
}

fn run_selfcheck() -> Result<(), String> {
    let dir = env::temp_dir().join(format!("fak-agent-ui-selfcheck-{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    let agent = SuperAgent::new(dir.clone(), "fak-pro", Backend::LocalSim, 120)?;
    let rollup = agent.submit_goal("Selfcheck swarm delegation and 3-thing rollup")?;
    let snap = agent.snapshot();
    if rollup.mode != "swarm" || snap.members.len() != 4 || rollup.findings.len() > 3 {
        let _ = fs::remove_dir_all(&dir);
        return Err("selfcheck invariants failed".to_string());
    }
    let _ = fs::remove_dir_all(&dir);
    println!(
        "SELFCHECK PASS mode={} workers={} findings={} schema={}",
        rollup.mode,
        snap.members.len() - 1,
        rollup.findings.len(),
        snap.schema
    );
    Ok(())
}
