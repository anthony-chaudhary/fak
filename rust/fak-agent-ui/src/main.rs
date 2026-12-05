use fak_agent_ui::eval::run_eval;
use fak_agent_ui::json::JsonValue;
use fak_agent_ui::router::{
    auto_discover_router, resolve_base_url, RouterConfig, DEFAULT_INKLING_MODEL,
};
use fak_agent_ui::rsi::run_rsi_loop;
use fak_agent_ui::super_agent::{Backend, SuperAgent};
use fak_agent_ui::tui::{render_frame, run_interactive};
use fak_agent_ui::web::bind_and_serve;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

const USAGE: &str = "\
fak-agent-ui v1 (pure Rust, Swarm-always-on & Goal-by-default Super-Agent)

Usage:
  fak-agent-ui [flags] [goal text]

Modes:
  (default)                   Interactive Goal-by-default Swarm TUI
  <goal text> / --goal <text> Pin & execute a Goal on the always-on Swarm and print 3-thing rollup
  --demo                      Run deterministic offline Swarm demo and print 3-thing rollup
  --web                       Launch local Web UI (Swarm Command Center)
  --eval                      Run Swarm + UX contract eval suite
  --rsi                       Run witnessed, holdout-gated RSI self-improvement loop
  --budget <N>                Max RSI iterations (default: 6)
  --apply                     Persist improved policy and RSI ledger to --dir
  --selfcheck                 Run offline end-to-end verification

Flags:
  --dir <path>                Swarm state dir (default: .fak/ultracode/swarm/default)
  --backend <auto|local|fak|router> Worker backend (default: auto)
  --base-url <url>            Router base URL for --backend router (default: FAK_ROUTER_URL or http://127.0.0.1:18101)
  --key-file <path>           Bearer key file for --backend router (default: ~/.fak/router/gateway.key)
  --fak-bin <path>            fak binary for --backend fak (default: fak)
  --model <name>              Model id (default: fak-pro, or aegis/inkling2-mini for --backend router)
  --addr <host:port>          Web UI listen address (default: 127.0.0.1:7788)
  --board                     Show raw shared board drawer in TUI output
  --json                      Emit JSON rollup + swarm state
  --no-color                  Disable ANSI colors
  -h, --help                  Show this help";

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
    let mut eval = false;
    let mut rsi = false;
    let mut rsi_budget = 6usize;
    let mut rsi_apply = false;
    let mut selfcheck = false;
    let mut show_board = false;
    let mut as_json = false;
    let mut ansi = true;
    let mut dir = PathBuf::from(".fak/ultracode/swarm/default");
    let mut backend_kind = "auto".to_string();
    let mut base_url: Option<String> = None;
    let mut key_file: Option<PathBuf> = None;
    let mut fak_bin = "fak".to_string();
    let mut model: Option<String> = None;
    let mut addr = "127.0.0.1:7788".to_string();

    let mut positional_goal: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("{}", USAGE);
                return Ok(());
            }
            "--demo" => demo = true,
            "--web" => web = true,
            "--eval" => eval = true,
            "--rsi" => rsi = true,
            "--apply" => rsi_apply = true,
            "--budget" => {
                i += 1;
                let raw = args.get(i).ok_or("--budget requires a value")?;
                rsi_budget = raw.parse::<usize>().map_err(|_| format!("invalid --budget {:?}", raw))?;
            }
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
            "--base-url" => {
                i += 1;
                base_url = Some(args.get(i).ok_or("--base-url requires a value")?.clone());
            }
            "--key-file" => {
                i += 1;
                key_file = Some(PathBuf::from(args.get(i).ok_or("--key-file requires a value")?));
            }
            "--fak-bin" => {
                i += 1;
                fak_bin = args.get(i).ok_or("--fak-bin requires a value")?.clone();
            }
            "--model" => {
                i += 1;
                model = Some(args.get(i).ok_or("--model requires a value")?.clone());
            }
            "--addr" => {
                i += 1;
                addr = args.get(i).ok_or("--addr requires a value")?.clone();
            }
            other if other.starts_with('-') => return Err(format!("unknown flag {:?}", other)),
            other => positional_goal.push(other.to_string()),
        }
        i += 1;
    }
    if goal.is_none() && !positional_goal.is_empty() {
        goal = Some(positional_goal.join(" "));
    }

    if selfcheck {
        return run_selfcheck();
    }

    let (backend, resolved_model) = match backend_kind.as_str() {
        "auto" => {
            if let Some(cfg) = auto_discover_router(
                base_url.as_deref(),
                key_file.as_deref(),
                model.as_deref(),
            ) {
                let m = cfg.model.clone();
                (Backend::RouterHttp(cfg), m)
            } else {
                (Backend::LocalSim, model.unwrap_or_else(|| "fak-pro".to_string()))
            }
        }
        "local" => (Backend::LocalSim, model.unwrap_or_else(|| "fak-pro".to_string())),
        "fak" => {
            let m = model.unwrap_or_else(|| "fak-pro".to_string());
            (
                Backend::FakCli {
                    binary: fak_bin,
                    model: m.clone(),
                },
                m,
            )
        }
        "router" => {
            let m = model.unwrap_or_else(|| DEFAULT_INKLING_MODEL.to_string());
            (
                Backend::RouterHttp(RouterConfig {
                    base_url: resolve_base_url(base_url.as_deref()),
                    model: m.clone(),
                    key_file,
                    timeout_secs: 60,
                }),
                m,
            )
        }
        other => {
            return Err(format!(
                "unknown backend {:?} (expected auto, local, fak, or router)",
                other
            ))
        }
    };

    if rsi {
        let report = run_rsi_loop(&dir, backend, &resolved_model, rsi_budget, rsi_apply)?;
        if as_json {
            print!("{}", report.to_json_value().to_pretty_string());
        } else {
            println!(
                "RSI {}% -> {}% (kept={}, reverted={}, holdout_passed={}, applied={})",
                report.baseline_score,
                report.final_score,
                report.kept,
                report.reverted,
                report.holdout_passed,
                report.applied
            );
        }
        return Ok(());
    }

    if eval {
        let report = run_eval(backend, &resolved_model)?;
        if as_json {
            print!("{}", report.to_json_value().to_pretty_string());
        } else {
            println!(
                "EVAL {}/{} PASS ({}ms, backend={})",
                report.passed, report.total, report.elapsed_ms, report.backend
            );
            for check in &report.checks {
                println!(
                    "  [{}] {}: {}",
                    if check.passed { "PASS" } else { "FAIL" },
                    check.name,
                    check.detail
                );
            }
        }
        if !report.all_passed() {
            return Err(format!("{}/{} eval checks passed", report.passed, report.total));
        }
        return Ok(());
    }

    if demo {
        let demo_dir = env::temp_dir().join(format!("fak-agent-ui-demo-{}", process::id()));
        let _ = fs::remove_dir_all(&demo_dir);
        let agent = SuperAgent::new(demo_dir.clone(), &resolved_model, Backend::LocalSim, 120)?;
        let rollup = agent.submit_goal("Ship pure-Rust v1 Swarm UI/UX for fak native agent")?;
        let snap = agent.snapshot();
        if as_json {
            let out = JsonValue::obj(vec![
                ("mode", JsonValue::Str("swarm".into())),
                ("swarm_always_on", JsonValue::Bool(agent.is_swarm_always_on())),
                ("interaction_mode", JsonValue::Str(agent.interaction_mode().into())),
                ("backend", JsonValue::Str(agent.backend_label())),
                ("rollup", rollup.to_json_value()),
                ("goals", agent.goals_snapshot().to_json_value()),
                ("swarm", snap.to_json_value()),
            ]);
            print!("{}", out.to_pretty_string());
        } else {
            print!("{}", render_frame(&snap, &rollup, show_board, ansi));
        }
        let _ = fs::remove_dir_all(&demo_dir);
        return Ok(());
    }

    let agent = Arc::new(SuperAgent::new(dir, &resolved_model, backend, 120)?);

    if let Some(goal_text) = goal {
        let rollup = agent.submit_goal(&goal_text)?;
        let snap = agent.snapshot();
        if as_json {
            let out = JsonValue::obj(vec![
                ("mode", JsonValue::Str("swarm".into())),
                ("swarm_always_on", JsonValue::Bool(agent.is_swarm_always_on())),
                ("interaction_mode", JsonValue::Str(agent.interaction_mode().into())),
                ("backend", JsonValue::Str(agent.backend_label())),
                ("rollup", rollup.to_json_value()),
                ("goals", agent.goals_snapshot().to_json_value()),
                ("swarm", snap.to_json_value()),
            ]);
            print!("{}", out.to_pretty_string());
        } else {
            print!("{}", render_frame(&snap, &rollup, show_board, ansi));
        }
        return Ok(());
    }

    if web {
        println!(
            "fak-agent-ui: Swarm Command Center listening on http://{} ({})",
            addr,
            agent.backend_label()
        );
        return bind_and_serve(&addr, agent);
    }

    run_interactive(&agent, ansi)
}

fn run_selfcheck() -> Result<(), String> {
    let dir = env::temp_dir().join(format!("fak-agent-ui-selfcheck-{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    let agent = SuperAgent::new(dir.clone(), "fak-pro", Backend::LocalSim, 120)?;
    let rollup = agent.submit_goal("Implement selfcheck swarm delegation and 3-thing rollup")?;
    let snap = agent.snapshot();
    let reloaded_goals = fak_agent_ui::goals::GoalLedger::load_or_init(&dir)?;
    if rollup.mode != "swarm"
        || !rollup.swarm_always_on
        || rollup.interaction_mode != "goal"
        || reloaded_goals.goals.len() != 1
        || snap.members.len() < 2
        || rollup.findings.len() > 3
    {
        let _ = fs::remove_dir_all(&dir);
        return Err("selfcheck invariants failed".to_string());
    }
    let _ = fs::remove_dir_all(&dir);
    println!(
        "SELFCHECK PASS mode={} swarm_always_on={} interaction_mode={} workers={} findings={} schema={}",
        rollup.mode,
        rollup.swarm_always_on,
        rollup.interaction_mode,
        snap.members.len() - 1,
        rollup.findings.len(),
        snap.schema
    );
    Ok(())
}
