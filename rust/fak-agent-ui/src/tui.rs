use crate::rollup::RollupReport;
use crate::super_agent::SuperAgent;
use crate::swarm::{MemberState, SwarmState, SWARM_COORDINATOR_NAME};
use std::io::{self, BufRead, Write};
use std::sync::Arc;

pub fn render_frame(state: &SwarmState, rollup: &RollupReport, show_board: bool, ansi: bool) -> String {
    let (bold, cyan, green, yellow, red, dim, reset) = if ansi {
        (
            "\x1b[1m",
            "\x1b[36m",
            "\x1b[32m",
            "\x1b[33m",
            "\x1b[31m",
            "\x1b[2m",
            "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let title = if state.title.is_empty() {
        "untitled swarm".to_string()
    } else {
        state.title.clone()
    };

    out.push_str(&format!(
        "{bold}{cyan}FAK NATIVE AGENT v1{reset} {dim}|{reset} {bold}SWARM MODE (SUPER-AGENT){reset} {dim}|{reset} {title}\n"
    ));
    out.push_str(&format!(
        "{dim}schema={} | workers: {} active, {} waiting, {} stalled, {} killed | board: {} posts ({}){reset}\n",
        state.schema,
        rollup.active_workers,
        rollup.waiting_workers,
        rollup.stalled_workers,
        rollup.killed_workers,
        rollup.hidden_board_posts,
        if show_board { "visible" } else { "hidden by default" }
    ));
    out.push_str(&format!("{dim}{}{reset}\n", "=".repeat(78)));

    let verdict_color = if rollup.stalled_workers > 0 {
        red
    } else if rollup.active_workers > 0 {
        yellow
    } else {
        green
    };

    out.push_str(&format!("{bold}THE 3 THINGS{reset}\n"));
    out.push_str(&format!(
        "  {bold}1. VERDICT:{reset}   {verdict_color}{}{reset}\n",
        rollup.verdict
    ));
    out.push_str(&format!("  {bold}2. FINDINGS:{reset}\n"));
    for finding in &rollup.findings {
        out.push_str(&format!("     - {}\n", finding));
    }
    out.push_str(&format!(
        "  {bold}3. NEXT MOVE:{reset} {}\n",
        rollup.next_move
    ));

    out.push_str(&format!("{dim}{}{reset}\n", "-".repeat(78)));
    out.push_str(&format!("{bold}ROSTER{reset}\n"));
    for m in &state.members {
        let role = if m.name == SWARM_COORDINATOR_NAME {
            "super-agent"
        } else {
            "worker"
        };
        let (icon, color) = match m.state {
            MemberState::Working => ("*", yellow),
            MemberState::Waiting => ("o", green),
            MemberState::Stopped => ("-", dim),
            MemberState::Killed => ("x", red),
        };
        let brief = if m.brief.is_empty() {
            "delegates & synthesizes 3-thing rollups".to_string()
        } else {
            m.brief.chars().take(46).collect()
        };
        out.push_str(&format!(
            "  {color}[{icon}]{reset} {:<12} {:<11} {:<8} {:<10} {}\n",
            m.name,
            role,
            m.workspace.as_str(),
            m.model,
            brief
        ));
    }

    if show_board {
        out.push_str(&format!("{dim}{}{reset}\n", "-".repeat(78)));
        out.push_str(&format!("{bold}RAW SHARED BOARD (DRILL-DOWN){reset}\n"));
        if state.board.is_empty() {
            out.push_str("  (empty)\n");
        } else {
            for post in &state.board {
                out.push_str(&format!(
                    "  #{} [{}] {}: {}\n",
                    post.seq,
                    post.kind.as_str(),
                    post.author,
                    post.body.replace('\n', " ")
                ));
            }
        }
    }

    out.push_str(&format!("{dim}{}{reset}\n", "=".repeat(78)));
    out.push_str(&format!(
        "{dim}Commands: <goal text> | :board | :inspect <worker> | :model <w> <m> | :kill <w> | :quit{reset}\n"
    ));
    out
}

pub fn run_interactive(agent: &Arc<SuperAgent>, ansi: bool) -> Result<(), String> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut show_board = false;

    loop {
        let snap = agent.snapshot();
        let rollup = agent.rollup();
        print!("{}", render_frame(&snap, &rollup, show_board, ansi));
        print!("swarm> ");
        stdout.flush().map_err(|e| e.to_string())?;

        let mut line = String::new();
        let bytes = stdin.lock().read_line(&mut line).map_err(|e| e.to_string())?;
        if bytes == 0 {
            break;
        }
        let cmd = line.trim();
        if cmd.is_empty() {
            continue;
        }
        if cmd == ":quit" || cmd == ":q" || cmd == "exit" {
            break;
        }
        if cmd == ":board" {
            show_board = !show_board;
            continue;
        }
        if let Some(rest) = cmd.strip_prefix(":inspect ") {
            let target = rest.trim();
            let snap = agent.snapshot();
            println!("--- worker inspect: {} ---", target);
            for post in snap.board.iter().filter(|p| p.author == target || p.mentions.iter().any(|m| m == target)) {
                println!("  #{} [{}] {}: {}", post.seq, post.kind.as_str(), post.author, post.body);
            }
            continue;
        }
        if let Some(rest) = cmd.strip_prefix(":kill ") {
            let target = rest.trim();
            match agent.kill_worker(target, true) {
                Ok(m) => println!("killed @{} ({})", m.name, m.state.as_str()),
                Err(e) => println!("error: {}", e),
            }
            continue;
        }
        if let Some(rest) = cmd.strip_prefix(":model ") {
            let parts: Vec<_> = rest.split_whitespace().collect();
            if parts.len() >= 2 {
                match agent.switch_model(parts[0], parts[1], "interactive switch") {
                    Ok(m) => println!("switched @{} -> {}", m.name, m.model),
                    Err(e) => println!("error: {}", e),
                }
            } else {
                println!("usage: :model <worker> <model>");
            }
            continue;
        }
        if let Err(e) = agent.submit_goal(cmd) {
            println!("error: {}", e);
        }
    }
    Ok(())
}
