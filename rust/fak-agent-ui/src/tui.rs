use crate::rollup::RollupReport;
use crate::super_agent::SuperAgent;
use crate::swarm::{MemberState, PostKind, SwarmMember, SwarmState, SWARM_COORDINATOR_NAME};
use std::io::{self, BufRead, Write};
use std::sync::Arc;

pub fn human_status_label(member: &SwarmMember, state: &SwarmState) -> &'static str {
    match member.state {
        MemberState::Working => "RUNNING",
        MemberState::Stopped => "PAUSED",
        MemberState::Killed => "STOPPED",
        MemberState::Waiting => {
            if member.name == SWARM_COORDINATOR_NAME {
                "READY"
            } else if state
                .board
                .iter()
                .any(|p| p.kind == PostKind::Message && p.author == member.name)
            {
                "DONE"
            } else {
                "IDLE"
            }
        }
    }
}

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
        "ready for a goal".to_string()
    } else {
        state.title.clone()
    };

    out.push_str(&format!(
        "{bold}{cyan}fak{reset} {dim}|{reset} {bold}Swarm (always on){reset} {dim}|{reset} Goal: {title}\n"
    ));
    out.push_str(&format!("{dim}{}{reset}\n", "=".repeat(78)));
    if !rollup.goal.is_empty() {
        out.push_str(&format!(
            "{bold}PINNED GOAL{reset} [{}]: {}\n",
            rollup.goal_status, rollup.goal
        ));
    }

    let verdict_color = if rollup.stalled_workers > 0 {
        red
    } else if rollup.active_workers > 0 {
        yellow
    } else {
        green
    };

    out.push_str(&format!("{bold}THE 3 THINGS{reset}\n"));
    out.push_str(&format!(
        "  {bold}1. Status:{reset}    {verdict_color}{}{reset}\n",
        rollup.verdict
    ));
    out.push_str(&format!("  {bold}2. Takeaways:{reset}\n"));
    for finding in &rollup.findings {
        out.push_str(&format!("     - {}\n", finding));
    }
    out.push_str(&format!(
        "  {bold}3. Next:{reset}      {}\n",
        rollup.next_move
    ));

    out.push_str(&format!("{dim}{}{reset}\n", "-".repeat(78)));
    out.push_str(&format!("{bold}AGENTS{reset}\n"));
    for m in &state.members {
        let label = human_status_label(m, state);
        let color = match m.state {
            MemberState::Working => yellow,
            MemberState::Waiting => green,
            MemberState::Stopped => dim,
            MemberState::Killed => red,
        };
        let brief = if m.brief.is_empty() {
            "coordinator".to_string()
        } else {
            m.brief.chars().take(46).collect()
        };
        out.push_str(&format!(
            "  {color}[{:<7}]{reset} {:<12} {:<10} {}\n",
            label, m.name, m.model, brief
        ));
    }

    if show_board {
        out.push_str(&format!("{dim}{}{reset}\n", "-".repeat(78)));
        out.push_str(&format!("{bold}RAW MESSAGES{reset}\n"));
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
        "{dim}Commands: <goal text> | :goals | :new | :board | :inspect <w> | :kill <w> | :quit{reset}\n"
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
        print!("goal> ");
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
        if cmd == ":new" || cmd == ":reset" {
            match agent.reset_swarm() {
                Ok(_) => println!("started new swarm"),
                Err(e) => println!("error: {}", e),
            }
            continue;
        }
        if cmd == ":goals" {
            let ledger = agent.goals_snapshot();
            if ledger.goals.is_empty() {
                println!("no goals recorded yet");
            } else {
                for g in &ledger.goals {
                    println!("  [{}] {}: {}", g.status.as_str(), g.id, g.objective);
                }
            }
            continue;
        }
        if cmd == ":board" {
            show_board = !show_board;
            continue;
        }
        if let Some(rest) = cmd.strip_prefix(":inspect ") {
            let target = rest.trim();
            let snap = agent.snapshot();
            println!("--- {} ---", target);
            for post in snap.board.iter().filter(|p| p.author == target || p.mentions.iter().any(|m| m == target)) {
                println!("  #{} [{}] {}: {}", post.seq, post.kind.as_str(), post.author, post.body);
            }
            continue;
        }
        if let Some(rest) = cmd.strip_prefix(":kill ") {
            let target = rest.trim();
            match agent.kill_worker(target, true) {
                Ok(m) => println!("stopped {}", m.name),
                Err(e) => println!("error: {}", e),
            }
            continue;
        }
        if let Some(rest) = cmd.strip_prefix(":model ") {
            let parts: Vec<_> = rest.split_whitespace().collect();
            if parts.len() >= 2 {
                match agent.switch_model(parts[0], parts[1], "interactive switch") {
                    Ok(m) => println!("switched {} -> {}", m.name, m.model),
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
