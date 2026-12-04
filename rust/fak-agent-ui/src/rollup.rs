use crate::json::JsonValue;
use crate::swarm::{MemberState, PostKind, SwarmState, SWARM_COORDINATOR_NAME};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollupReport {
    pub mode: String,
    pub verdict: String,
    pub findings: Vec<String>,
    pub next_move: String,
    pub active_workers: usize,
    pub waiting_workers: usize,
    pub stalled_workers: usize,
    pub killed_workers: usize,
    pub hidden_board_posts: usize,
}

impl RollupReport {
    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("mode", JsonValue::Str(self.mode.clone())),
            ("verdict", JsonValue::Str(self.verdict.clone())),
            (
                "findings",
                JsonValue::Array(self.findings.iter().cloned().map(JsonValue::Str).collect()),
            ),
            ("next_move", JsonValue::Str(self.next_move.clone())),
            ("active_workers", JsonValue::UInt(self.active_workers as u64)),
            ("waiting_workers", JsonValue::UInt(self.waiting_workers as u64)),
            ("stalled_workers", JsonValue::UInt(self.stalled_workers as u64)),
            ("killed_workers", JsonValue::UInt(self.killed_workers as u64)),
            (
                "hidden_board_posts",
                JsonValue::UInt(self.hidden_board_posts as u64),
            ),
        ])
    }
}

pub fn synthesize_rollup(state: &SwarmState, now_secs: u64, stall_threshold_secs: u64) -> RollupReport {
    let workers: Vec<_> = state
        .members
        .iter()
        .filter(|m| m.name != SWARM_COORDINATOR_NAME)
        .collect();

    let active_workers = workers
        .iter()
        .filter(|m| m.state == MemberState::Working)
        .count();
    let waiting_workers = workers
        .iter()
        .filter(|m| m.state == MemberState::Waiting)
        .count();
    let killed_workers = workers
        .iter()
        .filter(|m| m.state == MemberState::Killed)
        .count();

    let stalls = state.detect_stalls(now_secs, stall_threshold_secs);
    let stalled_workers = stalls.len();

    let verdict = if workers.is_empty() {
        "READY · swarm idle (enter a goal to delegate)".to_string()
    } else if stalled_workers > 0 {
        format!(
            "STALLED · {}/{} workers stuck (>{}s idle)",
            stalled_workers,
            workers.len(),
            stall_threshold_secs
        )
    } else if active_workers > 0 {
        format!(
            "WORKING · {}/{} workers active",
            active_workers,
            workers.len()
        )
    } else {
        format!(
            "DONE · {}/{} workers converged",
            waiting_workers,
            workers.len()
        )
    };

    let mut findings = Vec::new();
    for alert in &stalls {
        if findings.len() >= 3 {
            break;
        }
        findings.push(truncate_bullet(&format!(
            "@{} stalled: {}",
            alert.member, alert.reason
        )));
    }

    for post in state.board.iter().rev() {
        if findings.len() >= 3 {
            break;
        }
        if post.kind != PostKind::Message || post.author == SWARM_COORDINATOR_NAME {
            continue;
        }
        let line = format!("{}: {}", post.author, clean_one_line(&post.body));
        let bullet = truncate_bullet(&line);
        if !findings.iter().any(|existing| existing == &bullet) {
            findings.push(bullet);
        }
    }

    if findings.is_empty() {
        if workers.is_empty() {
            findings.push("Super-agent coordinator armed; no worker slices dispatched yet.".to_string());
        } else {
            findings.push(format!(
                "Dispatched {} worker(s); awaiting board receipts.",
                workers.len()
            ));
        }
    }

    let next_move = if workers.is_empty() {
        "Submit a goal to spawn scout/builder/verifier workers.".to_string()
    } else if let Some(first_stall) = stalls.first() {
        format!(
            "Unstick @{} (`:inspect {}` or `:kill {}`) before continuing.",
            first_stall.member, first_stall.member, first_stall.member
        )
    } else if active_workers > 0 {
        "Let active workers finish; press Enter or refresh for rollup.".to_string()
    } else {
        "Review findings, enter next goal, or `:board` to inspect raw posts.".to_string()
    };

    RollupReport {
        mode: "swarm".to_string(),
        verdict,
        findings,
        next_move,
        active_workers,
        waiting_workers,
        stalled_workers,
        killed_workers,
        hidden_board_posts: state.board.len(),
    }
}

fn clean_one_line(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_bullet(s: &str) -> String {
    const MAX: usize = 160;
    if s.chars().count() <= MAX {
        return s.to_string();
    }
    let mut out: String = s.chars().take(MAX - 3).collect();
    out.push_str("...");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swarm::WorkspaceMode;

    #[test]
    fn rollup_caps_to_three_findings_and_surfaces_stalls() {
        let mut s = SwarmState::new("demo", "fak-pro", 1_000);
        s.add_worker("coordinator", "scout", "Map files", None, WorkspaceMode::Inherit, None, 1_001)
            .unwrap();
        s.add_worker("coordinator", "builder", "Edit code", None, WorkspaceMode::Share, None, 1_001)
            .unwrap();
        s.set_state("builder", MemberState::Working, 1_002).unwrap();
        s.post("scout", "@coordinator mapped 4 files cleanly", 1_010)
            .unwrap();
        let report = synthesize_rollup(&s, 1_200, 60);
        assert_eq!(report.mode, "swarm");
        assert!(report.verdict.starts_with("STALLED"));
        assert!(report.findings.len() <= 3);
        assert!(report.findings[0].contains("@builder stalled"));
        assert!(report.next_move.contains("@builder"));
    }
}
