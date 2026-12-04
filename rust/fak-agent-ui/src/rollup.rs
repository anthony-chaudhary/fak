use crate::json::JsonValue;
use crate::swarm::{MemberState, PostKind, SwarmState, SWARM_COORDINATOR_NAME};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollupReport {
    pub mode: String,
    pub swarm_always_on: bool,
    pub interaction_mode: String,
    pub goal: String,
    pub goal_status: String,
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
            ("swarm_always_on", JsonValue::Bool(self.swarm_always_on)),
            ("interaction_mode", JsonValue::Str(self.interaction_mode.clone())),
            ("goal", JsonValue::Str(self.goal.clone())),
            ("goal_status", JsonValue::Str(self.goal_status.clone())),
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

    let mut worker_msgs: Vec<(&str, String)> = Vec::new();
    for post in state.board.iter().rev() {
        if post.kind != PostKind::Message || post.author == SWARM_COORDINATOR_NAME {
            continue;
        }
        let one_line = clean_one_line(&post.body);
        let cleaned = strip_coordinator_mention(&one_line).to_string();
        if !worker_msgs.iter().any(|(a, _)| *a == post.author.as_str()) {
            worker_msgs.push((post.author.as_str(), cleaned));
        }
    }

    let all_errors = !worker_msgs.is_empty()
        && worker_msgs
            .iter()
            .all(|(_, msg)| is_error_receipt(msg));

    let verdict = if workers.is_empty() {
        "Ready".to_string()
    } else if all_errors {
        "Couldn't run".to_string()
    } else if stalled_workers > 0 {
        format!("Needs attention ({} stalled)", stalled_workers)
    } else if active_workers > 0 {
        format!("Running ({}/{} active)", active_workers, workers.len())
    } else {
        format!("Done ({}/{} finished)", waiting_workers, workers.len())
    };

    let mut findings = Vec::new();
    if all_errors {
        if let Some((_, first_err)) = worker_msgs.first() {
            findings.push(truncate_bullet(strip_error_prefix(first_err)));
        }
    } else {
        for alert in &stalls {
            if findings.len() >= 3 {
                break;
            }
            findings.push(truncate_bullet(&format!(
                "{} stalled: {}",
                alert.member, alert.reason
            )));
        }

        for (author, cleaned) in &worker_msgs {
            if findings.len() >= 3 {
                break;
            }
            let bullet = truncate_bullet(&format!("{}: {}", author, cleaned));
            let dup_body = findings
                .iter()
                .any(|existing| existing == &bullet || existing.ends_with(cleaned));
            if !dup_body {
                findings.push(bullet);
            }
        }
    }

    let next_move = if workers.is_empty() {
        String::new()
    } else if all_errors {
        "Check backend under More, then retry.".to_string()
    } else if let Some(first_stall) = stalls.first() {
        format!("Inspect or stop {} before continuing.", first_stall.member)
    } else {
        String::new()
    };

    let goal_status = if workers.is_empty() {
        "ready".to_string()
    } else if all_errors || stalled_workers > 0 {
        "needs_attention".to_string()
    } else if active_workers > 0 {
        "active".to_string()
    } else {
        "achieved".to_string()
    };

    RollupReport {
        mode: "swarm".to_string(),
        swarm_always_on: true,
        interaction_mode: "goal".to_string(),
        goal: state.title.clone(),
        goal_status,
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

fn is_error_receipt(msg: &str) -> bool {
    msg.starts_with("router error:")
        || msg.starts_with("exec ")
        || msg.starts_with("exited ")
}

fn strip_error_prefix(msg: &str) -> &str {
    msg.strip_prefix("router error:")
        .map(str::trim)
        .unwrap_or(msg)
}

fn strip_coordinator_mention(s: &str) -> &str {
    s.strip_prefix("@coordinator ").unwrap_or(s)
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
        assert!(report.swarm_always_on);
        assert_eq!(report.interaction_mode, "goal");
        assert_eq!(report.goal_status, "needs_attention");
        assert!(report.verdict.starts_with("Needs attention"));
        assert!(report.findings.len() <= 3);
        assert!(report.findings[0].contains("builder stalled"));
        assert!(report.next_move.contains("builder"));
    }

    #[test]
    fn rollup_collapses_all_error_receipts_into_single_cause() {
        let mut s = SwarmState::new("err", "fak-pro", 1_000);
        s.add_worker("coordinator", "scout", "Map", None, WorkspaceMode::Inherit, None, 1_001)
            .unwrap();
        s.add_worker("coordinator", "builder", "Build", None, WorkspaceMode::Share, None, 1_001)
            .unwrap();
        s.post("scout", "@coordinator router error: connect 127.0.0.1:18101: refused", 1_002)
            .unwrap();
        s.post("builder", "@coordinator router error: connect 127.0.0.1:18101: refused", 1_002)
            .unwrap();
        let report = synthesize_rollup(&s, 1_010, 60);
        assert_eq!(report.verdict, "Couldn't run");
        assert_eq!(report.findings.len(), 1);
        assert!(!report.findings[0].contains("router error:"));
        assert!(!report.next_move.is_empty());
    }
}
