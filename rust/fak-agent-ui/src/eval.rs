use crate::json::JsonValue;
use crate::super_agent::{Backend, SuperAgent};
use crate::tui::render_frame;
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalCheck {
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalReport {
    pub backend: String,
    pub passed: usize,
    pub total: usize,
    pub elapsed_ms: u64,
    pub checks: Vec<EvalCheck>,
}

impl EvalReport {
    pub fn all_passed(&self) -> bool {
        self.passed == self.total
    }

    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("backend", JsonValue::Str(self.backend.clone())),
            ("passed", JsonValue::UInt(self.passed as u64)),
            ("total", JsonValue::UInt(self.total as u64)),
            ("elapsed_ms", JsonValue::UInt(self.elapsed_ms)),
            (
                "checks",
                JsonValue::Array(
                    self.checks
                        .iter()
                        .map(|c| {
                            JsonValue::obj(vec![
                                ("name", JsonValue::Str(c.name.to_string())),
                                ("passed", JsonValue::Bool(c.passed)),
                                ("detail", JsonValue::Str(c.detail.clone())),
                            ])
                        })
                        .collect(),
                ),
            ),
        ])
    }
}

pub fn run_eval(backend: Backend, model: &str) -> Result<EvalReport, String> {
    let dir = env::temp_dir().join(format!("fak-agent-ui-eval-{}", process::id()));
    let _ = fs::remove_dir_all(&dir);
    let start = Instant::now();
    let agent = SuperAgent::new(dir.clone(), model, backend, 120)?;
    let backend_label = agent.backend_label();
    let goal_text = "Audit KV prefix cache reuse and recommend one optimization";
    let rollup = agent.submit_goal(goal_text)?;
    let snap = agent.snapshot();
    let goals = agent.goals_snapshot();
    let tui_out = render_frame(&snap, &rollup, false, false);

    let mut checks = Vec::new();

    let workers_ok = rollup.mode == "swarm" && snap.members.len() >= 2;
    checks.push(EvalCheck {
        name: "swarm_default",
        passed: workers_ok,
        detail: format!("mode={} members={}", rollup.mode, snap.members.len()),
    });

    let goal_default_ok = rollup.swarm_always_on
        && rollup.interaction_mode == "goal"
        && rollup.goal == goal_text
        && rollup.goal_status == "achieved"
        && goals.goals.len() == 1
        && goals.goals[0].objective == goal_text;
    checks.push(EvalCheck {
        name: "goal_default_and_swarm_always_on",
        passed: goal_default_ok,
        detail: format!(
            "swarm_always_on={} interaction_mode={} goal_status={} goals={}",
            rollup.swarm_always_on,
            rollup.interaction_mode,
            rollup.goal_status,
            goals.goals.len()
        ),
    });

    let no_router_err = !rollup.findings.iter().any(|f| f.contains("router error:"));
    let rollup_ok = (1..=3).contains(&rollup.findings.len())
        && rollup.findings.iter().all(|f| f.chars().count() <= 160)
        && !rollup.verdict.trim().is_empty()
        && no_router_err;
    checks.push(EvalCheck {
        name: "rollup_3_things",
        passed: rollup_ok,
        detail: format!(
            "findings={} verdict={:?}",
            rollup.findings.len(),
            rollup.verdict
        ),
    });

    let ux_ok = tui_out.contains("DONE")
        && tui_out.contains("READY")
        && !tui_out.contains("WAITING")
        && !tui_out.contains("converged")
        && !tui_out.contains("RAW MESSAGES");
    checks.push(EvalCheck {
        name: "ux_labels_and_clean_board",
        passed: ux_ok,
        detail: "DONE/READY labels rendered, WAITING/converged absent, raw messages hidden".to_string(),
    });

    let reset_snap = agent.reset_swarm()?;
    let reset_rollup = agent.rollup();
    let reset_ok = reset_snap.members.len() == 1
        && reset_snap.board.is_empty()
        && reset_rollup.verdict == "Ready"
        && reset_rollup.findings.is_empty();
    checks.push(EvalCheck {
        name: "reset_clean",
        passed: reset_ok,
        detail: format!(
            "members={} board={} verdict={:?}",
            reset_snap.members.len(),
            reset_snap.board.len(),
            reset_rollup.verdict
        ),
    });

    let _ = fs::remove_dir_all(&dir);
    let passed = checks.iter().filter(|c| c.passed).count();
    let total = checks.len();
    Ok(EvalReport {
        backend: backend_label,
        passed,
        total,
        elapsed_ms: start.elapsed().as_millis() as u64,
        checks,
    })
}
