use crate::json::JsonValue;
use crate::rollup::synthesize_rollup;
use crate::super_agent::{Backend, SuperAgent};
use crate::swarm::{PostKind, SwarmState, WorkspaceMode};
use crate::tui::render_frame;
use crate::web::{index_html, state_payload};
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalCheck {
    pub category: &'static str,
    pub name: &'static str,
    pub passed: bool,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalReport {
    pub backend: String,
    pub passed: usize,
    pub total: usize,
    pub overall_score: u64,
    pub eval_debt: usize,
    pub elapsed_ms: u64,
    pub checks: Vec<EvalCheck>,
}

impl EvalReport {
    pub fn all_passed(&self) -> bool {
        self.passed == self.total
    }

    pub fn to_json_value(&self) -> JsonValue {
        let cats = ["real_world", "ui_ux_when", "hygiene"];
        let cat_entries: Vec<(&str, JsonValue)> = cats
            .iter()
            .map(|cat| {
                let c_total = self.checks.iter().filter(|c| c.category == *cat).count() as u64;
                let c_passed = self
                    .checks
                    .iter()
                    .filter(|c| c.category == *cat && c.passed)
                    .count() as u64;
                (
                    *cat,
                    JsonValue::obj(vec![
                        ("passed", JsonValue::UInt(c_passed)),
                        ("total", JsonValue::UInt(c_total)),
                    ]),
                )
            })
            .collect();

        JsonValue::obj(vec![
            ("backend", JsonValue::Str(self.backend.clone())),
            ("passed", JsonValue::UInt(self.passed as u64)),
            ("total", JsonValue::UInt(self.total as u64)),
            ("overall_score", JsonValue::UInt(self.overall_score)),
            ("eval_debt", JsonValue::UInt(self.eval_debt as u64)),
            ("elapsed_ms", JsonValue::UInt(self.elapsed_ms)),
            ("categories", JsonValue::obj(cat_entries)),
            (
                "checks",
                JsonValue::Array(
                    self.checks
                        .iter()
                        .map(|c| {
                            JsonValue::obj(vec![
                                ("category", JsonValue::Str(c.category.to_string())),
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
    let report = run_eval_on_agent(&agent, &dir, start)?;
    let _ = fs::remove_dir_all(&dir);
    Ok(report)
}

pub fn run_eval_on_agent(
    agent: &SuperAgent,
    _dir: &std::path::Path,
    start: Instant,
) -> Result<EvalReport, String> {
    let backend_label = agent.backend_label();
    let html = index_html();
    let initial_state = state_payload(agent);

    let goal_text = "Audit KV prefix cache reuse and recommend one optimization";
    let rollup = agent.submit_goal(goal_text)?;
    let snap = agent.snapshot();
    let goals = agent.goals_snapshot();
    let tui_out = render_frame(&snap, &rollup, false, false);

    let mut checks = Vec::new();

    let workers_ok = rollup.mode == "swarm" && snap.members.len() >= 2;
    checks.push(EvalCheck {
        category: "real_world",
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
        category: "real_world",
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

    let synth_limit = agent.worker_synthesis_chars();
    let synth_ok = synth_limit >= 400;
    checks.push(EvalCheck {
        category: "real_world",
        name: "synthesis_preserves_detail",
        passed: synth_ok,
        detail: format!("worker_synthesis_chars={}", synth_limit),
    });

    let follow_up = "Implement the cache warming slice";
    let _ = agent.submit_goal(follow_up)?;
    let snap2 = agent.snapshot();
    let goals2 = agent.goals_snapshot();
    let has_prior_ctx = snap2.board.iter().any(|p| {
        p.kind == PostKind::Brief
            && p.body.contains(follow_up)
            && p.body.contains("Audit KV prefix cache reuse")
    });
    let continuity_ok = has_prior_ctx && goals2.goals.len() == 2;
    checks.push(EvalCheck {
        category: "real_world",
        name: "multi_turn_goal_continuity",
        passed: continuity_ok,
        detail: format!("has_prior_ctx={} goals={}", has_prior_ctx, goals2.goals.len()),
    });

    let mut err_state = SwarmState::new("err-eval", "fak-pro", 1_000);
    err_state
        .add_worker(
            "coordinator",
            "scout",
            "Check health",
            None,
            WorkspaceMode::Inherit,
            None,
            1_001,
        )
        .map_err(|e| e.to_string())?;
    err_state
        .post("scout", "@coordinator router error: connection refused", 1_002)
        .map_err(|e| e.to_string())?;
    let err_rollup = synthesize_rollup(&err_state, 1_003, 60);
    let honest_err_ok = err_rollup.goal_status == "needs_attention"
        && err_rollup.verdict == "Couldn't run"
        && !err_rollup.next_move.is_empty();
    checks.push(EvalCheck {
        category: "real_world",
        name: "honest_failure_no_false_green",
        passed: honest_err_ok,
        detail: format!(
            "goal_status={} verdict={:?}",
            err_rollup.goal_status, err_rollup.verdict
        ),
    });

    let init_verdict = initial_state
        .get("rollup")
        .and_then(|r| r.get("verdict"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let init_findings_empty = initial_state
        .get("rollup")
        .and_then(|r| r.get("findings"))
        .and_then(|f| f.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(false);
    let init_active = initial_state
        .get("progress")
        .and_then(|p| p.get("active"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let idle_ok = init_verdict == "Ready"
        && init_findings_empty
        && !init_active
        && html.contains("id=\"goalHeader\" class=\"goal-head hidden\"")
        && html.contains("id=\"loaderTrack\" class=\"loader-track hidden\"")
        && html.contains("id=\"findings\" class=\"findings hidden\"")
        && html.contains("id=\"morePane\" class=\"card hidden\"");
    checks.push(EvalCheck {
        category: "ui_ux_when",
        name: "when_idle_calm_ready",
        passed: idle_ok,
        detail: format!("verdict={:?} active={}", init_verdict, init_active),
    });

    let running_ok = html.contains("done_workers")
        && html.contains("total_workers")
        && html.contains("Fetching")
        && html.contains("Summarizing")
        && html.contains("Working")
        && html.contains("stopRun")
        && html.contains("Escape");
    checks.push(EvalCheck {
        category: "ui_ux_when",
        name: "when_running_determinate_progress",
        passed: running_ok,
        detail: "determinate worker progress + phase text + Stop/Esc".to_string(),
    });

    let no_router_err = !rollup.findings.iter().any(|f| f.contains("router error:"));
    let no_jargon = rollup.findings.iter().all(|f| {
        !f.starts_with("scout:")
            && !f.starts_with("builder:")
            && !f.starts_with("verifier:")
            && !f.contains(" tok, ")
    });
    let tui_ok = tui_out.contains("DONE")
        && tui_out.contains("READY")
        && !tui_out.contains("WAITING")
        && !tui_out.contains("converged")
        && !tui_out.contains("RAW MESSAGES");
    let done_clean_ok = !rollup.verdict.starts_with("Couldn't")
        && rollup.goal_status == "achieved"
        && (1..=3).contains(&rollup.findings.len())
        && rollup.findings.iter().all(|f| f.chars().count() <= 160)
        && no_router_err
        && no_jargon
        && tui_ok;
    checks.push(EvalCheck {
        category: "ui_ux_when",
        name: "when_done_clean_3_things_no_jargon",
        passed: done_clean_ok,
        detail: format!(
            "findings={} no_jargon={} tui_ok={}",
            rollup.findings.len(),
            no_jargon,
            tui_ok
        ),
    });

    let has_provenance = rollup
        .to_json_value()
        .get("provenance")
        .and_then(|p| p.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    let drilldown_ok = has_provenance
        && html.contains("whyBtn")
        && html.contains("id=\"whyPane\" class=\"hidden\"");
    checks.push(EvalCheck {
        category: "ui_ux_when",
        name: "when_done_lazy_provenance_drilldown",
        passed: drilldown_ok,
        detail: format!("has_provenance={} why_drawer={}", has_provenance, html.contains("whyBtn")),
    });

    let retry_ok = html.contains("retryBtn")
        && html.contains("retryGoal")
        && html.contains("lastSubmittedGoal");
    checks.push(EvalCheck {
        category: "ui_ux_when",
        name: "when_error_one_click_retry",
        passed: retry_ok,
        detail: "1-click retryBtn + input restore on stopRun".to_string(),
    });

    let reset_snap = agent.reset_swarm()?;
    let reset_rollup = agent.rollup();
    let reset_ok = reset_snap.members.len() == 1
        && reset_snap.board.is_empty()
        && reset_rollup.verdict == "Ready"
        && reset_rollup.findings.is_empty();
    checks.push(EvalCheck {
        category: "ui_ux_when",
        name: "reset_clean",
        passed: reset_ok,
        detail: format!(
            "members={} board={} verdict={:?}",
            reset_snap.members.len(),
            reset_snap.board.len(),
            reset_rollup.verdict
        ),
    });

    let xss_ok = html.contains("function escapeHtml")
        && !html.contains("${m.brief ||")
        && !html.contains("${p.body}");
    checks.push(EvalCheck {
        category: "hygiene",
        name: "web_html_xss_escaped",
        passed: xss_ok,
        detail: "escapeHtml applied to worker briefs and board posts".to_string(),
    });

    let utf8_goal = "Audit — 🚀 multibyte prefix cache handling in 日本語";
    let utf8_rollup = agent.submit_goal(utf8_goal)?;
    let utf8_tui = render_frame(&agent.snapshot(), &utf8_rollup, false, false);
    let utf8_ok = utf8_rollup.goal == utf8_goal
        && utf8_tui.contains("PINNED GOAL")
        && utf8_rollup.findings.iter().all(|f| f.chars().count() <= 160);
    checks.push(EvalCheck {
        category: "hygiene",
        name: "rune_safe_truncation",
        passed: utf8_ok,
        detail: "multibyte UTF-8 goal + TUI render safe".to_string(),
    });

    let _ = agent.reset_swarm()?;
    let h1 = agent.submit_goal("Compare two KV eviction policies")?;
    let h2 = agent.submit_goal("Fix stale cache invalidation on reset")?;
    let holdout_ok = h1.goal_status == "achieved"
        && h2.goal_status == "achieved"
        && (1..=3).contains(&h1.findings.len())
        && (1..=3).contains(&h2.findings.len());
    checks.push(EvalCheck {
        category: "hygiene",
        name: "holdout_parity_clean",
        passed: holdout_ok,
        detail: format!("h1={} h2={}", h1.goal_status, h2.goal_status),
    });

    let passed = checks.iter().filter(|c| c.passed).count();
    let total = checks.len();
    let overall_score = ((passed * 100) / total.max(1)) as u64;
    let eval_debt = total.saturating_sub(passed);
    Ok(EvalReport {
        backend: backend_label,
        passed,
        total,
        overall_score,
        eval_debt,
        elapsed_ms: start.elapsed().as_millis() as u64,
        checks,
    })
}
