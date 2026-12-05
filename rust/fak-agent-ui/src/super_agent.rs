use crate::goals::{GoalLedger, GoalStatus};
use crate::json::JsonValue;
use crate::policy::AgentUiPolicy;
use crate::rollup::{synthesize_rollup, synthesize_rollup_with_policy, RollupReport};
use crate::router::{self, RouterConfig};
use crate::swarm::{
    now_unix_secs, MemberState, SwarmMember, SwarmState, WorkspaceMode, SWARM_COORDINATOR_NAME,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Backend {
    LocalSim,
    FakCli { binary: String, model: String },
    RouterHttp(RouterConfig),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunProgress {
    pub active: bool,
    pub phase: String,
    pub done_workers: usize,
    pub total_workers: usize,
    pub elapsed_ms: u64,
}

impl RunProgress {
    pub fn idle() -> Self {
        Self {
            active: false,
            phase: "idle".to_string(),
            done_workers: 0,
            total_workers: 0,
            elapsed_ms: 0,
        }
    }

    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("active", JsonValue::Bool(self.active)),
            ("phase", JsonValue::Str(self.phase.clone())),
            ("done_workers", JsonValue::UInt(self.done_workers as u64)),
            ("total_workers", JsonValue::UInt(self.total_workers as u64)),
            ("elapsed_ms", JsonValue::UInt(self.elapsed_ms)),
        ])
    }
}

struct ProgressState {
    info: RunProgress,
    started: Option<Instant>,
}

struct ProgressResetGuard {
    progress: Arc<Mutex<ProgressState>>,
}

impl Drop for ProgressResetGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = self.progress.lock() {
            g.info = RunProgress::idle();
            g.started = None;
        }
    }
}

pub struct SuperAgent {
    state: Arc<Mutex<SwarmState>>,
    goals: Arc<Mutex<GoalLedger>>,
    last_rollup: Mutex<Option<RollupReport>>,
    progress: Arc<Mutex<ProgressState>>,
    cancelled: Arc<AtomicBool>,
    swarm_dir: PathBuf,
    backend: Backend,
    stall_threshold_secs: u64,
    policy: AgentUiPolicy,
}

#[derive(Debug, Clone)]
struct WorkerSpec {
    name: String,
    role_prompt: &'static str,
    workspace: WorkspaceMode,
    brief: String,
    sim_receipt: String,
}

impl SuperAgent {
    pub fn new(
        swarm_dir: PathBuf,
        default_model: &str,
        backend: Backend,
        stall_threshold_secs: u64,
    ) -> Result<Self, String> {
        let policy = AgentUiPolicy::load_or_default(&swarm_dir);
        Self::with_policy(swarm_dir, default_model, backend, stall_threshold_secs, policy)
    }

    pub fn with_policy(
        swarm_dir: PathBuf,
        default_model: &str,
        backend: Backend,
        stall_threshold_secs: u64,
        policy: AgentUiPolicy,
    ) -> Result<Self, String> {
        let now = now_unix_secs();
        let state = SwarmState::load_or_init(&swarm_dir, default_model, now)?;
        let goals = GoalLedger::load_or_init(&swarm_dir)?;
        Ok(Self {
            state: Arc::new(Mutex::new(state)),
            goals: Arc::new(Mutex::new(goals)),
            last_rollup: Mutex::new(None),
            progress: Arc::new(Mutex::new(ProgressState {
                info: RunProgress::idle(),
                started: None,
            })),
            cancelled: Arc::new(AtomicBool::new(false)),
            swarm_dir,
            backend,
            stall_threshold_secs,
            policy,
        })
    }

    pub fn is_swarm_always_on(&self) -> bool {
        true
    }

    pub fn interaction_mode(&self) -> &'static str {
        "goal"
    }

    pub fn worker_synthesis_chars(&self) -> usize {
        self.policy.worker_synthesis_chars
    }

    pub fn policy(&self) -> &AgentUiPolicy {
        &self.policy
    }

    pub fn swarm_dir(&self) -> &std::path::Path {
        &self.swarm_dir
    }

    pub fn goals_snapshot(&self) -> GoalLedger {
        self.goals.lock().expect("goals lock").clone()
    }

    pub fn progress(&self) -> RunProgress {
        let g = self.progress.lock().expect("progress lock");
        let mut info = g.info.clone();
        if let Some(started) = g.started {
            info.elapsed_ms = started.elapsed().as_millis() as u64;
        }
        info
    }

    pub fn backend_label(&self) -> String {
        match &self.backend {
            Backend::LocalSim => "local-sim".to_string(),
            Backend::FakCli { binary, model } => format!("fak-cli: {} ({})", binary, model),
            Backend::RouterHttp(cfg) => format!("router: {} @ {}", cfg.model, cfg.base_url),
        }
    }

    pub fn snapshot(&self) -> SwarmState {
        self.state.lock().expect("swarm lock").clone()
    }

    pub fn rollup(&self) -> RollupReport {
        if let Some(cached) = self.last_rollup.lock().expect("rollup lock").clone() {
            return cached;
        }
        let guard = self.state.lock().expect("swarm lock");
        synthesize_rollup_with_policy(&guard, now_unix_secs(), self.stall_threshold_secs, &self.policy)
    }

    pub fn reset_swarm(&self) -> Result<SwarmState, String> {
        let mut guard = self.state.lock().expect("swarm lock");
        let now = now_unix_secs();
        if guard.members.len() > 1 || !guard.board.is_empty() {
            let history_dir = self.swarm_dir.join("history");
            let _ = fs::create_dir_all(&history_dir);
            let archive_path = history_dir.join(format!("swarm-{}.json", now));
            let _ = fs::write(&archive_path, guard.to_json_value().to_pretty_string());
        }
        let fresh = SwarmState::new(&guard.id, &guard.default_model, now);
        *guard = fresh.clone();
        guard.save_to_dir(&self.swarm_dir)?;
        {
            let mut goals_guard = self.goals.lock().expect("goals lock");
            if !goals_guard.goals.is_empty() {
                let history_dir = self.swarm_dir.join("history");
                let _ = fs::create_dir_all(&history_dir);
                let archive_path = history_dir.join(format!("goals-{}.json", now));
                let _ = fs::write(&archive_path, goals_guard.to_json_value().to_pretty_string());
            }
            *goals_guard = GoalLedger::new();
            goals_guard.save_to_dir(&self.swarm_dir)?;
        }
        *self.last_rollup.lock().expect("rollup lock") = None;
        Ok(fresh)
    }

    pub fn cancel_run(&self) -> Result<RollupReport, String> {
        self.cancelled.store(true, Ordering::SeqCst);
        let now = now_unix_secs();
        let active_goal_obj = {
            let mut goals_guard = self.goals.lock().expect("goals lock");
            let obj = goals_guard
                .latest_goal()
                .map(|g| g.objective.clone())
                .unwrap_or_default();
            if goals_guard
                .complete_active(GoalStatus::Stopped, "Stopped by operator", None, now)
                .is_some()
            {
                let _ = goals_guard.save_to_dir(&self.swarm_dir);
            }
            obj
        };
        let report = {
            let mut guard = self.state.lock().expect("swarm lock");
            let mut changed = false;
            for m in &mut guard.members {
                if m.state == MemberState::Working {
                    m.state = MemberState::Waiting;
                    changed = true;
                }
            }
            if changed {
                let _ = guard.save_to_dir(&self.swarm_dir);
            }
            let base = synthesize_rollup(&guard, now, self.stall_threshold_secs);
            let goal_text = if active_goal_obj.is_empty() {
                base.goal
            } else {
                active_goal_obj
            };
            RollupReport {
                mode: "swarm".to_string(),
                swarm_always_on: true,
                interaction_mode: "goal".to_string(),
                goal: goal_text,
                goal_status: "stopped".to_string(),
                verdict: "Stopped".to_string(),
                findings: Vec::new(),
                provenance: Vec::new(),
                next_move: String::new(),
                active_workers: 0,
                waiting_workers: base.waiting_workers,
                stalled_workers: 0,
                killed_workers: base.killed_workers,
                hidden_board_posts: base.hidden_board_posts,
            }
        };
        if let Ok(mut g) = self.progress.lock() {
            g.info = RunProgress::idle();
            g.started = None;
        }
        *self.last_rollup.lock().expect("rollup lock") = Some(report.clone());
        Ok(report)
    }

    pub fn submit_goal(&self, goal: &str) -> Result<RollupReport, String> {
        let trimmed = goal.trim();
        if trimmed.is_empty() {
            return Err("goal cannot be empty".to_string());
        }

        self.cancelled.store(false, Ordering::SeqCst);
        {
            let mut g = self.progress.lock().expect("progress lock");
            g.info = RunProgress {
                active: true,
                phase: "starting".to_string(),
                done_workers: 0,
                total_workers: 3,
                elapsed_ms: 0,
            };
            g.started = Some(Instant::now());
        }
        let _guard = ProgressResetGuard {
            progress: Arc::clone(&self.progress),
        };

        let urls = extract_urls(trimmed);
        if !urls.is_empty() {
            if let Ok(mut g) = self.progress.lock() {
                g.info.phase = "fetching".to_string();
            }
        }
        let url_context = prefetch_urls(trimmed);
        if self.cancelled.load(Ordering::SeqCst) {
            return self.cancel_run();
        }
        let prior_context = if self.policy.include_prior_goal_context {
            let goals_guard = self.goals.lock().expect("goals lock");
            let prior: Vec<String> = goals_guard
                .goals
                .iter()
                .rev()
                .filter(|g| g.status == GoalStatus::Achieved)
                .take(2)
                .map(|g| format!("{} ({})", truncate_goal(&g.objective, 100), g.outcome))
                .collect();
            if prior.is_empty() {
                String::new()
            } else {
                format!("Prior achieved context: {}", prior.join(" | "))
            }
        } else {
            String::new()
        };
        let mut effective_goal = trimmed.to_string();
        if !prior_context.is_empty() {
            effective_goal.push_str("\n\n");
            effective_goal.push_str(&prior_context);
        }
        if !url_context.is_empty() {
            effective_goal.push_str("\n\nFetched URL context:\n");
            effective_goal.push_str(&url_context);
        }
        let specs = plan_workers(&effective_goal, trimmed, &self.snapshot());
        let witness_hint = format!(
            "swarm({})",
            specs
                .iter()
                .map(|s| s.name.as_str())
                .collect::<Vec<_>>()
                .join(",")
        );
        {
            let now = now_unix_secs();
            let mut goals_guard = self.goals.lock().expect("goals lock");
            goals_guard.pin_goal(trimmed, &witness_hint, specs.len(), now)?;
            goals_guard.save_to_dir(&self.swarm_dir)?;
        }
        {
            let mut guard = self.state.lock().expect("swarm lock");
            let now = now_unix_secs();
            guard.set_title(SWARM_COORDINATOR_NAME, trimmed, now)?;
            for spec in &specs {
                guard.add_worker(
                    SWARM_COORDINATOR_NAME,
                    &spec.name,
                    &spec.brief,
                    None,
                    spec.workspace,
                    None,
                    now,
                )?;
                guard.set_state(&spec.name, MemberState::Working, now)?;
            }
            guard.save_to_dir(&self.swarm_dir)?;
        }

        if let Ok(mut g) = self.progress.lock() {
            g.info.phase = "workers".to_string();
            g.info.total_workers = specs.len();
        }

        let synth_chars = self.policy.worker_synthesis_chars;
        let mut handles = Vec::with_capacity(specs.len());
        for spec in specs {
            let backend = self.backend.clone();
            let progress = Arc::clone(&self.progress);
            handles.push(thread::spawn(move || {
                let receipt = execute_worker(&backend, &spec, synth_chars);
                if let Ok(mut g) = progress.lock() {
                    g.info.done_workers = (g.info.done_workers + 1).min(g.info.total_workers);
                }
                (spec.name, receipt)
            }));
        }

        let mut results = Vec::with_capacity(handles.len());
        for handle in handles {
            let pair = handle
                .join()
                .map_err(|_| "worker thread panicked".to_string())?;
            results.push(pair);
        }

        if self.cancelled.load(Ordering::SeqCst) {
            return self.cancel_run();
        }
        let worker_count = results.len();
        let base_rollup = {
            let mut guard = self.state.lock().expect("swarm lock");
            let now = now_unix_secs();
            for (name, receipt) in &results {
                let msg = format!("@{} {}", SWARM_COORDINATOR_NAME, receipt);
                guard.post(name, &msg, now)?;
                guard.set_state(name, MemberState::Waiting, now)?;
            }
            guard.save_to_dir(&self.swarm_dir)?;
            synthesize_rollup_with_policy(&guard, now_unix_secs(), self.stall_threshold_secs, &self.policy)
        };

        let mut final_rollup = if worker_count > 1 {
            if let Backend::RouterHttp(cfg) = &self.backend {
                if let Ok(mut g) = self.progress.lock() {
                    g.info.phase = "summarizing".to_string();
                }
                synthesize_rollup_via_router(cfg, trimmed, &results, base_rollup.clone())
                    .unwrap_or(base_rollup)
            } else {
                base_rollup
            }
        } else {
            base_rollup
        };
        final_rollup.swarm_always_on = true;
        final_rollup.interaction_mode = "goal".to_string();
        final_rollup.goal = trimmed.to_string();
        {
            let now = now_unix_secs();
            let status = if final_rollup.goal_status == "needs_attention" {
                GoalStatus::NeedsAttention
            } else {
                GoalStatus::Achieved
            };
            let mut goals_guard = self.goals.lock().expect("goals lock");
            goals_guard.complete_active(status, &final_rollup.verdict, None, now);
            goals_guard.save_to_dir(&self.swarm_dir)?;
        }
        *self.last_rollup.lock().expect("rollup lock") = Some(final_rollup.clone());
        Ok(final_rollup)
    }

    pub fn post_message(&self, author: &str, body: &str) -> Result<(), String> {
        let mut guard = self.state.lock().expect("swarm lock");
        let now = now_unix_secs();
        guard.post(author, body, now)?;
        guard.save_to_dir(&self.swarm_dir)?;
        *self.last_rollup.lock().expect("rollup lock") = None;
        Ok(())
    }

    pub fn switch_model(&self, target: &str, to_model: &str, reason: &str) -> Result<SwarmMember, String> {
        let mut guard = self.state.lock().expect("swarm lock");
        let now = now_unix_secs();
        let updated = guard.switch_model(SWARM_COORDINATOR_NAME, target, to_model, reason, now)?;
        guard.save_to_dir(&self.swarm_dir)?;
        Ok(updated)
    }

    pub fn kill_worker(&self, target: &str, landed: bool) -> Result<SwarmMember, String> {
        let mut guard = self.state.lock().expect("swarm lock");
        let now = now_unix_secs();
        let killed = guard.kill_worker(SWARM_COORDINATOR_NAME, target, landed, now)?;
        guard.save_to_dir(&self.swarm_dir)?;
        *self.last_rollup.lock().expect("rollup lock") = None;
        Ok(killed)
    }
}

fn plan_workers(brief_goal: &str, short_goal: &str, state: &SwarmState) -> Vec<WorkerSpec> {
    let run_idx = state
        .members
        .iter()
        .filter(|m| m.name.starts_with("scout"))
        .count();
    let suffix = if run_idx == 0 {
        String::new()
    } else {
        format!("-{}", run_idx + 1)
    };
    let lower = short_goal.to_ascii_lowercase();
    let build_verbs = [
        "implement", "build", "fix", "add", "create", "refactor", "ship",
        "write", "wire", "update", "migrate", "edit", "redesign", "download", "install",
    ];
    let inspect_verbs = [
        "audit", "review", "analyze", "compare", "bench", "investigate",
        "verify", "check", "test", "eval", "selfcheck",
    ];
    let needs_build = build_verbs.iter().any(|w| has_word(&lower, w));
    let needs_verify = needs_build || inspect_verbs.iter().any(|w| has_word(&lower, w));

    let mut specs = vec![WorkerSpec {
        name: format!("scout{}", suffix),
        role_prompt: "You are a Swarm Scout worker on an always-on Goal Swarm. Help achieve the pinned Goal. Reply concisely in 1-2 sentences.",
        workspace: WorkspaceMode::Inherit,
        brief: format!("Map scope & facts for Goal: {}", brief_goal),
        sim_receipt: format!("mapped scope & contracts for {:?}", truncate_goal(short_goal, 48)),
    }];
    if needs_build {
        specs.push(WorkerSpec {
            name: format!("builder{}", suffix),
            role_prompt: "You are a Swarm Builder worker on an always-on Goal Swarm. Deliver the concrete implementation to achieve the pinned Goal in 1-2 crisp sentences.",
            workspace: WorkspaceMode::Share,
            brief: format!("Implement bounded slice for Goal: {}", brief_goal),
            sim_receipt: format!("built isolated slice in share workspace for {:?}", truncate_goal(short_goal, 48)),
        });
    }
    if needs_verify {
        specs.push(WorkerSpec {
            name: format!("verifier{}", suffix),
            role_prompt: "You are a Swarm Verifier worker on an always-on Goal Swarm. Verify the pinned Goal with an exact witness command and pass criteria in 1-2 crisp sentences.",
            workspace: WorkspaceMode::Inherit,
            brief: format!("Verify witness & regressions for Goal: {}", brief_goal),
            sim_receipt: format!("witnessed build + checks green for {:?}", truncate_goal(short_goal, 48)),
        });
    }
    specs
}

fn has_word(haystack: &str, word: &str) -> bool {
    haystack
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| tok == word)
}

fn execute_worker(backend: &Backend, spec: &WorkerSpec, synth_chars: usize) -> String {
    match backend {
        Backend::LocalSim => spec.sim_receipt.clone(),
        Backend::FakCli { binary, model } => {
            let mut cmd = Command::new(binary);
            cmd.arg("agent")
                .arg("--native")
                .arg("--task")
                .arg(&spec.brief)
                .arg("--output-style")
                .arg("caveman:medium");
            if !model.trim().is_empty() && model != "default" {
                cmd.arg("--model").arg(model);
            }
            match cmd.output() {
                Ok(out) => {
                    let text = String::from_utf8_lossy(&out.stdout);
                    let first_line = text
                        .lines()
                        .map(str::trim)
                        .find(|l| !l.is_empty())
                        .unwrap_or("completed with empty stdout");
                    if out.status.success() {
                        truncate_goal(first_line, 120)
                    } else {
                        format!(
                            "exited {:?}: {}",
                            out.status.code(),
                            truncate_goal(first_line, 90)
                        )
                    }
                }
                Err(err) => format!("exec {} failed: {}", binary, err),
            }
        }
        Backend::RouterHttp(cfg) => {
            match router::chat_completion(cfg, spec.role_prompt, &spec.brief, 512) {
                Ok(res) => {
                    let clean = res.content.split_whitespace().collect::<Vec<_>>().join(" ");
                    format!(
                        "{} ({} tok, {}ms)",
                        truncate_goal(&clean, synth_chars.max(120)),
                        res.completion_tokens,
                        res.elapsed_ms
                    )
                }
                Err(err) => format!("router error: {}", truncate_goal(&err, 120)),
            }
        }
    }
}

fn synthesize_rollup_via_router(
    cfg: &RouterConfig,
    goal: &str,
    results: &[(String, String)],
    mut fallback: RollupReport,
) -> Option<RollupReport> {
    let mut prompt = format!("Goal: {}\nWorker receipts:\n", goal);
    for (name, receipt) in results {
        prompt.push_str(&format!("- {}: {}\n", name, receipt));
    }
    let sys = "You are the always-on Swarm Super-Agent coordinating a pinned Goal. Synthesize worker receipts toward that Goal into exact lines:\nVERDICT: <one short phrase>\n0 to 3 short FINDING: <bullet> lines (only if genuinely helpful; never pad or repeat)\noptional NEXT: <one concrete next move> (omit if nothing actionable)";
    let res = router::chat_completion(cfg, sys, &prompt, 512).ok()?;
    let mut verdict = None;
    let mut findings = Vec::new();
    let mut next_move = None;
    for raw_line in res.content.lines() {
        let line = raw_line.trim();
        if let Some(v) = line.strip_prefix("VERDICT:") {
            let t = v.trim();
            if !t.is_empty() {
                verdict = Some(truncate_goal(t, 120));
            }
        } else if let Some(f) = line.strip_prefix("FINDING:").or_else(|| line.strip_prefix("- ")) {
            let t = f.trim();
            if !t.is_empty() && findings.len() < 3 {
                findings.push(truncate_goal(t, 160));
            }
        } else if let Some(n) = line.strip_prefix("NEXT:") {
            let t = n.trim();
            if !t.is_empty() {
                next_move = Some(truncate_goal(t, 160));
            }
        }
    }
    if let Some(v) = verdict {
        fallback.verdict = v;
    }
    if !findings.is_empty() {
        fallback.findings = findings;
    }
    if let Some(n) = next_move {
        fallback.next_move = n;
    }
    Some(fallback)
}

fn truncate_goal(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(3)).collect();
    out.push_str("...");
    out
}

pub fn extract_urls(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    for token in text.split_whitespace() {
        let cleaned = token.trim_matches(|c: char| matches!(c, ',' | '.' | ')' | ']' | '"' | '\'' | ';' | '<' | '>'));
        if (cleaned.starts_with("http://") || cleaned.starts_with("https://"))
            && !urls.iter().any(|u| u == cleaned)
        {
            urls.push(cleaned.to_string());
            if urls.len() >= 2 {
                break;
            }
        }
    }
    urls
}

fn prefetch_urls(goal: &str) -> String {
    let urls = extract_urls(goal);
    if urls.is_empty() {
        return String::new();
    }
    let mut out = String::new();
    for url in urls {
        match Command::new("curl")
            .args(["-fsSL", "--max-time", "10", &url])
            .output()
        {
            Ok(res) if res.status.success() => {
                let body = String::from_utf8_lossy(&res.stdout);
                let snippet = truncate_goal(&body.split_whitespace().collect::<Vec<_>>().join(" "), 3000);
                out.push_str(&format!("[{}]: {}\n", url, snippet));
            }
            Ok(res) => {
                let err = String::from_utf8_lossy(&res.stderr);
                out.push_str(&format!("[{}]: fetch failed ({})\n", url, truncate_goal(err.trim(), 120)));
            }
            Err(e) => {
                out.push_str(&format!("[{}]: curl error ({})\n", url, e));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_urls_finds_http_and_https() {
        let urls = extract_urls("Summarize https://example.com/a.txt and http://127.0.0.1:8080/b.");
        assert_eq!(urls, vec!["https://example.com/a.txt", "http://127.0.0.1:8080/b"]);
    }

    #[test]
    fn plan_workers_adapts_fanout_to_goal_complexity() {
        let s = SwarmState::new("fanout", "fak-pro", 1_000);
        assert_eq!(plan_workers("what is 2+2?", "what is 2+2?", &s).len(), 1);
        assert_eq!(plan_workers("audit cache reuse", "audit cache reuse", &s).len(), 2);
        assert_eq!(plan_workers("implement dark mode", "implement dark mode", &s).len(), 3);
    }
}
