use crate::rollup::{synthesize_rollup, RollupReport};
use crate::swarm::{
    now_unix_secs, MemberState, SwarmMember, SwarmState, WorkspaceMode, SWARM_COORDINATOR_NAME,
};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Backend {
    LocalSim,
    FakCli { binary: String, model: String },
}

pub struct SuperAgent {
    state: Arc<Mutex<SwarmState>>,
    swarm_dir: PathBuf,
    backend: Backend,
    stall_threshold_secs: u64,
}

#[derive(Debug, Clone)]
struct WorkerSpec {
    name: String,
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
        let now = now_unix_secs();
        let state = SwarmState::load_or_init(&swarm_dir, default_model, now)?;
        Ok(Self {
            state: Arc::new(Mutex::new(state)),
            swarm_dir,
            backend,
            stall_threshold_secs,
        })
    }

    pub fn snapshot(&self) -> SwarmState {
        self.state.lock().expect("swarm lock").clone()
    }

    pub fn rollup(&self) -> RollupReport {
        let guard = self.state.lock().expect("swarm lock");
        synthesize_rollup(&guard, now_unix_secs(), self.stall_threshold_secs)
    }

    pub fn submit_goal(&self, goal: &str) -> Result<RollupReport, String> {
        let trimmed = goal.trim();
        if trimmed.is_empty() {
            return Err("goal cannot be empty".to_string());
        }

        let specs = plan_workers(trimmed, &self.snapshot());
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

        let mut handles = Vec::with_capacity(specs.len());
        for spec in specs {
            let backend = self.backend.clone();
            handles.push(thread::spawn(move || {
                let receipt = execute_worker(&backend, &spec);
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

        {
            let mut guard = self.state.lock().expect("swarm lock");
            let now = now_unix_secs();
            for (name, receipt) in results {
                let msg = format!("@{} {}", SWARM_COORDINATOR_NAME, receipt);
                guard.post(&name, &msg, now)?;
                guard.set_state(&name, MemberState::Waiting, now)?;
            }
            guard.save_to_dir(&self.swarm_dir)?;
            Ok(synthesize_rollup(
                &guard,
                now_unix_secs(),
                self.stall_threshold_secs,
            ))
        }
    }

    pub fn post_message(&self, author: &str, body: &str) -> Result<(), String> {
        let mut guard = self.state.lock().expect("swarm lock");
        let now = now_unix_secs();
        guard.post(author, body, now)?;
        guard.save_to_dir(&self.swarm_dir)?;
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
        Ok(killed)
    }
}

fn plan_workers(goal: &str, state: &SwarmState) -> Vec<WorkerSpec> {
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
    vec![
        WorkerSpec {
            name: format!("scout{}", suffix),
            workspace: WorkspaceMode::Inherit,
            brief: format!("Map files, contracts, and constraints for: {}", goal),
            sim_receipt: format!("mapped scope & contracts for {:?}", truncate_goal(goal, 48)),
        },
        WorkerSpec {
            name: format!("builder{}", suffix),
            workspace: WorkspaceMode::Share,
            brief: format!("Implement bounded slice for: {}", goal),
            sim_receipt: format!("built isolated slice in share workspace for {:?}", truncate_goal(goal, 48)),
        },
        WorkerSpec {
            name: format!("verifier{}", suffix),
            workspace: WorkspaceMode::Inherit,
            brief: format!("Verify witness & regressions for: {}", goal),
            sim_receipt: format!("witnessed build + checks green for {:?}", truncate_goal(goal, 48)),
        },
    ]
}

fn execute_worker(backend: &Backend, spec: &WorkerSpec) -> String {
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
    }
}

fn truncate_goal(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(3)).collect();
    out.push_str("...");
    out
}
