use crate::eval::{run_eval_on_agent, EvalReport};
use crate::json::JsonValue;
use crate::policy::AgentUiPolicy;
use crate::super_agent::{Backend, SuperAgent};
use crate::swarm::{format_rfc3339_utc, now_unix_secs};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const RSI_SCHEMA_VERSION: &str = "fak.agent.rsi_ledger.v1";
const RSI_LEDGER_FILE: &str = "rsi-ledger.json";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsiHypothesis {
    pub id: String,
    pub parameter: String,
    pub expected_gain: u64,
    pub cost: u64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsiAttempt {
    pub iteration: usize,
    pub hypothesis_id: String,
    pub parameter: String,
    pub baseline_score: u64,
    pub candidate_score: u64,
    pub holdout_passed: bool,
    pub decision: String,
    pub timestamp: String,
}

impl RsiAttempt {
    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("iteration", JsonValue::UInt(self.iteration as u64)),
            ("hypothesis_id", JsonValue::Str(self.hypothesis_id.clone())),
            ("parameter", JsonValue::Str(self.parameter.clone())),
            ("baseline_score", JsonValue::UInt(self.baseline_score)),
            ("candidate_score", JsonValue::UInt(self.candidate_score)),
            ("holdout_passed", JsonValue::Bool(self.holdout_passed)),
            ("decision", JsonValue::Str(self.decision.clone())),
            ("timestamp", JsonValue::Str(self.timestamp.clone())),
        ])
    }

    pub fn from_json_value(v: &JsonValue) -> Result<Self, String> {
        Ok(Self {
            iteration: v.get("iteration").and_then(|x| x.as_u64()).unwrap_or(0) as usize,
            hypothesis_id: v
                .get("hypothesis_id")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            parameter: v
                .get("parameter")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
            baseline_score: v.get("baseline_score").and_then(|x| x.as_u64()).unwrap_or(0),
            candidate_score: v.get("candidate_score").and_then(|x| x.as_u64()).unwrap_or(0),
            holdout_passed: v
                .get("holdout_passed")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            decision: v
                .get("decision")
                .and_then(|x| x.as_str())
                .unwrap_or("revert")
                .to_string(),
            timestamp: v
                .get("timestamp")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsiLedger {
    pub schema: String,
    pub attempts: Vec<RsiAttempt>,
    pub eliminated_hypotheses: Vec<String>,
}

impl RsiLedger {
    pub fn new() -> Self {
        Self {
            schema: RSI_SCHEMA_VERSION.to_string(),
            attempts: Vec::new(),
            eliminated_hypotheses: Vec::new(),
        }
    }

    pub fn file_path(dir: &Path) -> PathBuf {
        dir.join(RSI_LEDGER_FILE)
    }

    pub fn load_or_init(dir: &Path) -> Self {
        let path = Self::file_path(dir);
        match fs::read_to_string(&path) {
            Ok(raw) => JsonValue::parse(&raw)
                .ok()
                .and_then(|v| Self::from_json_value(&v).ok())
                .unwrap_or_else(Self::new),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Self::new(),
            Err(_) => Self::new(),
        }
    }

    pub fn save_to_dir(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {}", dir.display(), e))?;
        let path = Self::file_path(dir);
        fs::write(&path, self.to_json_value().to_pretty_string())
            .map_err(|e| format!("write {}: {}", path.display(), e))
    }

    pub fn summary_line(&self) -> String {
        if self.attempts.is_empty() {
            return "RSI: 0 runs".to_string();
        }
        let kept = self.attempts.iter().filter(|a| a.decision == "keep").count();
        let last_score = self.attempts.last().map(|a| a.candidate_score).unwrap_or(0);
        format!("RSI: {} kept/{} runs (score {})", kept, self.attempts.len(), last_score)
    }

    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("schema", JsonValue::Str(self.schema.clone())),
            (
                "attempts",
                JsonValue::Array(self.attempts.iter().map(|a| a.to_json_value()).collect()),
            ),
            (
                "eliminated_hypotheses",
                JsonValue::Array(
                    self.eliminated_hypotheses
                        .iter()
                        .cloned()
                        .map(JsonValue::Str)
                        .collect(),
                ),
            ),
        ])
    }

    pub fn from_json_value(v: &JsonValue) -> Result<Self, String> {
        let attempts = v
            .get("attempts")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|item| RsiAttempt::from_json_value(item).ok())
                    .collect()
            })
            .unwrap_or_default();
        let eliminated_hypotheses = v
            .get("eliminated_hypotheses")
            .and_then(|a| a.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        Ok(Self {
            schema: v
                .get("schema")
                .and_then(|x| x.as_str())
                .unwrap_or(RSI_SCHEMA_VERSION)
                .to_string(),
            attempts,
            eliminated_hypotheses,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsiReport {
    pub baseline_score: u64,
    pub final_score: u64,
    pub kept: usize,
    pub reverted: usize,
    pub holdout_passed: bool,
    pub applied: bool,
    pub attempts: Vec<RsiAttempt>,
    pub final_policy: AgentUiPolicy,
}

impl RsiReport {
    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("baseline_score", JsonValue::UInt(self.baseline_score)),
            ("final_score", JsonValue::UInt(self.final_score)),
            ("kept", JsonValue::UInt(self.kept as u64)),
            ("reverted", JsonValue::UInt(self.reverted as u64)),
            ("holdout_passed", JsonValue::Bool(self.holdout_passed)),
            ("applied", JsonValue::Bool(self.applied)),
            (
                "attempts",
                JsonValue::Array(self.attempts.iter().map(|a| a.to_json_value()).collect()),
            ),
            ("final_policy", self.final_policy.to_json_value()),
        ])
    }
}

pub fn diagnose_policy_gaps(
    report: &EvalReport,
    policy: &AgentUiPolicy,
    ledger: &RsiLedger,
) -> Vec<RsiHypothesis> {
    let mut out = Vec::new();
    let is_failed = |name: &str| report.checks.iter().any(|c| c.name == name && !c.passed);

    if is_failed("when_done_clean_3_things_no_jargon") && !policy.strip_internal_jargon {
        out.push(RsiHypothesis {
            id: "enable_strip_jargon".to_string(),
            parameter: "strip_internal_jargon".to_string(),
            expected_gain: 10,
            cost: 1,
            reason: "Strip worker prefixes and raw telemetry from user findings".to_string(),
        });
    }
    if is_failed("multi_turn_goal_continuity") && !policy.include_prior_goal_context {
        out.push(RsiHypothesis {
            id: "enable_prior_context".to_string(),
            parameter: "include_prior_goal_context".to_string(),
            expected_gain: 10,
            cost: 1,
            reason: "Carry prior achieved goal summary into follow-up briefs".to_string(),
        });
    }
    if is_failed("synthesis_preserves_detail") && policy.worker_synthesis_chars < 600 {
        out.push(RsiHypothesis {
            id: "raise_worker_synthesis_chars".to_string(),
            parameter: "worker_synthesis_chars".to_string(),
            expected_gain: 8,
            cost: 1,
            reason: "Raise worker receipt cap from 115 to 600 chars before synthesis".to_string(),
        });
    }
    if is_failed("when_done_lazy_provenance_drilldown") && !policy.enable_provenance {
        out.push(RsiHypothesis {
            id: "enable_provenance".to_string(),
            parameter: "enable_provenance".to_string(),
            expected_gain: 8,
            cost: 1,
            reason: "Emit lazy provenance entries for Why? drill-down".to_string(),
        });
    }

    out.retain(|h| !ledger.eliminated_hypotheses.contains(&h.id));
    out.sort_by(|a, b| {
        let ra = a.expected_gain * b.cost.max(1);
        let rb = b.expected_gain * a.cost.max(1);
        rb.cmp(&ra).then_with(|| a.id.cmp(&b.id))
    });
    out
}

fn apply_hypothesis(policy: &AgentUiPolicy, hypothesis_id: &str) -> Option<AgentUiPolicy> {
    let mut next = policy.clone();
    match hypothesis_id {
        "enable_strip_jargon" => next.strip_internal_jargon = true,
        "enable_prior_context" => next.include_prior_goal_context = true,
        "raise_worker_synthesis_chars" => next.worker_synthesis_chars = 600,
        "enable_provenance" => next.enable_provenance = true,
        _ => return None,
    }
    Some(next)
}

fn evaluate_policy(
    base_dir: &Path,
    tag: &str,
    backend: &Backend,
    model: &str,
    policy: &AgentUiPolicy,
) -> Result<(EvalReport, bool), String> {
    let eval_dir = base_dir.join(format!(".rsi-eval-{}", tag));
    let _ = fs::remove_dir_all(&eval_dir);
    let agent = SuperAgent::with_policy(
        eval_dir.clone(),
        model,
        backend.clone(),
        120,
        policy.clone(),
    )?;
    let report = run_eval_on_agent(&agent, &eval_dir, Instant::now())?;

    let holdout_dir = base_dir.join(format!(".rsi-holdout-{}", tag));
    let _ = fs::remove_dir_all(&holdout_dir);
    let holdout_agent = SuperAgent::with_policy(
        holdout_dir.clone(),
        model,
        backend.clone(),
        120,
        policy.clone(),
    )?;
    let h1 = holdout_agent.submit_goal("Compare two KV eviction policies")?;
    let h2 = holdout_agent.submit_goal("Fix stale cache invalidation on reset")?;
    let holdout_ok = h1.goal_status == "achieved"
        && h2.goal_status == "achieved"
        && (1..=3).contains(&h1.findings.len())
        && (1..=3).contains(&h2.findings.len())
        && h1.findings.iter().all(|f| f.chars().count() <= 160)
        && h2.findings.iter().all(|f| f.chars().count() <= 160);

    let _ = fs::remove_dir_all(&eval_dir);
    let _ = fs::remove_dir_all(&holdout_dir);
    Ok((report, holdout_ok))
}

pub fn run_rsi_loop(
    dir: &Path,
    backend: Backend,
    model: &str,
    budget: usize,
    apply: bool,
) -> Result<RsiReport, String> {
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {}", dir.display(), e))?;
    let mut current_policy = AgentUiPolicy::load_or_default(dir);
    let mut ledger = RsiLedger::load_or_init(dir);

    let (mut current_eval, mut current_holdout) =
        evaluate_policy(dir, "base", &backend, model, &current_policy)?;
    let baseline_score = current_eval.overall_score;

    let mut kept = 0usize;
    let mut reverted = 0usize;
    let mut run_attempts = Vec::new();

    for iter in 1..=budget {
        let gaps = diagnose_policy_gaps(&current_eval, &current_policy, &ledger);
        let Some(hyp) = gaps.into_iter().next() else {
            break;
        };
        let Some(cand_policy) = apply_hypothesis(&current_policy, &hyp.id) else {
            break;
        };
        let (cand_eval, cand_holdout) =
            evaluate_policy(dir, &format!("iter-{}", iter), &backend, model, &cand_policy)?;

        let improved = cand_eval.overall_score > current_eval.overall_score && cand_holdout;
        let decision = if improved { "keep" } else { "revert" };
        let attempt = RsiAttempt {
            iteration: iter,
            hypothesis_id: hyp.id.clone(),
            parameter: hyp.parameter.clone(),
            baseline_score: current_eval.overall_score,
            candidate_score: cand_eval.overall_score,
            holdout_passed: cand_holdout,
            decision: decision.to_string(),
            timestamp: format_rfc3339_utc(now_unix_secs()),
        };

        if improved {
            kept += 1;
            current_policy = cand_policy;
            current_eval = cand_eval;
            current_holdout = cand_holdout;
        } else {
            reverted += 1;
            if !ledger.eliminated_hypotheses.contains(&hyp.id) {
                ledger.eliminated_hypotheses.push(hyp.id);
            }
        }
        ledger.attempts.push(attempt.clone());
        run_attempts.push(attempt);
    }

    if apply {
        ledger.save_to_dir(dir)?;
        if kept > 0 {
            current_policy.save_to_dir(dir)?;
        }
    }

    Ok(RsiReport {
        baseline_score,
        final_score: current_eval.overall_score,
        kept,
        reverted,
        holdout_passed: current_holdout,
        applied: apply && kept > 0,
        attempts: run_attempts,
        final_policy: current_policy,
    })
}
