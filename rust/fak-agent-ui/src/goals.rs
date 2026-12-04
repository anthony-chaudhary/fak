use crate::json::JsonValue;
use crate::swarm::format_rfc3339_utc;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const GOALS_SCHEMA_VERSION: &str = "fak.agent.goals.v1";
const GOALS_FILE_NAME: &str = "goals.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GoalStatus {
    Active,
    Achieved,
    Stopped,
    NeedsAttention,
}

impl GoalStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            GoalStatus::Active => "active",
            GoalStatus::Achieved => "achieved",
            GoalStatus::Stopped => "stopped",
            GoalStatus::NeedsAttention => "needs_attention",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "active" => Ok(GoalStatus::Active),
            "achieved" => Ok(GoalStatus::Achieved),
            "stopped" => Ok(GoalStatus::Stopped),
            "needs_attention" => Ok(GoalStatus::NeedsAttention),
            other => Err(format!("invalid goal status {:?}", other)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalRecord {
    pub id: String,
    pub objective: String,
    pub status: GoalStatus,
    pub witness: String,
    pub outcome: String,
    pub worker_count: usize,
    pub created_at: String,
    pub updated_at: String,
    pub completed_at: Option<String>,
}

impl GoalRecord {
    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("id", JsonValue::Str(self.id.clone())),
            ("objective", JsonValue::Str(self.objective.clone())),
            ("status", JsonValue::Str(self.status.as_str().to_string())),
            ("witness", JsonValue::Str(self.witness.clone())),
            ("outcome", JsonValue::Str(self.outcome.clone())),
            ("worker_count", JsonValue::UInt(self.worker_count as u64)),
            ("created_at", JsonValue::Str(self.created_at.clone())),
            ("updated_at", JsonValue::Str(self.updated_at.clone())),
            (
                "completed_at",
                match &self.completed_at {
                    Some(ts) => JsonValue::Str(ts.clone()),
                    None => JsonValue::Null,
                },
            ),
        ])
    }

    pub fn from_json_value(v: &JsonValue) -> Result<Self, String> {
        let id = v
            .get("id")
            .and_then(|x| x.as_str())
            .ok_or_else(|| "goal missing id".to_string())?
            .to_string();
        let objective = v
            .get("objective")
            .and_then(|x| x.as_str())
            .ok_or_else(|| "goal missing objective".to_string())?
            .to_string();
        let status_raw = v
            .get("status")
            .and_then(|x| x.as_str())
            .ok_or_else(|| "goal missing status".to_string())?;
        let status = GoalStatus::parse(status_raw)?;
        let witness = v
            .get("witness")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let outcome = v
            .get("outcome")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let worker_count = v
            .get("worker_count")
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize;
        let created_at = v
            .get("created_at")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let updated_at = v
            .get("updated_at")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        let completed_at = v
            .get("completed_at")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());

        Ok(Self {
            id,
            objective,
            status,
            witness,
            outcome,
            worker_count,
            created_at,
            updated_at,
            completed_at,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoalLedger {
    pub schema: String,
    pub active_goal_id: Option<String>,
    pub goals: Vec<GoalRecord>,
}

impl GoalLedger {
    pub fn new() -> Self {
        Self {
            schema: GOALS_SCHEMA_VERSION.to_string(),
            active_goal_id: None,
            goals: Vec::new(),
        }
    }

    pub fn file_path(dir: &Path) -> PathBuf {
        dir.join(GOALS_FILE_NAME)
    }

    pub fn load_or_init(dir: &Path) -> Result<Self, String> {
        let path = Self::file_path(dir);
        match fs::read_to_string(&path) {
            Ok(raw) => {
                let parsed = JsonValue::parse(&raw)
                    .map_err(|e| format!("parse {}: {}", path.display(), e))?;
                Self::from_json_value(&parsed)
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                let fresh = Self::new();
                fresh.save_to_dir(dir)?;
                Ok(fresh)
            }
            Err(err) => Err(format!("read {}: {}", path.display(), err)),
        }
    }

    pub fn save_to_dir(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
        let path = Self::file_path(dir);
        let tmp = dir.join("goals.json.tmp");
        let payload = self.to_json_value().to_pretty_string();
        fs::write(&tmp, payload.as_bytes()).map_err(|e| format!("write {}: {}", tmp.display(), e))?;
        if path.exists() {
            let _ = fs::remove_file(&path);
        }
        fs::rename(&tmp, &path).map_err(|e| format!("rename {}: {}", path.display(), e))?;
        Ok(())
    }

    pub fn pin_goal(
        &mut self,
        objective: &str,
        witness: &str,
        worker_count: usize,
        now_secs: u64,
    ) -> Result<&GoalRecord, String> {
        let trimmed = objective.trim();
        if trimmed.is_empty() {
            return Err("goal objective cannot be empty".to_string());
        }
        let ts = format_rfc3339_utc(now_secs);
        if let Some(active_id) = self.active_goal_id.take() {
            if let Some(prev) = self.goals.iter_mut().find(|g| g.id == active_id) {
                if prev.status == GoalStatus::Active {
                    prev.status = GoalStatus::Stopped;
                    if prev.outcome.is_empty() {
                        prev.outcome = "Superseded by new goal".to_string();
                    }
                    prev.updated_at = ts.clone();
                    prev.completed_at = Some(ts.clone());
                }
            }
        }
        let id = format!("goal-{}", self.goals.len() + 1);
        let rec = GoalRecord {
            id: id.clone(),
            objective: trimmed.to_string(),
            status: GoalStatus::Active,
            witness: witness.trim().to_string(),
            outcome: String::new(),
            worker_count,
            created_at: ts.clone(),
            updated_at: ts,
            completed_at: None,
        };
        self.active_goal_id = Some(id);
        self.goals.push(rec);
        Ok(self.goals.last().expect("pushed goal"))
    }

    pub fn complete_active(
        &mut self,
        status: GoalStatus,
        outcome: &str,
        witness: Option<&str>,
        now_secs: u64,
    ) -> Option<&GoalRecord> {
        let active_id = self.active_goal_id.clone()?;
        let ts = format_rfc3339_utc(now_secs);
        let idx = self.goals.iter().position(|g| g.id == active_id)?;
        let rec = &mut self.goals[idx];
        rec.status = status;
        rec.outcome = outcome.trim().to_string();
        if let Some(w) = witness {
            if !w.trim().is_empty() {
                rec.witness = w.trim().to_string();
            }
        }
        rec.updated_at = ts.clone();
        rec.completed_at = Some(ts);
        if status != GoalStatus::Active {
            self.active_goal_id = None;
        }
        Some(&self.goals[idx])
    }

    pub fn active_goal(&self) -> Option<&GoalRecord> {
        let id = self.active_goal_id.as_deref()?;
        self.goals.iter().find(|g| g.id == id)
    }

    pub fn latest_goal(&self) -> Option<&GoalRecord> {
        self.active_goal().or_else(|| self.goals.last())
    }

    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("schema", JsonValue::Str(self.schema.clone())),
            (
                "active_goal_id",
                match &self.active_goal_id {
                    Some(id) => JsonValue::Str(id.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "goals",
                JsonValue::Array(self.goals.iter().map(GoalRecord::to_json_value).collect()),
            ),
        ])
    }

    pub fn from_json_value(v: &JsonValue) -> Result<Self, String> {
        let schema = v
            .get("schema")
            .and_then(|x| x.as_str())
            .unwrap_or(GOALS_SCHEMA_VERSION)
            .to_string();
        if schema != GOALS_SCHEMA_VERSION {
            return Err(format!("unsupported goals schema {:?}", schema));
        }
        let active_goal_id = v
            .get("active_goal_id")
            .and_then(|x| x.as_str())
            .map(|s| s.to_string());
        let mut goals = Vec::new();
        if let Some(arr) = v.get("goals").and_then(|x| x.as_array()) {
            for item in arr {
                goals.push(GoalRecord::from_json_value(item)?);
            }
        }
        Ok(Self {
            schema,
            active_goal_id,
            goals,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_goals_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("fak-agent-ui-goals-{}-{}", tag, nanos));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn goal_ledger_pins_transitions_and_persists() {
        let dir = temp_goals_dir("persist");
        let mut ledger = GoalLedger::load_or_init(&dir).unwrap();
        assert!(ledger.goals.is_empty());

        let pinned = ledger
            .pin_goal("  Verify KV reuse  ", "swarm(scout,verifier)", 2, 1_000)
            .unwrap()
            .clone();
        assert_eq!(pinned.id, "goal-1");
        assert_eq!(pinned.objective, "Verify KV reuse");
        assert_eq!(pinned.status, GoalStatus::Active);
        assert_eq!(ledger.active_goal_id.as_deref(), Some("goal-1"));

        ledger
            .complete_active(GoalStatus::Achieved, "Done (2/2 finished)", None, 1_010)
            .unwrap();
        assert!(ledger.active_goal_id.is_none());
        ledger.save_to_dir(&dir).unwrap();

        let reloaded = GoalLedger::load_or_init(&dir).unwrap();
        assert_eq!(reloaded.goals.len(), 1);
        assert_eq!(reloaded.goals[0].objective, "Verify KV reuse");
        assert_eq!(reloaded.goals[0].status, GoalStatus::Achieved);
        assert_eq!(reloaded.goals[0].outcome, "Done (2/2 finished)");
        assert!(reloaded.goals[0].completed_at.is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn goal_ledger_json_roundtrip_and_supersede() {
        let mut ledger = GoalLedger::new();
        ledger.pin_goal("First goal", "w1", 1, 2_000).unwrap();
        ledger.pin_goal("Second goal", "w2", 3, 2_005).unwrap();
        assert_eq!(ledger.goals.len(), 2);
        assert_eq!(ledger.goals[0].status, GoalStatus::Stopped);
        assert_eq!(ledger.goals[1].status, GoalStatus::Active);
        assert_eq!(ledger.active_goal_id.as_deref(), Some("goal-2"));

        let raw = ledger.to_json_value().to_pretty_string();
        let parsed = JsonValue::parse(&raw).unwrap();
        let restored = GoalLedger::from_json_value(&parsed).unwrap();
        assert_eq!(restored, ledger);
    }
}
