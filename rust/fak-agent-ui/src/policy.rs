use crate::json::JsonValue;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const POLICY_SCHEMA_VERSION: &str = "fak.agent.ui_policy.v1";
const POLICY_FILE_NAME: &str = "ui-policy.json";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentUiPolicy {
    pub schema: String,
    pub max_findings: usize,
    pub max_finding_chars: usize,
    pub worker_synthesis_chars: usize,
    pub strip_internal_jargon: bool,
    pub include_prior_goal_context: bool,
    pub enable_provenance: bool,
}

impl Default for AgentUiPolicy {
    fn default() -> Self {
        Self {
            schema: POLICY_SCHEMA_VERSION.to_string(),
            max_findings: 3,
            max_finding_chars: 160,
            worker_synthesis_chars: 600,
            strip_internal_jargon: true,
            include_prior_goal_context: true,
            enable_provenance: true,
        }
    }
}

impl AgentUiPolicy {
    pub fn file_path(dir: &Path) -> PathBuf {
        dir.join(POLICY_FILE_NAME)
    }

    pub fn load_or_default(dir: &Path) -> Self {
        let path = Self::file_path(dir);
        match fs::read_to_string(&path) {
            Ok(raw) => JsonValue::parse(&raw)
                .ok()
                .and_then(|v| Self::from_json_value(&v).ok())
                .unwrap_or_default(),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Self::default(),
            Err(_) => Self::default(),
        }
    }

    pub fn save_to_dir(&self, dir: &Path) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {}", dir.display(), e))?;
        let path = Self::file_path(dir);
        let body = self.to_json_value().to_pretty_string();
        fs::write(&path, body).map_err(|e| format!("write {}: {}", path.display(), e))
    }

    pub fn to_json_value(&self) -> JsonValue {
        JsonValue::obj(vec![
            ("schema", JsonValue::Str(self.schema.clone())),
            ("max_findings", JsonValue::UInt(self.max_findings as u64)),
            ("max_finding_chars", JsonValue::UInt(self.max_finding_chars as u64)),
            (
                "worker_synthesis_chars",
                JsonValue::UInt(self.worker_synthesis_chars as u64),
            ),
            (
                "strip_internal_jargon",
                JsonValue::Bool(self.strip_internal_jargon),
            ),
            (
                "include_prior_goal_context",
                JsonValue::Bool(self.include_prior_goal_context),
            ),
            ("enable_provenance", JsonValue::Bool(self.enable_provenance)),
        ])
    }

    pub fn from_json_value(v: &JsonValue) -> Result<Self, String> {
        let def = Self::default();
        Ok(Self {
            schema: v
                .get("schema")
                .and_then(|x| x.as_str())
                .unwrap_or(POLICY_SCHEMA_VERSION)
                .to_string(),
            max_findings: v
                .get("max_findings")
                .and_then(|x| x.as_u64())
                .unwrap_or(def.max_findings as u64) as usize,
            max_finding_chars: v
                .get("max_finding_chars")
                .and_then(|x| x.as_u64())
                .unwrap_or(def.max_finding_chars as u64) as usize,
            worker_synthesis_chars: v
                .get("worker_synthesis_chars")
                .and_then(|x| x.as_u64())
                .unwrap_or(def.worker_synthesis_chars as u64)
                as usize,
            strip_internal_jargon: v
                .get("strip_internal_jargon")
                .and_then(|x| x.as_bool())
                .unwrap_or(def.strip_internal_jargon),
            include_prior_goal_context: v
                .get("include_prior_goal_context")
                .and_then(|x| x.as_bool())
                .unwrap_or(def.include_prior_goal_context),
            enable_provenance: v
                .get("enable_provenance")
                .and_then(|x| x.as_bool())
                .unwrap_or(def.enable_provenance),
        })
    }
}
