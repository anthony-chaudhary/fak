use crate::json::JsonValue;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const SWARM_SCHEMA_VERSION: &str = "fak.ultracode.swarm.v1";
pub const SWARM_COORDINATOR_NAME: &str = "coordinator";
pub const SWARM_DEFAULT_MODEL_FALLBACK: &str = "default";
const SWARM_STATE_FILE_NAME: &str = "swarm-state.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemberState {
    Waiting,
    Working,
    Stopped,
    Killed,
}

impl MemberState {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemberState::Waiting => "waiting",
            MemberState::Working => "working",
            MemberState::Stopped => "stopped",
            MemberState::Killed => "killed",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "waiting" => Ok(MemberState::Waiting),
            "working" => Ok(MemberState::Working),
            "stopped" => Ok(MemberState::Stopped),
            "killed" => Ok(MemberState::Killed),
            other => Err(format!("invalid swarm member state {:?}", other)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceMode {
    Inherit,
    Share,
    Branch,
}

impl WorkspaceMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            WorkspaceMode::Inherit => "inherit",
            WorkspaceMode::Share => "share",
            WorkspaceMode::Branch => "branch",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "" | "inherit" => Ok(WorkspaceMode::Inherit),
            "share" => Ok(WorkspaceMode::Share),
            "branch" => Ok(WorkspaceMode::Branch),
            other => Err(format!("unknown workspace mode {:?}", other)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PostKind {
    Brief,
    Message,
    ModelSwitch,
    Kill,
    System,
}

impl PostKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            PostKind::Brief => "brief",
            PostKind::Message => "message",
            PostKind::ModelSwitch => "model_switch",
            PostKind::Kill => "kill",
            PostKind::System => "system",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim() {
            "brief" => Ok(PostKind::Brief),
            "message" => Ok(PostKind::Message),
            "model_switch" => Ok(PostKind::ModelSwitch),
            "kill" => Ok(PostKind::Kill),
            "system" => Ok(PostKind::System),
            other => Err(format!("unknown post kind {:?}", other)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmModelSwitch {
    pub from_model: String,
    pub to_model: String,
    pub reason: String,
    pub switched_by: String,
    pub at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmMember {
    pub name: String,
    pub owner: String,
    pub model: String,
    pub state: MemberState,
    pub workspace: WorkspaceMode,
    pub fork_from: String,
    pub brief: String,
    pub worktree_ref: String,
    pub history_epoch: u64,
    pub model_history: Vec<SwarmModelSwitch>,
    pub created_at: String,
    pub updated_at: String,
    pub killed_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmPost {
    pub seq: u64,
    pub author: String,
    pub kind: PostKind,
    pub mentions: Vec<String>,
    pub body: String,
    pub created_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwarmState {
    pub schema: String,
    pub id: String,
    pub title: String,
    pub default_model: String,
    pub next_seq: u64,
    pub members: Vec<SwarmMember>,
    pub board: Vec<SwarmPost>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StallAlert {
    pub member: String,
    pub state: MemberState,
    pub idle_secs: u64,
    pub reason: String,
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn format_rfc3339_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let rem = unix_secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
        year, m, d, hour, minute, second
    )
}

pub fn parse_rfc3339_utc(ts: &str) -> Option<u64> {
    let s = ts.trim();
    if s.len() < 20 {
        return None;
    }
    let bytes = s.as_bytes();
    if bytes[4] != b'-' || bytes[7] != b'-' || bytes[10] != b'T' || bytes[13] != b':' || bytes[16] != b':' {
        return None;
    }
    let year: i64 = s[0..4].parse().ok()?;
    let month: u64 = s[5..7].parse().ok()?;
    let day: u64 = s[8..10].parse().ok()?;
    let hour: u64 = s[11..13].parse().ok()?;
    let minute: u64 = s[14..16].parse().ok()?;
    let second: u64 = s[17..19].parse().ok()?;

    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    if days < 0 {
        return None;
    }
    Some((days as u64) * 86_400 + hour * 3_600 + minute * 60 + second)
}

pub fn validate_worker_name(name: &str) -> Result<(), String> {
    if name.is_empty() || name.len() > 24 {
        return Err(format!("invalid swarm worker name {:?}: must be 1..24 chars", name));
    }
    if name == "all"
        || name == SWARM_COORDINATOR_NAME
        || name.starts_with("coordinator-")
    {
        return Err(format!("invalid swarm worker name {:?}: reserved", name));
    }
    for (idx, b) in name.bytes().enumerate() {
        let is_alpha = b.is_ascii_lowercase();
        let is_digit = b.is_ascii_digit();
        if idx == 0 {
            if !is_alpha && !is_digit {
                return Err(format!("invalid swarm worker name {:?}: must start with [a-z0-9]", name));
            }
        } else if !is_alpha && !is_digit && b != b'-' && b != b'_' {
            return Err(format!("invalid swarm worker name {:?}: invalid character", name));
        }
    }
    Ok(())
}

pub fn extract_mentions(body: &str) -> Vec<String> {
    let bytes = body.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'@' {
            let prev_ok = i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_' || bytes[i - 1] == b'-');
            if prev_ok && i + 1 < bytes.len() && (bytes[i + 1].is_ascii_lowercase() || bytes[i + 1].is_ascii_digit()) {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len()
                    && end - start < 24
                    && (bytes[end].is_ascii_lowercase()
                        || bytes[end].is_ascii_digit()
                        || bytes[end] == b'-'
                        || bytes[end] == b'_')
                {
                    end += 1;
                }
                let mention = &body[start..end];
                if !out.iter().any(|m| m == mention) {
                    out.push(mention.to_string());
                }
                i = end;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn normalize_actor(actor: &str) -> &str {
    let trimmed = actor.trim();
    if trimmed.is_empty() {
        SWARM_COORDINATOR_NAME
    } else {
        trimmed
    }
}

impl SwarmState {
    pub fn new(id: &str, default_model: &str, now_secs: u64) -> Self {
        let ts = format_rfc3339_utc(now_secs);
        let id = if id.trim().is_empty() {
            "default".to_string()
        } else {
            id.trim().to_string()
        };
        let model = if default_model.trim().is_empty() {
            SWARM_DEFAULT_MODEL_FALLBACK.to_string()
        } else {
            default_model.trim().to_string()
        };
        Self {
            schema: SWARM_SCHEMA_VERSION.to_string(),
            id,
            title: String::new(),
            default_model: model.clone(),
            next_seq: 0,
            members: vec![SwarmMember {
                name: SWARM_COORDINATOR_NAME.to_string(),
                owner: SWARM_COORDINATOR_NAME.to_string(),
                model,
                state: MemberState::Waiting,
                workspace: WorkspaceMode::Inherit,
                fork_from: String::new(),
                brief: String::new(),
                worktree_ref: String::new(),
                history_epoch: 1,
                model_history: Vec::new(),
                created_at: ts.clone(),
                updated_at: ts.clone(),
                killed_at: None,
            }],
            board: Vec::new(),
            created_at: ts.clone(),
            updated_at: ts,
        }
    }

    pub fn member_index(&self, name: &str) -> Option<usize> {
        self.members.iter().position(|m| m.name == name)
    }

    pub fn set_title(&mut self, actor: &str, title: &str, now_secs: u64) -> Result<(), String> {
        if normalize_actor(actor) != SWARM_COORDINATOR_NAME {
            return Err("only coordinator may set swarm title".to_string());
        }
        let trimmed = title.trim();
        if trimmed.is_empty() {
            return Err("title is required".to_string());
        }
        self.title = trimmed.to_string();
        self.updated_at = format_rfc3339_utc(now_secs);
        Ok(())
    }

    pub fn add_worker(
        &mut self,
        actor: &str,
        name: &str,
        brief: &str,
        model: Option<&str>,
        workspace: WorkspaceMode,
        fork_from: Option<&str>,
        now_secs: u64,
    ) -> Result<SwarmMember, String> {
        let actor_name = normalize_actor(actor).to_string();
        let actor_idx = self
            .member_index(&actor_name)
            .ok_or_else(|| format!("unknown actor {:?}", actor_name))?;
        if self.members[actor_idx].state == MemberState::Killed {
            return Err(format!("killed actor {:?} cannot spawn workers", actor_name));
        }
        let base_name = name.trim();
        let brief_trimmed = brief.trim();
        if base_name.is_empty() || brief_trimmed.is_empty() {
            return Err("name and brief are required".to_string());
        }
        validate_worker_name(base_name)?;
        if self.member_index(base_name).is_some() {
            return Err(format!("swarm member {:?} already exists", base_name));
        }
        let fork = fork_from.unwrap_or("").trim().to_string();
        if !fork.is_empty() {
            let fidx = self
                .member_index(&fork)
                .ok_or_else(|| format!("unknown fork source {:?}", fork))?;
            if self.members[fidx].state == MemberState::Killed {
                return Err(format!("cannot fork from killed member {:?}", fork));
            }
        }
        let resolved_model = model
            .map(|m| m.trim())
            .filter(|m| !m.is_empty())
            .map(|m| m.to_string())
            .unwrap_or_else(|| {
                if self.members[actor_idx].model.is_empty() {
                    self.default_model.clone()
                } else {
                    self.members[actor_idx].model.clone()
                }
            });
        let worktree_ref = match workspace {
            WorkspaceMode::Inherit => String::new(),
            WorkspaceMode::Share | WorkspaceMode::Branch => {
                format!("swarm-{}-{}", self.id, base_name)
            }
        };
        let ts = format_rfc3339_utc(now_secs);
        let member = SwarmMember {
            name: base_name.to_string(),
            owner: actor_name.clone(),
            model: resolved_model,
            state: MemberState::Waiting,
            workspace,
            fork_from: fork,
            brief: brief_trimmed.to_string(),
            worktree_ref,
            history_epoch: 1,
            model_history: Vec::new(),
            created_at: ts.clone(),
            updated_at: ts.clone(),
            killed_at: None,
        };
        self.members.push(member.clone());
        self.append_post(
            &actor_name,
            PostKind::Brief,
            vec![base_name.to_string()],
            format!("@{} {}", base_name, brief_trimmed),
            &ts,
        );
        self.updated_at = ts;
        Ok(member)
    }

    pub fn set_state(&mut self, name: &str, state: MemberState, now_secs: u64) -> Result<(), String> {
        let idx = self
            .member_index(name.trim())
            .ok_or_else(|| format!("unknown swarm member {:?}", name))?;
        if self.members[idx].state == MemberState::Killed {
            return Err(format!("cannot transition killed member {:?}", name));
        }
        if state == MemberState::Killed {
            return Err("use kill_worker to kill a member".to_string());
        }
        let ts = format_rfc3339_utc(now_secs);
        self.members[idx].state = state;
        self.members[idx].updated_at = ts.clone();
        self.updated_at = ts;
        Ok(())
    }

    pub fn post(&mut self, actor: &str, body: &str, now_secs: u64) -> Result<(SwarmPost, Vec<String>), String> {
        let actor_name = normalize_actor(actor).to_string();
        let actor_idx = self
            .member_index(&actor_name)
            .ok_or_else(|| format!("unknown actor {:?}", actor_name))?;
        if self.members[actor_idx].state == MemberState::Killed {
            return Err(format!("killed member {:?} cannot post", actor_name));
        }
        let trimmed = body.trim();
        if trimmed.is_empty() {
            return Err("post body is required".to_string());
        }
        let ts = format_rfc3339_utc(now_secs);
        let mentions = extract_mentions(trimmed);
        let mut woken = Vec::new();
        for mention in &mentions {
            if let Some(idx) = self.member_index(mention) {
                if self.members[idx].state == MemberState::Killed {
                    continue;
                }
                if self.members[idx].state == MemberState::Stopped {
                    self.members[idx].state = MemberState::Waiting;
                    self.members[idx].updated_at = ts.clone();
                }
                woken.push(mention.clone());
            }
        }
        let post = self.append_post(&actor_name, PostKind::Message, mentions, trimmed.to_string(), &ts);
        self.updated_at = ts;
        Ok((post, woken))
    }

    pub fn switch_model(
        &mut self,
        actor: &str,
        target: &str,
        to_model: &str,
        reason: &str,
        now_secs: u64,
    ) -> Result<SwarmMember, String> {
        let actor_name = normalize_actor(actor).to_string();
        let target_idx = self
            .member_index(target.trim())
            .ok_or_else(|| format!("unknown swarm member {:?}", target))?;
        if actor_name != SWARM_COORDINATOR_NAME
            && actor_name != self.members[target_idx].name
            && self.members[target_idx].owner != actor_name
        {
            return Err(format!(
                "actor {:?} cannot switch model for {:?}",
                actor_name, self.members[target_idx].name
            ));
        }
        let new_model = to_model.trim();
        if new_model.is_empty() {
            return Err("new model is required".to_string());
        }
        if self.members[target_idx].state != MemberState::Waiting {
            return Err(format!(
                "member {:?} must be waiting to switch model (currently {})",
                self.members[target_idx].name,
                self.members[target_idx].state.as_str()
            ));
        }
        let ts = format_rfc3339_utc(now_secs);
        let prev = self.members[target_idx].model.clone();
        self.members[target_idx].model = new_model.to_string();
        self.members[target_idx].history_epoch += 1;
        self.members[target_idx].updated_at = ts.clone();
        self.members[target_idx].model_history.push(SwarmModelSwitch {
            from_model: prev.clone(),
            to_model: new_model.to_string(),
            reason: reason.trim().to_string(),
            switched_by: actor_name.clone(),
            at: ts.clone(),
        });
        let target_name = self.members[target_idx].name.clone();
        self.append_post(
            &actor_name,
            PostKind::ModelSwitch,
            vec![target_name.clone()],
            format!("@{} model switched {} -> {}", target_name, prev, new_model),
            &ts,
        );
        self.updated_at = ts;
        Ok(self.members[target_idx].clone())
    }

    pub fn kill_worker(
        &mut self,
        actor: &str,
        target: &str,
        landed: bool,
        now_secs: u64,
    ) -> Result<SwarmMember, String> {
        let actor_name = normalize_actor(actor).to_string();
        let target_name = target.trim();
        if target_name == SWARM_COORDINATOR_NAME {
            return Err("coordinator cannot be killed".to_string());
        }
        let target_idx = self
            .member_index(target_name)
            .ok_or_else(|| format!("unknown swarm member {:?}", target_name))?;
        if actor_name != SWARM_COORDINATOR_NAME && self.members[target_idx].owner != actor_name {
            return Err(format!(
                "actor {:?} cannot kill {:?}",
                actor_name, target_name
            ));
        }
        if self.members[target_idx].state == MemberState::Killed {
            return Err(format!("member {:?} is already killed", target_name));
        }
        if self.members[target_idx].workspace != WorkspaceMode::Inherit && !landed {
            return Err(format!(
                "swarm workspace {:?} must be landed before kill",
                self.members[target_idx].worktree_ref
            ));
        }
        let ts = format_rfc3339_utc(now_secs);
        self.members[target_idx].state = MemberState::Killed;
        self.members[target_idx].updated_at = ts.clone();
        self.members[target_idx].killed_at = Some(ts.clone());
        self.append_post(
            &actor_name,
            PostKind::Kill,
            vec![target_name.to_string()],
            format!("@{} killed", target_name),
            &ts,
        );
        self.updated_at = ts;
        Ok(self.members[target_idx].clone())
    }

    pub fn detect_stalls(&self, now_secs: u64, threshold_secs: u64) -> Vec<StallAlert> {
        let mut alerts = Vec::new();
        for m in &self.members {
            if m.name == SWARM_COORDINATOR_NAME || m.state != MemberState::Working {
                continue;
            }
            if let Some(updated) = parse_rfc3339_utc(&m.updated_at) {
                let idle = now_secs.saturating_sub(updated);
                if idle >= threshold_secs {
                    alerts.push(StallAlert {
                        member: m.name.clone(),
                        state: m.state,
                        idle_secs: idle,
                        reason: format!("working without update for {}s", idle),
                    });
                }
            }
        }
        alerts
    }

    fn append_post(
        &mut self,
        author: &str,
        kind: PostKind,
        mentions: Vec<String>,
        body: String,
        ts: &str,
    ) -> SwarmPost {
        self.next_seq += 1;
        let post = SwarmPost {
            seq: self.next_seq,
            author: author.to_string(),
            kind,
            mentions,
            body,
            created_at: ts.to_string(),
        };
        self.board.push(post.clone());
        post
    }

    pub fn to_json_value(&self) -> JsonValue {
        let mut fields = vec![
            ("schema", JsonValue::Str(self.schema.clone())),
            ("id", JsonValue::Str(self.id.clone())),
        ];
        if !self.title.is_empty() {
            fields.push(("title", JsonValue::Str(self.title.clone())));
        }
        fields.push(("default_model", JsonValue::Str(self.default_model.clone())));
        fields.push(("next_seq", JsonValue::UInt(self.next_seq)));
        fields.push((
            "members",
            JsonValue::Array(self.members.iter().map(member_to_json).collect()),
        ));
        fields.push((
            "board",
            JsonValue::Array(self.board.iter().map(post_to_json).collect()),
        ));
        fields.push(("created_at", JsonValue::Str(self.created_at.clone())));
        fields.push(("updated_at", JsonValue::Str(self.updated_at.clone())));
        JsonValue::obj(fields)
    }

    pub fn from_json_value(val: &JsonValue) -> Result<Self, String> {
        let schema = req_str(val, "schema")?;
        if schema != SWARM_SCHEMA_VERSION {
            return Err(format!("unsupported swarm schema {:?}", schema));
        }
        let members_arr = val
            .get("members")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "missing members array".to_string())?;
        let mut members = Vec::with_capacity(members_arr.len());
        for item in members_arr {
            members.push(member_from_json(item)?);
        }
        let board_arr = val
            .get("board")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "missing board array".to_string())?;
        let mut board = Vec::with_capacity(board_arr.len());
        for item in board_arr {
            board.push(post_from_json(item)?);
        }
        Ok(Self {
            schema,
            id: req_str(val, "id")?,
            title: opt_str(val, "title"),
            default_model: req_str(val, "default_model")?,
            next_seq: val
                .get("next_seq")
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            members,
            board,
            created_at: req_str(val, "created_at")?,
            updated_at: req_str(val, "updated_at")?,
        })
    }

    pub fn load_from_dir(dir: &Path) -> Result<Self, String> {
        let path = dir.join(SWARM_STATE_FILE_NAME);
        let raw = fs::read_to_string(&path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        let parsed = JsonValue::parse(&raw).map_err(|e| format!("parse {}: {}", path.display(), e))?;
        Self::from_json_value(&parsed)
    }

    pub fn load_or_init(dir: &Path, default_model: &str, now_secs: u64) -> Result<Self, String> {
        let path = dir.join(SWARM_STATE_FILE_NAME);
        match fs::read_to_string(&path) {
            Ok(raw) => {
                let parsed = JsonValue::parse(&raw)
                    .map_err(|e| format!("parse {}: {}", path.display(), e))?;
                Self::from_json_value(&parsed)
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let id = dir
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("default");
                Ok(Self::new(id, default_model, now_secs))
            }
            Err(e) => Err(format!("read {}: {}", path.display(), e)),
        }
    }

    pub fn save_to_dir(&self, dir: &Path) -> Result<PathBuf, String> {
        fs::create_dir_all(dir).map_err(|e| format!("create dir {}: {}", dir.display(), e))?;
        let encoded = self.to_json_value().to_pretty_string();
        let target = dir.join(SWARM_STATE_FILE_NAME);
        let tmp = dir.join(format!(".swarm-state-{}.tmp", std::process::id()));
        fs::write(&tmp, encoded.as_bytes())
            .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
        if target.exists() {
            let _ = fs::remove_file(&target);
        }
        fs::rename(&tmp, &target).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("commit {}: {}", target.display(), e)
        })?;
        Ok(target)
    }
}

fn member_to_json(m: &SwarmMember) -> JsonValue {
    let mut fields = vec![
        ("name", JsonValue::Str(m.name.clone())),
        ("owner", JsonValue::Str(m.owner.clone())),
        ("model", JsonValue::Str(m.model.clone())),
        ("state", JsonValue::Str(m.state.as_str().to_string())),
        ("workspace", JsonValue::Str(m.workspace.as_str().to_string())),
    ];
    if !m.fork_from.is_empty() {
        fields.push(("fork_from", JsonValue::Str(m.fork_from.clone())));
    }
    if !m.brief.is_empty() {
        fields.push(("brief", JsonValue::Str(m.brief.clone())));
    }
    if !m.worktree_ref.is_empty() {
        fields.push(("worktree_ref", JsonValue::Str(m.worktree_ref.clone())));
    }
    fields.push(("history_epoch", JsonValue::UInt(m.history_epoch)));
    if !m.model_history.is_empty() {
        fields.push((
            "model_history",
            JsonValue::Array(m.model_history.iter().map(switch_to_json).collect()),
        ));
    }
    fields.push(("created_at", JsonValue::Str(m.created_at.clone())));
    fields.push(("updated_at", JsonValue::Str(m.updated_at.clone())));
    if let Some(killed) = &m.killed_at {
        fields.push(("killed_at", JsonValue::Str(killed.clone())));
    }
    JsonValue::obj(fields)
}

fn switch_to_json(s: &SwarmModelSwitch) -> JsonValue {
    JsonValue::obj(vec![
        ("from_model", JsonValue::Str(s.from_model.clone())),
        ("to_model", JsonValue::Str(s.to_model.clone())),
        ("reason", JsonValue::Str(s.reason.clone())),
        ("switched_by", JsonValue::Str(s.switched_by.clone())),
        ("at", JsonValue::Str(s.at.clone())),
    ])
}

fn post_to_json(p: &SwarmPost) -> JsonValue {
    let mut fields = vec![
        ("seq", JsonValue::UInt(p.seq)),
        ("author", JsonValue::Str(p.author.clone())),
        ("kind", JsonValue::Str(p.kind.as_str().to_string())),
    ];
    if !p.mentions.is_empty() {
        fields.push((
            "mentions",
            JsonValue::Array(p.mentions.iter().cloned().map(JsonValue::Str).collect()),
        ));
    }
    fields.push(("body", JsonValue::Str(p.body.clone())));
    fields.push(("created_at", JsonValue::Str(p.created_at.clone())));
    JsonValue::obj(fields)
}

fn member_from_json(val: &JsonValue) -> Result<SwarmMember, String> {
    let mut history = Vec::new();
    if let Some(arr) = val.get("model_history").and_then(|v| v.as_array()) {
        for item in arr {
            history.push(SwarmModelSwitch {
                from_model: req_str(item, "from_model")?,
                to_model: req_str(item, "to_model")?,
                reason: opt_str(item, "reason"),
                switched_by: req_str(item, "switched_by")?,
                at: req_str(item, "at")?,
            });
        }
    }
    Ok(SwarmMember {
        name: req_str(val, "name")?,
        owner: req_str(val, "owner")?,
        model: req_str(val, "model")?,
        state: MemberState::parse(&req_str(val, "state")?)?,
        workspace: WorkspaceMode::parse(&req_str(val, "workspace")?)?,
        fork_from: opt_str(val, "fork_from"),
        brief: opt_str(val, "brief"),
        worktree_ref: opt_str(val, "worktree_ref"),
        history_epoch: val
            .get("history_epoch")
            .and_then(|v| v.as_u64())
            .unwrap_or(1),
        model_history: history,
        created_at: req_str(val, "created_at")?,
        updated_at: req_str(val, "updated_at")?,
        killed_at: val
            .get("killed_at")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()),
    })
}

fn post_from_json(val: &JsonValue) -> Result<SwarmPost, String> {
    let mentions = val
        .get("mentions")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    Ok(SwarmPost {
        seq: val.get("seq").and_then(|v| v.as_u64()).unwrap_or(0),
        author: req_str(val, "author")?,
        kind: PostKind::parse(&req_str(val, "kind")?)?,
        mentions,
        body: req_str(val, "body")?,
        created_at: req_str(val, "created_at")?,
    })
}

fn req_str(val: &JsonValue, key: &str) -> Result<String, String> {
    val.get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("missing string field {:?}", key))
}

fn opt_str(val: &JsonValue, key: &str) -> String {
    val.get(key)
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3339_roundtrip() {
        let ts = 1_796_256_000;
        let formatted = format_rfc3339_utc(ts);
        let parsed = parse_rfc3339_utc(&formatted).expect("parse timestamp");
        assert_eq!(ts, parsed);
    }

    #[test]
    fn swarm_lifecycle_matches_go_contract() {
        let mut s = SwarmState::new("test", "fak-pro", 1_796_256_000);
        s.set_title("coordinator", "Ship v1 UI", 1_796_256_001).unwrap();
        s.add_worker(
            "coordinator",
            "builder",
            "Build slice",
            None,
            WorkspaceMode::Share,
            None,
            1_796_256_002,
        )
        .unwrap();
        assert!(s.kill_worker("coordinator", "builder", false, 1_796_256_003).is_err());
        s.kill_worker("coordinator", "builder", true, 1_796_256_004).unwrap();
        let encoded = s.to_json_value().to_pretty_string();
        let parsed = SwarmState::from_json_value(&JsonValue::parse(&encoded).unwrap()).unwrap();
        assert_eq!(parsed.schema, SWARM_SCHEMA_VERSION);
        assert_eq!(parsed.members.len(), 2);
    }
}
