package reap

import "time"

type RiskTier string

const (
	R0 RiskTier = "R0"
	R1 RiskTier = "R1"
	R2 RiskTier = "R2"
)

type Verdict string

const (
	VerdictAllowR0 Verdict = "ALLOW_R0"
	VerdictAllowR1 Verdict = "ALLOW_R1"
	VerdictHold    Verdict = "HOLD"
	VerdictBlocked Verdict = "BLOCKED"
)

type TrapKind string

const (
	TrapBuildTag        TrapKind = "build_tag"
	TrapReflectDispatch TrapKind = "reflect_dispatch"
	TrapGoEmbed         TrapKind = "go_embed"
	TrapSurfaceRef      TrapKind = "surface_ref"
	TrapPublicPkg       TrapKind = "public_pkg"
	TrapFrozenABI       TrapKind = "frozen_abi"
)

const (
	SchemaCensus       = "fak.reap.census/v1"
	SchemaWitness      = "fak.reap.witness/v1"
	SchemaArchive      = "fak.reap.archive/v1"
	SchemaArchiveIndex = "fak.reap.archive-index/v1"
	SchemaSunset       = "fak.reap.sunset/v1"
	SchemaTombstones   = "fak.reap.tombstones/v1"
)

type TrapHit struct {
	Kind   TrapKind `json:"kind"`
	File   string   `json:"file"`
	Line   int      `json:"line,omitempty"`
	Detail string   `json:"detail"`
}

type RefHit struct {
	Repo   string `json:"repo"`
	File   string `json:"file"`
	Line   int    `json:"line,omitempty"`
	Kind   string `json:"kind"`
	Detail string `json:"detail"`
}

type CompanionSite struct {
	Kind   string `json:"kind"`
	File   string `json:"file"`
	Line   int    `json:"line,omitempty"`
	Detail string `json:"detail"`
}

type CheckOptions struct {
	Root     string `json:"root"`
	PeerRoot string `json:"peer_root,omitempty"`
}

type CheckResult struct {
	Target     string          `json:"target"`
	Tier       RiskTier        `json:"tier"`
	Verdict    Verdict         `json:"verdict"`
	Reason     string          `json:"reason"`
	Traps      []TrapHit       `json:"traps,omitempty"`
	Refs       []RefHit        `json:"refs,omitempty"`
	Companions []CompanionSite `json:"companions,omitempty"`
}

type CensusOptions struct {
	Root           string    `json:"root"`
	PeerRoot       string    `json:"peer_root,omitempty"`
	Now            time.Time `json:"now,omitempty"`
	SunsetRegistry string    `json:"sunset_registry,omitempty"`
}

type CensusCandidate struct {
	Target     string          `json:"target"`
	Kind       string          `json:"kind"`
	Tier       RiskTier        `json:"tier"`
	Verdict    Verdict         `json:"verdict"`
	Reason     string          `json:"reason"`
	Detail     string          `json:"detail,omitempty"`
	SizeBytes  int64           `json:"size_bytes,omitempty"`
	Traps      []TrapHit       `json:"traps,omitempty"`
	Companions []CompanionSite `json:"companions,omitempty"`
}

type CensusCounts struct {
	Total          int `json:"total"`
	AllowR0        int `json:"allow_r0"`
	AllowR1        int `json:"allow_r1"`
	Held           int `json:"held"`
	Blocked        int `json:"blocked"`
	DocDupes       int `json:"doc_dupes"`
	Tombstones     int `json:"tombstones"`
	ZeroImporters  int `json:"zero_importers"`
	OrphanTestdata int `json:"orphan_testdata"`
	ExpiredTickets int `json:"expired_tickets"`
	ExpiredSunsets int `json:"expired_sunsets"`
}

type CensusReport struct {
	Schema     string            `json:"schema"`
	OK         bool              `json:"ok"`
	Verdict    string            `json:"verdict"`
	Reason     string            `json:"reason"`
	Root       string            `json:"root"`
	PeerRoot   string            `json:"peer_root,omitempty"`
	Counts     CensusCounts      `json:"counts"`
	Candidates []CensusCandidate `json:"candidates"`
	Held       []CensusCandidate `json:"held"`
}

type DeleteOptions struct {
	Root              string   `json:"root"`
	PeerRoot          string   `json:"peer_root,omitempty"`
	AllowFrozenABI    bool     `json:"allow_frozen_abi,omitempty"`
	ForceReason       string   `json:"force_reason,omitempty"`
	DryRun            bool     `json:"dry_run,omitempty"`
	CleanupArchitest  bool     `json:"cleanup_architest,omitempty"`
	Verify            bool     `json:"verify,omitempty"`
	VerifyCmd         []string `json:"verify_cmd,omitempty"`
	RollbackOnFail    bool     `json:"rollback_on_fail,omitempty"`
	WitnessOut        string   `json:"witness_out,omitempty"`
	RecordTombstone   bool     `json:"record_tombstone,omitempty"`
	TombstoneRegistry string   `json:"tombstone_registry,omitempty"`
	Summary           string   `json:"summary,omitempty"`
	Reason            string   `json:"reason,omitempty"`
	Replacement       string   `json:"replacement,omitempty"`
	ReusableValue     string   `json:"reusable_value,omitempty"`
	References        []string `json:"references,omitempty"`
}

type DeletePlan struct {
	Targets       []string          `json:"targets"`
	Verdict       Verdict           `json:"verdict"`
	Blocked       bool              `json:"blocked"`
	Results       []CheckResult     `json:"results"`
	ContentHashes map[string]string `json:"content_hashes"`
	Companions    []CompanionSite   `json:"companions,omitempty"`
	RollbackCmd   string            `json:"rollback_cmd"`
}

type ApplyReceipt struct {
	Schema         string            `json:"schema"`
	DryRun         bool              `json:"dry_run"`
	Reachability   string            `json:"reachability"`
	BuildVet       string            `json:"build_vet"`
	Tests          string            `json:"tests"`
	RollbackCmd    string            `json:"rollback_cmd"`
	ContentHashes  map[string]string `json:"content_hashes"`
	RemovedFiles   []string          `json:"removed_files"`
	CompanionEdits []string          `json:"companion_edits,omitempty"`
	Timestamp      string            `json:"timestamp"`
}

type ArchiveOptions struct {
	Root              string    `json:"root"`
	PeerRoot          string    `json:"peer_root,omitempty"`
	ArchiveDir        string    `json:"archive_dir,omitempty"`
	TombstoneRegistry string    `json:"tombstone_registry,omitempty"`
	Reason            string    `json:"reason"`
	ForceReason       string    `json:"force_reason,omitempty"`
	LeaveTombstone    bool      `json:"leave_tombstone,omitempty"`
	ID                string    `json:"id,omitempty"`
	Now               time.Time `json:"now,omitempty"`
}

type ArchivedFile struct {
	OriginalPath string `json:"original_path"`
	ArchivedPath string `json:"archived_path"`
	SHA256       string `json:"sha256"`
	Size         int64  `json:"size"`
	Tombstone    bool   `json:"tombstone,omitempty"`
}

type ArchiveManifest struct {
	Schema      string         `json:"schema"`
	ID          string         `json:"id"`
	CreatedAt   string         `json:"created_at"`
	Reason      string         `json:"reason"`
	ForceReason string         `json:"force_reason,omitempty"`
	Files       []ArchivedFile `json:"files"`
	Restored    bool           `json:"restored,omitempty"`
	RestoredAt  string         `json:"restored_at,omitempty"`
}

type ArchiveIndexEntry struct {
	ID           string `json:"id"`
	CreatedAt    string `json:"created_at"`
	Reason       string `json:"reason"`
	ManifestPath string `json:"manifest_path"`
	FileCount    int    `json:"file_count"`
	Restored     bool   `json:"restored,omitempty"`
	RestoredAt   string `json:"restored_at,omitempty"`
}

type ArchiveIndex struct {
	Schema  string              `json:"schema"`
	Entries []ArchiveIndexEntry `json:"entries"`
}

type RestoreOptions struct {
	Root       string    `json:"root"`
	ArchiveDir string    `json:"archive_dir,omitempty"`
	Overwrite  bool      `json:"overwrite,omitempty"`
	Now        time.Time `json:"now,omitempty"`
}

type RestoreResult struct {
	ID            string   `json:"id"`
	RestoredFiles []string `json:"restored_files"`
	RestoredAt    string   `json:"restored_at"`
}

type SunsetOptions struct {
	Root        string `json:"root"`
	Registry    string `json:"registry,omitempty"`
	Target      string `json:"target"`
	Owner       string `json:"owner"`
	Until       string `json:"until"`
	Replacement string `json:"replacement,omitempty"`
	Reason      string `json:"reason,omitempty"`
	Stamp       bool   `json:"stamp,omitempty"`
}

type SunsetEntry struct {
	Target      string `json:"target"`
	Owner       string `json:"owner"`
	Until       string `json:"until"`
	Replacement string `json:"replacement,omitempty"`
	Reason      string `json:"reason,omitempty"`
	Stamped     bool   `json:"stamped,omitempty"`
}

type SunsetRegistry struct {
	Schema  string        `json:"schema"`
	Entries []SunsetEntry `json:"entries"`
}

type TombstoneOptions struct {
	Root             string    `json:"root"`
	Registry         string    `json:"registry,omitempty"`
	MarkdownOut      string    `json:"markdown_out,omitempty"`
	NoRenderMarkdown bool      `json:"no_render_markdown,omitempty"`
	ID               string    `json:"id,omitempty"`
	Target           string    `json:"target"`
	Kind             string    `json:"kind,omitempty"`
	Date             string    `json:"date,omitempty"`
	Commit           string    `json:"commit,omitempty"`
	ParentCommit     string    `json:"parent_commit,omitempty"`
	Summary          string    `json:"summary"`
	Reason           string    `json:"reason"`
	Replacement      string    `json:"replacement,omitempty"`
	ReusableValue    string    `json:"reusable_value,omitempty"`
	References       []string  `json:"references,omitempty"`
	RestoreCmd       string    `json:"restore_cmd,omitempty"`
	FilesCount       int       `json:"files_count,omitempty"`
	LinesRemoved     int       `json:"lines_removed,omitempty"`
	Now              time.Time `json:"now,omitempty"`
}

type TombstoneEntry struct {
	ID            string   `json:"id"`
	Target        string   `json:"target"`
	Kind          string   `json:"kind"`
	Date          string   `json:"date"`
	Commit        string   `json:"commit,omitempty"`
	ParentCommit  string   `json:"parent_commit,omitempty"`
	Summary       string   `json:"summary"`
	Reason        string   `json:"reason"`
	Replacement   string   `json:"replacement,omitempty"`
	References    []string `json:"references,omitempty"`
	ReusableValue string   `json:"reusable_value,omitempty"`
	RestoreCmd    string   `json:"restore_cmd"`
	FilesCount    int      `json:"files_count,omitempty"`
	LinesRemoved  int      `json:"lines_removed,omitempty"`
}

type TombstoneRegistry struct {
	Schema  string           `json:"schema"`
	Entries []TombstoneEntry `json:"entries"`
}
