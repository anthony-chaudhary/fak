package trajectory

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const qwenTopContributorConcentrationThreshold = 0.50

const (
	auditRepeatedFailureSemantics     = "actionable-identical-failed-action/2"
	auditRepeatedFailureNormalization = "per_session"
)

// AuditSchema versions every row emitted by the cross-harness efficiency audit.
const AuditSchema = "fak-trajectory-audit/1"

const (
	AuditSourceClaude      = "claude"
	AuditSourceCodex       = "codex"
	AuditSourceOpencode    = "opencode"
	AuditSourcePi          = "pi"
	AuditSourceAntigravity = "antigravity"
	AuditSourceDSH         = "dsh"
)

// AuditSource is one supported harness transcript root. RootLabel is safe to
// persist; Root may be machine-private and is never written to an artifact.
type AuditSource struct {
	Name      string
	Root      string
	RootLabel string
}

// ProgressReporter receives progress updates during transcript discovery and scanning.
type ProgressReporter interface {
	Report(current, total int, message string)
}

// ProgressFunc adapts a function to the ProgressReporter interface.
type ProgressFunc func(current, total int, message string)

// Report calls f(current, total, message).
func (f ProgressFunc) Report(current, total int, message string) {
	if f != nil {
		f(current, total, message)
	}
}

// NewProgressReporter creates a ProgressReporter that formats and writes bounded progress to w.
func NewProgressReporter(w io.Writer) ProgressReporter {
	if w == nil {
		return nil
	}
	return ProgressFunc(func(current, total int, message string) {
		if total > 0 {
			fmt.Fprintf(w, "trajectory audit: [%d/%d] %s\n", current, total, message)
		} else {
			fmt.Fprintf(w, "trajectory audit: %s\n", message)
		}
	})
}

// AuditOptions selects the transcript roots and comparison window.
type AuditOptions struct {
	Sources        []AuditSource
	Since          time.Duration
	Now            time.Time
	Baseline       *AuditSummaryRow
	SchemaBaseline *AuditSchemaBaseline
	// MinRecordCoveragePct enables quarantine of undecodable records. Zero is strict.
	MinRecordCoveragePct float64
	// UserContains keeps only transcripts whose user-authored prompts contain this case-insensitive literal. Tool output, system text, and injected context never select a transcript; there is no raw-byte fallback.
	UserContains string
	Context      context.Context
	Progress     ProgressReporter
}

// AuditTokens are the four disjoint, exact billing buckets normalized across
// harnesses. Codex's input_tokens includes its cached/cache-write subsets, so
// the Codex parser subtracts those exact fields before populating InputTokens.
type AuditTokens struct {
	InputTokens       int64 `json:"input_tokens"`
	OutputTokens      int64 `json:"output_tokens"`
	CacheCreateTokens int64 `json:"cache_create_tokens"`
	CacheReadTokens   int64 `json:"cache_read_tokens"`
}

func (t AuditTokens) inputTotal() int64 {
	return t.InputTokens + t.CacheCreateTokens + t.CacheReadTokens
}

func (t AuditTokens) accountedTotal() int64 {
	return t.inputTotal() + t.OutputTokens
}

func (t *AuditTokens) add(other AuditTokens) {
	t.InputTokens += other.InputTokens
	t.OutputTokens += other.OutputTokens
	t.CacheCreateTokens += other.CacheCreateTokens
	t.CacheReadTokens += other.CacheReadTokens
}

// AuditCodexCacheObservation keeps bounded per-request cache telemetry separate
// from cumulative accounting. The provider path is configuration provenance,
// not proof of where provider-side cache state physically resided.
type AuditCodexCacheObservation struct {
	TranscriptProducer               string `json:"transcript_producer"`
	ModelProvider                    string `json:"model_provider,omitempty"`
	ModelProviderSource              string `json:"model_provider_source"`
	LastTokenUsageCachedInputSamples int    `json:"last_token_usage_cached_input_samples"`
	LastTokenUsageCachedInputMin     *int64 `json:"last_token_usage_cached_input_min,omitempty"`
	LastTokenUsageCachedInputMax     *int64 `json:"last_token_usage_cached_input_max,omitempty"`
	PhysicalProviderCacheResidency   string `json:"physical_provider_cache_residency"`
	FakOwnedCacheCoverage            string `json:"fak_owned_cache_coverage"`
}

// AuditDenominatorRow is the denominator for one source parser. RecordTypes makes
// schema drift observable without treating harmless metadata records as usage;
// FixtureFilesExcluded makes narrowly classified fixture exclusions observable.
type AuditDenominatorRow struct {
	Schema                string         `json:"schema"`
	Kind                  string         `json:"kind"`
	Source                string         `json:"source"`
	Root                  string         `json:"root"`
	RootPresent           bool           `json:"root_present"`
	FilesDiscovered       int            `json:"files_discovered"`
	FilesScanned          int            `json:"files_scanned"`
	FilesMatched          int            `json:"files_matched,omitempty"`
	FixtureFilesExcluded  int            `json:"fixture_files_excluded"`
	Records               int            `json:"records"`
	UsageRecordsSeen      int            `json:"usage_records_seen"`
	UsageRecordsExact     int            `json:"usage_records_exact"`
	UsageRecordsApplied   int            `json:"usage_records_applied"`
	DuplicateUsageRecords int            `json:"duplicate_usage_records"`
	RefusedRecords        int            `json:"refused_records"`
	RecordTypes           map[string]int `json:"record_types"`
	TokenSemantics        string         `json:"token_semantics"`
}

// AuditTranscriptRow is one queryable, content-free transcript rollup.
type AuditTranscriptRow struct {
	Schema                           string                        `json:"schema"`
	Kind                             string                        `json:"kind"`
	Source                           string                        `json:"source"`
	TranscriptID                     string                        `json:"session_id"`
	SourcePath                       string                        `json:"source_path"`
	Models                           []string                      `json:"models"`
	BuildIdentities                  []AuditBuildIdentity          `json:"build_identities"`
	Tokens                           AuditTokens                   `json:"tokens"`
	CodexCache                       *AuditCodexCacheObservation   `json:"codex_cache,omitempty"`
	CompactionEvents                 []AuditCompactionEvent        `json:"compaction_events,omitempty"`
	ToolCalls                        int                           `json:"tool_calls"`
	ToolErrors                       int                           `json:"tool_errors"`
	ToolErrorsBenignNegative         int                           `json:"tool_errors_benign_negative"`
	Distribution                     []AuditDistributionRow        `json:"distribution,omitempty"`
	ToolDistribution                 []AuditDistributionRow        `json:"tool_distribution,omitempty"`
	ToolResults                      []AuditToolResultRow          `json:"tool_results,omitempty"`
	StorageDistribution              []AuditStorageRow             `json:"storage_distribution,omitempty"`
	UnknownExemplars                 AuditUnknownExemplarReservoir `json:"unknown_exemplars"`
	RepeatedFailures                 int                           `json:"repeated_failures"`
	ExpectedWaitTimeouts             int                           `json:"expected_wait_timeouts"`
	MutationChurn                    int                           `json:"mutation_churn"`
	MutationChurnEvents              []QwenMutationChurn           `json:"mutation_churn_events,omitempty"`
	HookP95MS                        *int64                        `json:"hook_p95_ms"`
	UsageRecords                     int                           `json:"usage_records"`
	SourcePaths                      []string                      `json:"source_paths,omitempty"`
	TerminalFailures                 int                           `json:"terminal_failures,omitempty"`
	TerminalFailureClasses           map[string]int                `json:"terminal_failure_classes,omitempty"`
	TerminalStallSeconds             int64                         `json:"terminal_stall_seconds,omitempty"`
	TerminalStallDurationBuckets     map[string]int                `json:"terminal_stall_duration_buckets,omitempty"`
	DegenerateCycles                 int                           `json:"degenerate_cycles"`
	DegenerateCycleExemplars         []AuditDegenerateCycle        `json:"degenerate_cycle_exemplars,omitempty"`
	AntigravityBackgroundedCommands  int                           `json:"antigravity_backgrounded_commands,omitempty"`
	AntigravityManageTaskStatusCalls int                           `json:"antigravity_manage_task_status_calls,omitempty"`
	AntigravityStaleBannerHits       int                           `json:"antigravity_stale_banner_hits,omitempty"`
	AntigravitySpillOutputReads      int                           `json:"antigravity_spill_output_reads,omitempty"`
	AntigravityPlannerTurns          int                           `json:"antigravity_planner_turns,omitempty"`
	AntigravityCheckpointCount       int                           `json:"antigravity_checkpoint_count,omitempty"`
	AntigravitySubagentInheritCalls  int                           `json:"antigravity_subagent_inherit_calls,omitempty"`
	AntigravitySwarmShareBranchCalls int                           `json:"antigravity_swarm_share_branch_calls,omitempty"`
	AntigravityFindings              []IntegrityFinding            `json:"antigravity_findings,omitempty"`
	usageByID                        map[string]AuditTokens
	failureCounts                    map[string]int
	schemaShapes                     map[string]auditShapeSet
	fragmentDigest                   string
	fragmentDigests                  map[string]struct{}
	integrityFindings                []IntegrityFinding
}

// AuditBottleneckRow ranks sessions by exact accounted tokens. DominantBucket
// explains the largest token component without fabricating a cross-vendor price.
type AuditBottleneckRow struct {
	Schema          string   `json:"schema"`
	Kind            string   `json:"kind"`
	Rank            int      `json:"rank"`
	Source          string   `json:"source"`
	TranscriptID    string   `json:"session_id"`
	SourcePath      string   `json:"source_path"`
	SourcePaths     []string `json:"source_paths,omitempty"`
	AccountedTokens int64    `json:"accounted_tokens"`
	DominantBucket  string   `json:"dominant_bucket"`
	DominantTokens  int64    `json:"dominant_tokens"`
}

// AuditSummaryRow is the machine-wide exact rollup and baseline input.
type AuditSummaryRow struct {
	Schema                              string                        `json:"schema"`
	Kind                                string                        `json:"kind"`
	Sources                             int                           `json:"sources"`
	Transcripts                         int                           `json:"sessions"`
	RawFragments                        int                           `json:"raw_fragments"`
	CanonicalTranscripts                int                           `json:"canonical_transcripts"`
	FilesDiscovered                     int                           `json:"files_discovered"`
	FilesScanned                        int                           `json:"files_scanned"`
	FixtureFilesExcluded                int                           `json:"fixture_files_excluded"`
	FilesMatched                        int                           `json:"files_matched,omitempty"`
	Records                             int                           `json:"records"`
	UsageRecordsExact                   int                           `json:"usage_records_exact"`
	RefusedRecords                      int                           `json:"refused_records"`
	RecordCoverage                      *AuditRecordCoverage          `json:"record_coverage,omitempty"`
	Tokens                              AuditTokens                   `json:"tokens"`
	InputOutputRatio                    *float64                      `json:"input_output_ratio"`
	PromptWriteFraction                 *float64                      `json:"prompt_write_fraction"`
	RepeatedFailures                    int                           `json:"repeated_failures"`
	RepeatedFailuresPerSession          *float64                      `json:"repeated_failures_per_session"`
	RepeatedFailureSemantics            string                        `json:"repeated_failure_semantics"`
	RepeatedFailureNormalization        string                        `json:"repeated_failure_normalization"`
	DegenerateCycles                    int                           `json:"degenerate_cycles"`
	ExpectedWaitTimeouts                int                           `json:"expected_wait_timeouts"`
	MutationChurn                       int                           `json:"mutation_churn"`
	HookP95MS                           *int64                        `json:"hook_p95_ms"`
	DistinctTranscripts                 int                           `json:"distinct_transcripts"`
	DuplicateFragments                  int                           `json:"duplicate_fragments"`
	EmptyUsageFiles                     int                           `json:"empty_usage_files"`
	ToolCalls                           int                           `json:"tool_calls"`
	ToolErrors                          int                           `json:"tool_errors"`
	ToolErrorsBenignNegative            int                           `json:"tool_errors_benign_negative"`
	DistributionUnit                    string                        `json:"distribution_unit"`
	DistributionProvenance              string                        `json:"distribution_provenance"`
	Distribution                        []AuditDistributionRow        `json:"distribution,omitempty"`
	ToolDistribution                    []AuditDistributionRow        `json:"tool_distribution,omitempty"`
	ToolResults                         []AuditToolResultRow          `json:"tool_results,omitempty"`
	StorageUnit                         string                        `json:"storage_unit"`
	StorageDistribution                 []AuditStorageRow             `json:"storage_distribution,omitempty"`
	UnknownExemplars                    AuditUnknownExemplarReservoir `json:"unknown_exemplars"`
	ToolErrorFraction                   *float64                      `json:"tool_error_fraction"`
	TopTenTokenFraction                 *float64                      `json:"top_ten_token_fraction"`
	QwenTopContributor                  *string                       `json:"qwen_top_contributor"`
	QwenTopContributorTokens            *int64                        `json:"qwen_top_contributor_tokens"`
	QwenTotalTokens                     *int64                        `json:"qwen_total_tokens"`
	QwenTopContributorTokenFraction     *float64                      `json:"qwen_top_contributor_token_fraction"`
	QwenTokenConcentrationThreshold     float64                       `json:"qwen_token_concentration_threshold"`
	QwenTopContributorTokenConcentrated *bool                         `json:"qwen_top_contributor_token_concentrated"`
	TerminalFailures                    int                           `json:"terminal_failures,omitempty"`
	TerminalFailureClasses              map[string]int                `json:"terminal_failure_classes,omitempty"`
	TerminalStallDurationBuckets        map[string]int                `json:"terminal_stall_duration_buckets,omitempty"`
	AntigravityBackgroundedCommands     int                           `json:"antigravity_backgrounded_commands,omitempty"`
	AntigravityManageTaskStatusCalls    int                           `json:"antigravity_manage_task_status_calls,omitempty"`
	AntigravityStaleBannerHits          int                           `json:"antigravity_stale_banner_hits,omitempty"`
	AntigravitySpillOutputReads         int                           `json:"antigravity_spill_output_reads,omitempty"`
	AntigravityPlannerTurns             int                           `json:"antigravity_planner_turns,omitempty"`
	AntigravityCheckpointCount          int                           `json:"antigravity_checkpoint_count,omitempty"`
	AntigravitySubagentInheritCalls     int                           `json:"antigravity_subagent_inherit_calls,omitempty"`
	AntigravitySwarmShareBranchCalls    int                           `json:"antigravity_swarm_share_branch_calls,omitempty"`
	Integrity                           *IntegritySummary             `json:"integrity,omitempty"`
}

// AuditDeltaRow compares one higher-is-worse metric with a prior summary.
type AuditDeltaRow struct {
	Schema               string   `json:"schema"`
	Kind                 string   `json:"kind"`
	Metric               string   `json:"metric"`
	Current              *float64 `json:"current"`
	Baseline             *float64 `json:"baseline"`
	Delta                *float64 `json:"delta"`
	RawCurrent           *int     `json:"raw_current,omitempty"`
	RawBaseline          *int     `json:"raw_baseline,omitempty"`
	CurrentExposure      *int     `json:"current_exposure,omitempty"`
	BaselineExposure     *int     `json:"baseline_exposure,omitempty"`
	Normalization        string   `json:"normalization,omitempty"`
	RawComparable        *bool    `json:"raw_comparable,omitempty"`
	NormalizedCurrent    *float64 `json:"normalized_current,omitempty"`
	NormalizedBaseline   *float64 `json:"normalized_baseline,omitempty"`
	NormalizedDelta      *float64 `json:"normalized_delta,omitempty"`
	NormalizedComparable *bool    `json:"normalized_comparable,omitempty"`
	NormalizedRegression *bool    `json:"normalized_regression,omitempty"`
	Comparable           bool     `json:"comparable"`
	ComparabilityStatus  string   `json:"comparability_status"`
	ComparabilityReason  string   `json:"comparability_reason,omitempty"`
	Regression           bool     `json:"regression"`
}

// AuditRefusalRow names source coverage or a transcript shape the parser refused to estimate.
type AuditRefusalRow struct {
	Schema     string `json:"schema"`
	Kind       string `json:"kind"`
	Source     string `json:"source"`
	SourcePath string `json:"source_path"`
	Line       int    `json:"line"`
	Code       string `json:"code"`
	Detail     string `json:"detail"`
}

// AuditCorpusRow binds snapshot-backed output to the verified, content-addressed
// input corpus. It is absent for ordinary live audits, preserving their bytes.
type AuditCorpusRow struct {
	Schema       string `json:"schema"`
	Kind         string `json:"kind"`
	CorpusSchema string `json:"corpus_schema"`
	Digest       string `json:"corpus_digest"`
	Verified     bool   `json:"verified"`
	Files        int    `json:"files"`
	Bytes        int64  `json:"bytes"`
}

// AuditResult is the complete versioned artifact before rendering.
type AuditConclusionStatus struct {
	BroadEfficiencySupported bool `json:"broad_efficiency_supported"`
	RefusalCount             int  `json:"refusal_count"`
	SchemaDriftCount         int  `json:"schema_drift_count"`
	BreakingSchemaDrift      int  `json:"breaking_schema_drift"`
}

type AuditResult struct {
	Corpus            *AuditCorpusRow       `json:"corpus,omitempty"`
	ConclusionStatus  AuditConclusionStatus `json:"conclusion_status"`
	Summary           AuditSummaryRow
	Denominators      []AuditDenominatorRow
	Transcripts       []AuditTranscriptRow
	Bottlenecks       []AuditBottleneckRow
	Baseline          []AuditDeltaRow
	EventSchemas      []AuditEventSchemaRow `json:"event_schemas,omitempty"`
	SchemaDrift       []AuditSchemaDriftRow `json:"schema_drift,omitempty"`
	Refusals          []AuditRefusalRow     `json:"refusals,omitempty"`
	ToolErrorFamilies []QwenToolErrorFamily `json:"tool_error_families,omitempty"`
	Integrity         *IntegritySummary     `json:"integrity,omitempty"`
	Partial           bool                  `json:"partial,omitempty"`
}

// DefaultAuditSources discovers the supported harness homes.
func DefaultAuditSources() []AuditSource {
	home, _ := os.UserHomeDir()
	claudeHome := strings.TrimSpace(os.Getenv("CLAUDE_CONFIG_DIR"))
	if claudeHome == "" {
		claudeHome = filepath.Join(home, ".claude")
	}
	codexHome := strings.TrimSpace(os.Getenv("CODEX_HOME"))
	if codexHome == "" {
		codexHome = filepath.Join(home, ".codex")
	}
	opencodeHome := strings.TrimSpace(os.Getenv("OPENCODE_HOME"))
	if opencodeHome == "" {
		if xdg := strings.TrimSpace(os.Getenv("XDG_DATA_HOME")); xdg != "" {
			opencodeHome = filepath.Join(xdg, "opencode")
		} else {
			opencodeHome = filepath.Join(home, ".local", "share", "opencode")
		}
	}
	dshRoot := strings.TrimSpace(os.Getenv("DSH_SESSION_ROOT"))
	if dshRoot == "" {
		dshHome := strings.TrimSpace(os.Getenv("DSH_HOME"))
		if dshHome == "" {
			dshHome = filepath.Join(home, ".dsh")
		}
		dshRoot = filepath.Join(dshHome, "sessions")
	}
	antigravityRoot := strings.TrimSpace(os.Getenv("ANTIGRAVITY_BRAIN_ROOT"))
	if antigravityRoot == "" {
		antigravityRoot = filepath.Join(home, ".gemini", "antigravity", "brain")
	}
	return []AuditSource{
		{Name: AuditSourceClaude, Root: filepath.Join(claudeHome, "projects"), RootLabel: "claude/projects"},
		{Name: AuditSourceCodex, Root: filepath.Join(codexHome, "sessions"), RootLabel: "codex/sessions"},
		{Name: AuditSourceOpencode, Root: opencodeHome, RootLabel: "opencode/storage"},
		{Name: AuditSourceDSH, Root: dshRoot, RootLabel: "dsh/sessions"},
		{Name: AuditSourceAntigravity, Root: antigravityRoot, RootLabel: "antigravity/brain"},
	}
}

const (
	AuditRecordCoverageComplete  = "COMPLETE"
	AuditRecordCoverageDegraded  = "DEGRADED_COVERAGE"
	AuditRecordCoverageNoVerdict = "NO_VERDICT"
)

// AuditRecordCoverage accounts for scanned records and their decoding outcomes.
// Schema or aggregate refusals block a verdict independently of decoding coverage.
type AuditRecordCoverage struct {
	ParsedRecords  int      `json:"parsed_records"`
	RefusedRecords int      `json:"refused_records"`
	CoveragePct    *float64 `json:"coverage_pct"`
	FloorPct       float64  `json:"coverage_floor_pct"`
	Verdict        string   `json:"coverage_verdict"`
}

// RunAudit returns a deterministic rollup over the selected transcript roots.
func RunAudit(opts AuditOptions) (AuditResult, error) {
	if !(opts.MinRecordCoveragePct >= 0 && opts.MinRecordCoveragePct <= 100) {
		return AuditResult{}, errors.New("trajectory audit: minimum record coverage must be between 0 and 100 percent")
	}
	if len(opts.Sources) == 0 {
		opts.Sources = DefaultAuditSources()
	}
	if opts.Now.IsZero() {
		opts.Now = time.Now()
	}
	ctx := opts.Context
	if ctx == nil {
		ctx = context.Background()
	}

	result := AuditResult{}
	allHookDurations := []int64{}
	allToolErrorEvents := []QwenToolErrorEvent{}
	var cancelErr error

	baseOffset := 0
	for _, source := range opts.Sources {
		if ctx.Err() != nil {
			cancelErr = ctx.Err()
			break
		}
		denominator, transcripts, refusals, hookDurations, toolErrorEvents, err := auditSource(source, opts, baseOffset)
		if err != nil {
			if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				cancelErr = err
				result.Denominators = append(result.Denominators, denominator)
				result.Transcripts = append(result.Transcripts, transcripts...)
				result.Refusals = append(result.Refusals, refusals...)
				allToolErrorEvents = append(allToolErrorEvents, toolErrorEvents...)
				allHookDurations = append(allHookDurations, hookDurations...)
				break
			}
			return AuditResult{}, err
		}
		result.Denominators = append(result.Denominators, denominator)
		result.Transcripts = append(result.Transcripts, transcripts...)
		result.Refusals = append(result.Refusals, refusals...)
		allToolErrorEvents = append(allToolErrorEvents, toolErrorEvents...)
		allHookDurations = append(allHookDurations, hookDurations...)
		baseOffset += denominator.FilesDiscovered
	}

	if cancelErr != nil && len(result.Denominators) == 0 {
		for _, source := range opts.Sources {
			result.Denominators = append(result.Denominators, AuditDenominatorRow{
				Schema: AuditSchema, Kind: "source_denominator", Source: source.Name,
				Root: source.RootLabel, RecordTypes: map[string]int{},
			})
		}
	}

	sort.Slice(result.Denominators, func(i, j int) bool {
		if result.Denominators[i].Source != result.Denominators[j].Source {
			return result.Denominators[i].Source < result.Denominators[j].Source
		}
		return result.Denominators[i].Root < result.Denominators[j].Root
	})
	sort.Slice(result.Transcripts, func(i, j int) bool {
		if result.Transcripts[i].Source != result.Transcripts[j].Source {
			return result.Transcripts[i].Source < result.Transcripts[j].Source
		}
		if result.Transcripts[i].TranscriptID != result.Transcripts[j].TranscriptID {
			return result.Transcripts[i].TranscriptID < result.Transcripts[j].TranscriptID
		}
		return result.Transcripts[i].SourcePath < result.Transcripts[j].SourcePath
	})
	canonical, canonicalRefusals := canonicalAuditTranscripts(result.Transcripts)
	result.Refusals = append(result.Refusals, canonicalRefusals...)
	sort.Slice(result.Refusals, func(i, j int) bool {
		a, b := result.Refusals[i], result.Refusals[j]
		if a.Source != b.Source {
			return a.Source < b.Source
		}
		if a.SourcePath != b.SourcePath {
			return a.SourcePath < b.SourcePath
		}
		if a.Line != b.Line {
			return a.Line < b.Line
		}
		return a.Code < b.Code
	})
	addAuditCanonicalRefusalDenominators(result.Denominators, canonicalRefusals)
	result.Summary = summarizeAudit(result.Denominators, canonical, allHookDurations)
	result.Integrity = result.Summary.Integrity
	result.Summary.RefusedRecords = len(result.Refusals)
	if opts.MinRecordCoveragePct > 0 {
		result.Summary.RecordCoverage = auditRecordCoverage(result.Summary.Records, result.Refusals, opts.MinRecordCoveragePct, cancelErr != nil)
	}
	result.Summary.RawFragments = len(result.Transcripts)
	result.Summary.CanonicalTranscripts = len(canonical)
	result.Bottlenecks = rankAuditBottlenecks(canonical)
	result.ToolErrorFamilies = rankQwenToolErrorFamilies(allToolErrorEvents)
	if opts.Baseline != nil {
		result.Baseline = auditBaselineDeltas(result.Summary, *opts.Baseline)
	}
	currentSchema := auditCurrentSchemaEvents(result.Transcripts)
	for _, event := range currentSchema {
		result.EventSchemas = append(result.EventSchemas, AuditEventSchemaRow{Schema: AuditSchema, Kind: "event_schema", AuditSchemaEvent: event})
	}
	schemaBaseline := opts.SchemaBaseline
	if schemaBaseline == nil {
		loaded, err := DefaultAuditSchemaBaseline()
		if err != nil {
			return AuditResult{}, err
		}
		schemaBaseline = &loaded
	}
	result.SchemaDrift = compareAuditSchema(currentSchema, auditSchemaBaselineForPresentSources(*schemaBaseline, result.Denominators))
	breakingSchemaDrift := 0
	for _, row := range result.SchemaDrift {
		if row.Compatibility == "breaking" {
			breakingSchemaDrift++
		}
	}
	result.ConclusionStatus = AuditConclusionStatus{
		BroadEfficiencySupported: len(result.Refusals) == 0 && (result.Summary.RecordCoverage == nil || result.Summary.RecordCoverage.Verdict == AuditRecordCoverageComplete),
		RefusalCount:             len(result.Refusals),
		SchemaDriftCount:         len(result.SchemaDrift),
		BreakingSchemaDrift:      breakingSchemaDrift,
	}

	if cancelErr != nil {
		result.Partial = true
		return result, cancelErr
	}
	return result, nil
}

func auditRecordCoverage(records int, refusals []AuditRefusalRow, floorPct float64, partial bool) *AuditRecordCoverage {
	coverage := &AuditRecordCoverage{FloorPct: floorPct, Verdict: AuditRecordCoverageNoVerdict}
	blocked := partial
	for _, refusal := range refusals {
		switch refusal.Code {
		case "malformed_json":
			coverage.RefusedRecords++
		case "line_too_large":
			coverage.RefusedRecords++
			blocked = true
		default:
			blocked = true
		}
	}
	coverage.ParsedRecords = records - coverage.RefusedRecords
	if records == 0 {
		return coverage
	}
	percent := 100 * float64(coverage.ParsedRecords) / float64(records)
	coverage.CoveragePct = &percent
	if blocked || coverage.ParsedRecords == 0 || percent < floorPct {
		return coverage
	}
	coverage.Verdict = AuditRecordCoverageComplete
	if coverage.RefusedRecords > 0 {
		coverage.Verdict = AuditRecordCoverageDegraded
	}
	return coverage
}

// RunAuditWithContext returns a deterministic rollup over the selected transcript roots respecting ctx.
func RunAuditWithContext(ctx context.Context, opts AuditOptions) (AuditResult, error) {
	opts.Context = ctx
	return RunAudit(opts)
}

func addAuditCanonicalRefusalDenominators(denominators []AuditDenominatorRow, refusals []AuditRefusalRow) {
	for _, refusal := range refusals {
		for i := range denominators {
			if denominators[i].Source == refusal.Source {
				denominators[i].RefusedRecords++
				break
			}
		}
	}
}

var auditScanHook func(stage string, path string)

type auditSourceResult struct {
	denominator     AuditDenominatorRow
	transcripts     []AuditTranscriptRow
	refusals        []AuditRefusalRow
	hookDurations   []int64
	toolErrorEvents []QwenToolErrorEvent
}

func (r auditSourceResult) clone() auditSourceResult {
	c := auditSourceResult{
		denominator: r.denominator,
	}
	if r.denominator.RecordTypes != nil {
		c.denominator.RecordTypes = make(map[string]int, len(r.denominator.RecordTypes))
		for k, v := range r.denominator.RecordTypes {
			c.denominator.RecordTypes[k] = v
		}
	}
	if r.transcripts != nil {
		c.transcripts = make([]AuditTranscriptRow, len(r.transcripts))
		for i, tr := range r.transcripts {
			c.transcripts[i] = tr.clone()
		}
	}
	if r.refusals != nil {
		c.refusals = append([]AuditRefusalRow(nil), r.refusals...)
	}
	if r.hookDurations != nil {
		c.hookDurations = append([]int64(nil), r.hookDurations...)
	}
	if r.toolErrorEvents != nil {
		c.toolErrorEvents = append([]QwenToolErrorEvent(nil), r.toolErrorEvents...)
	}
	return c
}

func (t AuditTranscriptRow) clone() AuditTranscriptRow {
	c := t
	c.Models = append([]string(nil), t.Models...)
	c.BuildIdentities = append([]AuditBuildIdentity(nil), t.BuildIdentities...)
	if t.Distribution != nil {
		c.Distribution = make([]AuditDistributionRow, len(t.Distribution))
		for i, d := range t.Distribution {
			c.Distribution[i] = d
			c.Distribution[i].ExemplarIDs = append([]string(nil), d.ExemplarIDs...)
		}
	}
	if t.ToolDistribution != nil {
		c.ToolDistribution = make([]AuditDistributionRow, len(t.ToolDistribution))
		for i, d := range t.ToolDistribution {
			c.ToolDistribution[i] = d
			c.ToolDistribution[i].ExemplarIDs = append([]string(nil), d.ExemplarIDs...)
		}
	}
	c.ToolResults = append([]AuditToolResultRow(nil), t.ToolResults...)
	if t.StorageDistribution != nil {
		c.StorageDistribution = make([]AuditStorageRow, len(t.StorageDistribution))
		for i, s := range t.StorageDistribution {
			c.StorageDistribution[i] = s
			c.StorageDistribution[i].ExemplarIDs = append([]string(nil), s.ExemplarIDs...)
		}
	}
	c.MutationChurnEvents = append([]QwenMutationChurn(nil), t.MutationChurnEvents...)
	c.DegenerateCycleExemplars = append([]AuditDegenerateCycle(nil), t.DegenerateCycleExemplars...)
	c.AntigravityFindings = append([]IntegrityFinding(nil), t.AntigravityFindings...)
	c.integrityFindings = append([]IntegrityFinding(nil), t.integrityFindings...)
	c.SourcePaths = append([]string(nil), t.SourcePaths...)
	if t.TerminalFailureClasses != nil {
		c.TerminalFailureClasses = make(map[string]int, len(t.TerminalFailureClasses))
		for k, v := range t.TerminalFailureClasses {
			c.TerminalFailureClasses[k] = v
		}
	}
	if t.TerminalStallDurationBuckets != nil {
		c.TerminalStallDurationBuckets = make(map[string]int, len(t.TerminalStallDurationBuckets))
		for k, v := range t.TerminalStallDurationBuckets {
			c.TerminalStallDurationBuckets[k] = v
		}
	}
	c.usageByID = cloneAuditUsage(t.usageByID)
	c.failureCounts = cloneAuditFailureCounts(t.failureCounts)
	if t.fragmentDigests != nil {
		c.fragmentDigests = make(map[string]struct{}, len(t.fragmentDigests))
		for k := range t.fragmentDigests {
			c.fragmentDigests[k] = struct{}{}
		}
	}
	return c
}

type auditSourceFlight struct {
	done chan struct{}
	val  auditSourceResult
	err  error

	mu        sync.Mutex
	reporters []ProgressReporter
}

func (f *auditSourceFlight) addReporter(r ProgressReporter) {
	if r == nil {
		return
	}
	f.mu.Lock()
	f.reporters = append(f.reporters, r)
	f.mu.Unlock()
}

func (f *auditSourceFlight) report(current, total int, msg string) {
	f.mu.Lock()
	reps := append([]ProgressReporter(nil), f.reporters...)
	f.mu.Unlock()
	for _, r := range reps {
		if r != nil {
			r.Report(current, total, msg)
		}
	}
}

type auditFlightGroup struct {
	mu        sync.Mutex
	m         map[string]*auditSourceFlight
	coalesced atomic.Int64
	executed  atomic.Int64
}

var defaultAuditFlightGroup = &auditFlightGroup{
	m: make(map[string]*auditSourceFlight),
}

// AuditSingleflightStats returns the count of executed and coalesced singleflight audit scans.
func AuditSingleflightStats() (executed, coalesced int64) {
	return defaultAuditFlightGroup.executed.Load(), defaultAuditFlightGroup.coalesced.Load()
}

// ResetAuditSingleflightStats resets the singleflight execution and coalesced counters.
func ResetAuditSingleflightStats() {
	defaultAuditFlightGroup.executed.Store(0)
	defaultAuditFlightGroup.coalesced.Store(0)
}

func auditSourceKey(source AuditSource, opts AuditOptions) string {
	var cutoff int64
	if opts.Since > 0 {
		if opts.Now.IsZero() {
			cutoff = time.Now().Add(-opts.Since).Truncate(time.Second).UnixNano()
		} else {
			cutoff = opts.Now.Add(-opts.Since).Truncate(time.Second).UnixNano()
		}
	}
	cleanRoot := filepath.Clean(source.Root)
	if abs, err := filepath.Abs(cleanRoot); err == nil {
		cleanRoot = abs
	}
	return fmt.Sprintf("%s\x00%s\x00%d\x00%d\x00%s",
		source.Name, cleanRoot, opts.Since, cutoff, strings.ToLower(opts.UserContains))
}

func auditSource(source AuditSource, opts AuditOptions, baseOffset int) (AuditDenominatorRow, []AuditTranscriptRow, []AuditRefusalRow, []int64, []QwenToolErrorEvent, error) {
	key := auditSourceKey(source, opts)
	ctx := opts.Context
	if ctx == nil {
		ctx = context.Background()
	}

	g := defaultAuditFlightGroup
	g.mu.Lock()
	if g.m == nil {
		g.m = make(map[string]*auditSourceFlight)
	}
	if flight, ok := g.m[key]; ok {
		g.coalesced.Add(1)
		flight.addReporter(opts.Progress)
		g.mu.Unlock()

		select {
		case <-ctx.Done():
			return AuditDenominatorRow{
				Schema: AuditSchema, Kind: "source_denominator", Source: source.Name,
				Root: source.RootLabel, RecordTypes: map[string]int{},
			}, nil, nil, nil, nil, ctx.Err()
		case <-flight.done:
			val := flight.val.clone()
			return val.denominator, val.transcripts, val.refusals, val.hookDurations, val.toolErrorEvents, flight.err
		}
	}

	flight := &auditSourceFlight{
		done: make(chan struct{}),
	}
	flight.addReporter(opts.Progress)
	g.m[key] = flight
	g.executed.Add(1)
	g.mu.Unlock()

	defer func() {
		g.mu.Lock()
		delete(g.m, key)
		g.mu.Unlock()
		close(flight.done)
	}()

	res, err := doAuditSource(ctx, source, opts, flight, baseOffset)
	flight.val = res
	flight.err = err
	cloned := res.clone()
	return cloned.denominator, cloned.transcripts, cloned.refusals, cloned.hookDurations, cloned.toolErrorEvents, err
}

func doAuditSource(ctx context.Context, source AuditSource, opts AuditOptions, flight *auditSourceFlight, baseOffset int) (auditSourceResult, error) {
	res := auditSourceResult{
		denominator: AuditDenominatorRow{
			Schema: AuditSchema, Kind: "source_denominator", Source: source.Name,
			Root: source.RootLabel, RecordTypes: map[string]int{},
		},
	}
	switch source.Name {
	case AuditSourceClaude:
		res.denominator.TokenSemantics = "message usage buckets are disjoint; duplicate message ids are counted once"
	case AuditSourceCodex:
		res.denominator.TokenSemantics = "final cumulative input per segment; only a versioned task_started boundary may begin a segment after a decrease; cached/cache-write subsets remain exact subtraction"
	case AuditSourceOpencode:
		return doAuditOpenCode(ctx, source, opts, res)
	case AuditSourcePi:
		res.denominator.TokenSemantics = "per-assistant-turn usage buckets are disjoint (input excludes cacheRead/cacheWrite); duplicate message ids are counted once"
	case AuditSourceAntigravity:
		res.denominator.TokenSemantics = "antigravity_per_step_disjoint_input_cache_read_output"
	case AuditSourceDSH:
		res.denominator.TokenSemantics = "per-step assistant usage buckets are disjoint; unknown DSH format versions or shapes refuse with TRAJECTORY_SCHEMA_REFUSED"
	default:
		return res, fmt.Errorf("trajectory audit: source %q has no parser", source.Name)
	}

	if err := ctx.Err(); err != nil {
		return res, err
	}

	info, err := os.Stat(source.Root)
	if err != nil {
		if os.IsNotExist(err) {
			return res, nil
		}
		return res, fmt.Errorf("trajectory audit: stat %s root: %w", source.Name, err)
	}
	if !info.IsDir() {
		return res, fmt.Errorf("trajectory audit: %s root is not a directory", source.Name)
	}
	res.denominator.RootPresent = true

	if flight != nil {
		flight.report(baseOffset, baseOffset, fmt.Sprintf("discovering %s transcripts in %s", source.Name, source.RootLabel))
	}
	if auditScanHook != nil {
		auditScanHook("discover", source.Root)
	}

	var files []string
	walkCount := 0
	err = filepath.WalkDir(source.Root, func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if !entry.IsDir() && strings.EqualFold(filepath.Ext(entry.Name()), ".jsonl") {
			if source.Name == AuditSourceAntigravity {
				slashed := filepath.ToSlash(path)
				if !strings.HasSuffix(slashed, "/.system_generated/logs/transcript.jsonl") {
					return nil
				}
			}
			files = append(files, path)
			walkCount++
			if walkCount%100 == 0 && flight != nil {
				flight.report(baseOffset, baseOffset, fmt.Sprintf("discovering %s transcripts: %d files found", source.Name, walkCount))
			}
		}
		return nil
	})
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			sort.Strings(files)
			res.denominator.FilesDiscovered = len(files)
			return res, err
		}
		return res, fmt.Errorf("trajectory audit: discover %s transcripts: %w", source.Name, err)
	}
	sort.Strings(files)
	res.denominator.FilesDiscovered = len(files)

	totalFiles := len(files)
	if flight != nil {
		flight.report(baseOffset, baseOffset+totalFiles, fmt.Sprintf("discovered %d %s transcripts in %s", totalFiles, source.Name, source.RootLabel))
	}

	var transcripts []AuditTranscriptRow
	var refusals []AuditRefusalRow
	var hookDurations []int64
	var toolErrorEvents []QwenToolErrorEvent
	sideChannelFragments := map[string]struct{}{}
	step := totalFiles / 100
	if step < 1 {
		step = 1
	}

	for i, path := range files {
		if ctx.Err() != nil {
			break
		}
		if auditScanHook != nil {
			auditScanHook("file", path)
		}
		currentProgress := baseOffset + i + 1
		totalProgress := baseOffset + totalFiles
		if (i+1)%step == 0 || i == totalFiles-1 {
			if flight != nil {
				flight.report(currentProgress, totalProgress, fmt.Sprintf("auditing %s transcript %d/%d: %s", source.Name, i+1, totalFiles, filepath.Base(path)))
			}
		}

		if opts.Since > 0 {
			stat, statErr := os.Stat(path)
			if statErr != nil {
				return res, fmt.Errorf("trajectory audit: stat transcript: %w", statErr)
			}
			if stat.ModTime().Before(opts.Now.Add(-opts.Since)) {
				continue
			}
		}
		rel, relErr := filepath.Rel(source.Root, path)
		if relErr != nil {
			return res, fmt.Errorf("trajectory audit: relativize transcript: %w", relErr)
		}
		rel = filepath.ToSlash(rel)
		if opts.UserContains != "" {
			matched, matchErr := auditFileUserContains(path, opts.UserContains)
			if matchErr != nil {
				return res, matchErr
			}
			if !matched {
				continue
			}
			res.denominator.FilesMatched++
		}
		if source.Name == AuditSourceClaude && auditIsClaudePytestFixture(path, rel) {
			res.denominator.FixtureFilesExcluded++
			continue
		}
		var (
			row            AuditTranscriptRow
			fileRefusals   []AuditRefusalRow
			fileHooks      []int64
			fileToolErrors []QwenToolErrorEvent
			parseErr       error
		)
		if source.Name == AuditSourceDSH {
			row, fileRefusals, fileHooks, fileToolErrors, parseErr = parseDSHAuditFile(path, rel, &res.denominator)
		} else {
			row, fileRefusals, fileHooks, fileToolErrors, parseErr = parseAuditFile(source.Name, path, rel, &res.denominator)
		}
		if parseErr != nil {
			return res, parseErr
		}
		res.denominator.FilesScanned++
		transcripts = append(transcripts, row)
		refusals = append(refusals, fileRefusals...)
		sideChannelKey := row.TranscriptID + "\x00" + row.fragmentDigest
		_, duplicateFragment := sideChannelFragments[sideChannelKey]
		duplicateFragment = duplicateFragment && row.fragmentDigest != ""
		if !duplicateFragment {
			hookDurations = append(hookDurations, fileHooks...)
			toolErrorEvents = append(toolErrorEvents, fileToolErrors...)
			if row.fragmentDigest != "" {
				sideChannelFragments[sideChannelKey] = struct{}{}
			}
		}
	}

	res.transcripts = transcripts
	res.refusals = refusals
	res.hookDurations = hookDurations
	res.toolErrorEvents = toolErrorEvents

	if ctx.Err() != nil {
		return res, ctx.Err()
	}
	return res, nil
}

func auditFileUserContains(path, needle string) (bool, error) {
	file, err := os.Open(path)
	if err != nil {
		return false, fmt.Errorf("trajectory audit: open transcript for --user-contains: %w", err)
	}
	defer file.Close()

	needle = strings.ToLower(needle)
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for scanner.Scan() {
		var record map[string]any
		decoder := json.NewDecoder(strings.NewReader(scanner.Text()))
		if decoder.Decode(&record) != nil {
			continue
		}
		if strings.Contains(strings.ToLower(auditUserText(record)), needle) {
			return true, nil
		}
	}
	if err := scanner.Err(); err != nil {
		return false, fmt.Errorf("trajectory audit: scan transcript for --user-contains: %w", err)
	}
	return false, nil
}

func auditUserText(record map[string]any) string {
	kind, _ := record["type"].(string)
	switch kind {
	case "user": // Claude transcript row.
		message, _ := record["message"].(map[string]any)
		if role, _ := message["role"].(string); role == "user" {
			return auditText(message["content"])
		}
	case "response_item": // Codex transcript row.
		payload, _ := record["payload"].(map[string]any)
		if itemType, _ := payload["type"].(string); itemType == "message" {
			if role, _ := payload["role"].(string); role == "user" {
				return auditCodexUserText(payload["content"])
			}
		}
	case "message": // Pi transcript row.
		message, _ := record["message"].(map[string]any)
		if role, _ := message["role"].(string); role == "user" {
			text := piContentText(message["content"])
			if auditPiSyntheticUserText(text) {
				return ""
			}
			return text
		}
	case "USER_INPUT": // Antigravity transcript row.
		if src, _ := record["source"].(string); src == "USER_EXPLICIT" {
			return auditText(record["content"])
		}
	}
	return ""
}

func auditCodexUserText(content any) string {
	parts, ok := content.([]any)
	if !ok {
		text := auditText(content)
		if auditCodexInjectedUserEnvelope(text) {
			return ""
		}
		return text
	}
	var builder strings.Builder
	for _, part := range parts {
		text := auditText(part)
		if auditCodexInjectedUserEnvelope(text) {
			continue
		}
		builder.WriteString(text)
		builder.WriteByte(' ')
	}
	return builder.String()
}

// Codex records repository instructions and launch environment as content
// parts in a role=user message even though the harness supplied both. Each has
// a complete tagged envelope, unlike operator task text in the same record.
func auditCodexInjectedUserEnvelope(text string) bool {
	text = strings.TrimSpace(text)
	if strings.HasPrefix(text, "<environment_context>") && strings.HasSuffix(text, "</environment_context>") {
		return true
	}
	if !strings.HasPrefix(text, "# AGENTS.md instructions for ") || !strings.HasSuffix(text, "</INSTRUCTIONS>") {
		return false
	}
	return strings.Contains(text, "\n<INSTRUCTIONS>")
}

func summarizeAudit(denominators []AuditDenominatorRow, transcripts []AuditTranscriptRow, hookDurations []int64) AuditSummaryRow {
	summary := AuditSummaryRow{
		Schema: AuditSchema, Kind: "summary", Sources: len(denominators), Transcripts: len(transcripts),
		RepeatedFailureSemantics: auditRepeatedFailureSemantics, RepeatedFailureNormalization: auditRepeatedFailureNormalization,
	}
	for _, row := range denominators {
		summary.FilesDiscovered += row.FilesDiscovered
		summary.FilesScanned += row.FilesScanned
		summary.FilesMatched += row.FilesMatched
		summary.FixtureFilesExcluded += row.FixtureFilesExcluded
		summary.Records += row.Records
		summary.UsageRecordsExact += row.UsageRecordsExact
		summary.RefusedRecords += row.RefusedRecords
	}
	transcriptIDs := make(map[string]struct{}, len(transcripts))
	accountedTokens := make([]int64, 0, len(transcripts))
	categoryTotals := map[string]int64{}
	toolTotals := map[string]*AuditDistributionRow{}
	var toolResultGroups [][]AuditToolResultRow
	storageTotals := map[string]*AuditStorageRow{}
	exemplars := newDefaultAuditUnknownExemplarReservoir()
	for _, transcript := range transcripts {
		summary.Tokens.add(transcript.Tokens)
		summary.RepeatedFailures += transcript.RepeatedFailures
		summary.DegenerateCycles += transcript.DegenerateCycles
		summary.ExpectedWaitTimeouts += transcript.ExpectedWaitTimeouts
		summary.MutationChurn += transcript.MutationChurn
		summary.ToolCalls += transcript.ToolCalls
		summary.ToolErrors += transcript.ToolErrors
		summary.ToolErrorsBenignNegative += transcript.ToolErrorsBenignNegative
		summary.TerminalFailures += transcript.TerminalFailures
		summary.AntigravityBackgroundedCommands += transcript.AntigravityBackgroundedCommands
		summary.AntigravityManageTaskStatusCalls += transcript.AntigravityManageTaskStatusCalls
		summary.AntigravityStaleBannerHits += transcript.AntigravityStaleBannerHits
		summary.AntigravitySpillOutputReads += transcript.AntigravitySpillOutputReads
		summary.AntigravityPlannerTurns += transcript.AntigravityPlannerTurns
		summary.AntigravityCheckpointCount += transcript.AntigravityCheckpointCount
		summary.AntigravitySubagentInheritCalls += transcript.AntigravitySubagentInheritCalls
		summary.AntigravitySwarmShareBranchCalls += transcript.AntigravitySwarmShareBranchCalls
		for k, v := range transcript.TerminalFailureClasses {
			if summary.TerminalFailureClasses == nil {
				summary.TerminalFailureClasses = map[string]int{}
			}
			summary.TerminalFailureClasses[k] += v
		}
		for k, v := range transcript.TerminalStallDurationBuckets {
			if summary.TerminalStallDurationBuckets == nil {
				summary.TerminalStallDurationBuckets = map[string]int{}
			}
			summary.TerminalStallDurationBuckets[k] += v
		}
		exemplars.merge(transcript.UnknownExemplars)
		for _, r := range transcript.Distribution {
			categoryTotals[r.Name] += r.Bytes
		}
		for _, r := range transcript.StorageDistribution {
			k := r.Source + "\x00" + r.Subtype
			t := storageTotals[k]
			if t == nil {
				t = &AuditStorageRow{Source: r.Source, Subtype: r.Subtype}
				storageTotals[k] = t
			}
			t.Bytes += r.Bytes
			t.Records += r.Records
		}
		for _, r := range transcript.ToolDistribution {
			t := toolTotals[r.Name]
			if t == nil {
				t = &AuditDistributionRow{Name: r.Name}
				toolTotals[r.Name] = t
			}
			t.Bytes += r.Bytes
			t.Calls += r.Calls
		}
		toolResultGroups = append(toolResultGroups, transcript.ToolResults)
		if transcript.Tokens.accountedTotal() == 0 {
			summary.EmptyUsageFiles++
		}
		transcriptIDs[transcript.Source+"\x00"+transcript.TranscriptID] = struct{}{}
		accountedTokens = append(accountedTokens, transcript.Tokens.accountedTotal())
	}
	qwenTotals := make(map[string]int64)
	for _, transcript := range transcripts {
		isQwen := false
		for _, model := range transcript.Models {
			if strings.Contains(strings.ToLower(model), "qwen") {
				isQwen = true
				break
			}
		}
		if isQwen {
			contributor := transcript.Source + ":" + transcript.TranscriptID
			qwenTotals[contributor] += transcript.Tokens.accountedTotal()
		}
	}
	summary.QwenTokenConcentrationThreshold = qwenTopContributorConcentrationThreshold
	if len(qwenTotals) > 0 {
		contributors := make([]string, 0, len(qwenTotals))
		var total int64
		for contributor, tokens := range qwenTotals {
			contributors = append(contributors, contributor)
			total += tokens
		}
		sort.Strings(contributors)
		top := contributors[0]
		for _, contributor := range contributors[1:] {
			if qwenTotals[contributor] > qwenTotals[top] {
				top = contributor
			}
		}
		topTokens := qwenTotals[top]
		summary.QwenTopContributor = &top
		summary.QwenTopContributorTokens = &topTokens
		summary.QwenTotalTokens = &total
		if total > 0 {
			fraction := float64(topTokens) / float64(total)
			concentrated := fraction > qwenTopContributorConcentrationThreshold
			summary.QwenTopContributorTokenFraction = &fraction
			summary.QwenTopContributorTokenConcentrated = &concentrated
		}
	}
	summary.DistributionUnit = AuditDistributionUnit
	summary.DistributionProvenance = "deterministic model-visible content UTF-8 bytes; storage/event envelopes reported separately; not provider-billed per-block tokens"
	summary.Distribution = distributionRows(categoryTotals)
	summary.ToolDistribution = toolDistributionRows(toolTotals)
	summary.ToolResults = mergeAuditToolResultRows(toolResultGroups...)
	summary.StorageUnit = AuditStorageUnit
	summary.StorageDistribution = storageDistributionRows(storageTotals)
	summary.UnknownExemplars = exemplars.snapshot()
	linkAuditUnknownExemplars(summary.Distribution, summary.StorageDistribution, summary.UnknownExemplars.Exemplars)
	summary.DistinctTranscripts = len(transcriptIDs)
	summary.DuplicateFragments = summary.Transcripts - summary.DistinctTranscripts
	if summary.ToolCalls > 0 {
		v := float64(summary.ToolErrors) / float64(summary.ToolCalls)
		summary.ToolErrorFraction = &v
	}
	if summary.Transcripts > 0 {
		repeated := float64(summary.RepeatedFailures) / float64(summary.Transcripts)
		summary.RepeatedFailuresPerSession = &repeated
	}
	sort.Slice(accountedTokens, func(i, j int) bool { return accountedTokens[i] > accountedTokens[j] })
	if total := summary.Tokens.accountedTotal(); total > 0 {
		var top int64
		for i := 0; i < len(accountedTokens) && i < 10; i++ {
			top += accountedTokens[i]
		}
		v := float64(top) / float64(total)
		summary.TopTenTokenFraction = &v
	}
	if summary.Tokens.OutputTokens > 0 {
		v := float64(summary.Tokens.inputTotal()) / float64(summary.Tokens.OutputTokens)
		summary.InputOutputRatio = &v
	}
	if summary.Tokens.inputTotal() > 0 {
		v := float64(summary.Tokens.CacheCreateTokens) / float64(summary.Tokens.inputTotal())
		summary.PromptWriteFraction = &v
	}
	summary.HookP95MS = auditPercentile(hookDurations, 95)
	summary.Integrity = summarizeAuditIntegrity(transcripts, IsAuditIntegrityEnabled())
	return summary
}

func rankAuditBottlenecks(transcripts []AuditTranscriptRow) []AuditBottleneckRow {
	rows := make([]AuditBottleneckRow, 0, len(transcripts))
	for _, transcript := range transcripts {
		bucket, tokens := dominantAuditBucket(transcript.Tokens)
		rows = append(rows, AuditBottleneckRow{
			Schema: AuditSchema, Kind: "bottleneck", Source: transcript.Source,
			TranscriptID: transcript.TranscriptID, SourcePath: transcript.SourcePath,
			AccountedTokens: transcript.Tokens.accountedTotal(), DominantBucket: bucket, DominantTokens: tokens,
		})
	}
	sort.Slice(rows, func(i, j int) bool {
		if rows[i].AccountedTokens != rows[j].AccountedTokens {
			return rows[i].AccountedTokens > rows[j].AccountedTokens
		}
		if rows[i].Source != rows[j].Source {
			return rows[i].Source < rows[j].Source
		}
		if rows[i].TranscriptID != rows[j].TranscriptID {
			return rows[i].TranscriptID < rows[j].TranscriptID
		}
		return rows[i].SourcePath < rows[j].SourcePath
	})
	for i := range rows {
		rows[i].Rank = i + 1
	}
	return rows
}

func dominantAuditBucket(tokens AuditTokens) (string, int64) {
	values := []struct {
		name  string
		value int64
	}{
		{"input", tokens.InputTokens},
		{"cache_create", tokens.CacheCreateTokens},
		{"cache_read", tokens.CacheReadTokens},
		{"output", tokens.OutputTokens},
	}
	best := values[0]
	for _, value := range values[1:] {
		if value.value > best.value {
			best = value
		}
	}
	return best.name, best.value
}

func auditBaselineDeltas(current, baseline AuditSummaryRow) []AuditDeltaRow {
	floatOfInt64 := func(v *int64) *float64 {
		if v == nil {
			return nil
		}
		f := float64(*v)
		return &f
	}
	return []AuditDeltaRow{
		newAuditDelta("input_output_ratio", current.InputOutputRatio, baseline.InputOutputRatio),
		newAuditDelta("prompt_write_fraction", current.PromptWriteFraction, baseline.PromptWriteFraction),
		newAuditRepeatedFailureDelta(current, baseline),
		newAuditDelta("hook_p95_ms", floatOfInt64(current.HookP95MS), floatOfInt64(baseline.HookP95MS)),
	}
}

func newAuditDelta(metric string, current, baseline *float64) AuditDeltaRow {
	row := AuditDeltaRow{
		Schema: AuditSchema, Kind: "baseline_delta", Metric: metric, Current: current, Baseline: baseline,
		ComparabilityStatus: "missing_value",
	}
	if current == nil || baseline == nil {
		return row
	}
	delta := *current - *baseline
	row.Delta = &delta
	row.Comparable = true
	row.ComparabilityStatus = "comparable"
	row.Regression = delta > 0
	return row
}

func newAuditRepeatedFailureDelta(current, baseline AuditSummaryRow) AuditDeltaRow {
	rawCurrent, rawBaseline := current.RepeatedFailures, baseline.RepeatedFailures
	currentExposure, baselineExposure := current.Transcripts, baseline.Transcripts
	rawComparable := false
	normalizedComparable, normalizedRegression := false, false
	currentRawValue, baselineRawValue := float64(rawCurrent), float64(rawBaseline)
	row := AuditDeltaRow{
		Schema: AuditSchema, Kind: "baseline_delta", Metric: "repeated_failures",
		Current: &currentRawValue, Baseline: &baselineRawValue,
		RawCurrent: &rawCurrent, RawBaseline: &rawBaseline,
		CurrentExposure: &currentExposure, BaselineExposure: &baselineExposure,
		Normalization: current.RepeatedFailureNormalization, RawComparable: &rawComparable,
		NormalizedComparable: &normalizedComparable, NormalizedRegression: &normalizedRegression,
		ComparabilityStatus: "semantics_mismatch",
		ComparabilityReason: "baseline must explicitly carry the same repeated-failure classification and normalization semantics",
	}
	if current.Transcripts > 0 {
		value := float64(current.RepeatedFailures) / float64(current.Transcripts)
		row.NormalizedCurrent = &value
	}
	if baseline.Transcripts > 0 {
		value := float64(baseline.RepeatedFailures) / float64(baseline.Transcripts)
		row.NormalizedBaseline = &value
	}
	if current.RepeatedFailureSemantics != auditRepeatedFailureSemantics ||
		baseline.RepeatedFailureSemantics != current.RepeatedFailureSemantics ||
		current.RepeatedFailureNormalization != auditRepeatedFailureNormalization ||
		baseline.RepeatedFailureNormalization != current.RepeatedFailureNormalization {
		return row
	}
	if current.Transcripts <= 0 || baseline.Transcripts <= 0 {
		row.ComparabilityStatus = "missing_exposure"
		row.ComparabilityReason = "per-session comparison requires non-zero current and baseline session exposure"
		return row
	}
	currentRate := float64(current.RepeatedFailures) / float64(current.Transcripts)
	baselineRate := float64(baseline.RepeatedFailures) / float64(baseline.Transcripts)
	normalizedDelta := currentRate - baselineRate
	row.NormalizedCurrent = &currentRate
	row.NormalizedBaseline = &baselineRate
	row.NormalizedDelta = &normalizedDelta
	normalizedComparable = true
	normalizedRegression = normalizedDelta > 0
	row.NormalizedComparable = &normalizedComparable
	row.NormalizedRegression = &normalizedRegression
	rawComparable = current.Transcripts == baseline.Transcripts
	row.RawComparable = &rawComparable
	if rawComparable {
		rawDelta := currentRawValue - baselineRawValue
		row.Delta = &rawDelta
		row.Comparable = true
		row.Regression = rawDelta > 0
		row.ComparabilityStatus = "raw_and_normalized"
		row.ComparabilityReason = "raw counts share equal session exposure; normalized_regression uses the per-session rate"
	} else {
		row.ComparabilityStatus = "normalized_only"
		row.ComparabilityReason = "raw counts have unequal session exposure; only the per-session rate is comparable"
	}
	return row
}

// ReadAuditBaseline loads the versioned summary row from a previous JSONL artifact.
func ReadAuditBaseline(path string) (*AuditSummaryRow, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("trajectory audit: open baseline: %w", err)
	}
	defer file.Close()
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		var envelope struct {
			Schema string `json:"schema"`
			Kind   string `json:"kind"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &envelope); err != nil {
			return nil, fmt.Errorf("trajectory audit: decode baseline row: %w", err)
		}
		if envelope.Schema != AuditSchema {
			return nil, fmt.Errorf("trajectory audit: baseline schema %q has no reader", envelope.Schema)
		}
		if envelope.Kind != "summary" {
			continue
		}
		var summary AuditSummaryRow
		if err := json.Unmarshal(scanner.Bytes(), &summary); err != nil {
			return nil, fmt.Errorf("trajectory audit: decode baseline summary: %w", err)
		}
		return &summary, nil
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("trajectory audit: scan baseline: %w", err)
	}
	return nil, fmt.Errorf("trajectory audit: baseline has no %s summary row", AuditSchema)
}

// WriteAuditJSONL writes stable, versioned rows suitable for direct querying.
func WriteAuditJSONL(w io.Writer, result AuditResult) error {
	encoder := json.NewEncoder(w)
	encoder.SetEscapeHTML(false)
	rows := []any{result.Summary}
	if result.Corpus != nil {
		rows = append(rows, *result.Corpus)
	}
	for _, row := range result.Denominators {
		rows = append(rows, row)
	}
	for _, row := range result.Transcripts {
		rows = append(rows, row)
	}
	for _, transcript := range result.Transcripts {
		for _, churn := range transcript.MutationChurnEvents {
			rows = append(rows, struct {
				Schema string `json:"schema"`
				Kind   string `json:"kind"`
				QwenMutationChurn
			}{AuditSchema, "mutation_churn", churn})
		}
	}
	for _, row := range result.Bottlenecks {
		rows = append(rows, row)
	}
	for _, row := range result.Baseline {
		rows = append(rows, row)
	}
	for _, row := range result.EventSchemas {
		rows = append(rows, row)
	}
	for _, row := range result.SchemaDrift {
		rows = append(rows, row)
	}
	for _, row := range result.Refusals {
		rows = append(rows, row)
	}
	for _, row := range result.ToolErrorFamilies {
		rows = append(rows, struct {
			Schema string `json:"schema"`
			Kind   string `json:"kind"`
			QwenToolErrorFamily
		}{AuditSchema, "tool_error_family", row})
	}
	for _, row := range rows {
		if err := encoder.Encode(row); err != nil {
			return fmt.Errorf("trajectory audit: encode JSONL: %w", err)
		}
	}
	return nil
}

// auditOpenCodeDB is the SQLite snapshot file name inside the OpenCode root.
const auditOpenCodeDB = "opencode.db"

// auditOpenCodeTimeout bounds one OpenCode snapshot read.
var auditOpenCodeTimeout = 30 * time.Second

// auditOpenCodeReader is the production OpenCode snapshot reader; tests inject
// a fake. A reader must honor ctx; a deadline error maps to reader_timeout.
var auditOpenCodeReader = func(ctx context.Context, path string, lim OpenCodeSQLiteLimits) (OpenCodeSQLiteResult, error) {
	return ReadOpenCodeSQLiteContext(ctx, path, lim)
}

func auditOpenCodeRefusal(res *auditSourceResult, source AuditSource, code, detail string) {
	res.denominator.RefusedRecords++
	res.refusals = append(res.refusals, AuditRefusalRow{
		Schema: AuditSchema, Kind: "refusal", Source: source.Name, SourcePath: ".",
		Code: code, Detail: detail,
	})
}

// doAuditOpenCode audits an OpenCode root through the SQLite snapshot reader.
// Coverage is strict: a root without a readable, fully parsed snapshot yields a
// typed refusal rather than an empty corpus.
func doAuditOpenCode(ctx context.Context, source AuditSource, opts AuditOptions, res auditSourceResult) (auditSourceResult, error) {
	res.denominator.TokenSemantics = "unsupported; OpenCode root absent or not scanned"
	if err := ctx.Err(); err != nil {
		return res, err
	}
	if strings.TrimSpace(source.Root) == "" {
		return res, nil
	}
	if _, err := os.Stat(source.Root); err != nil {
		if os.IsNotExist(err) {
			return res, nil
		}
		return res, fmt.Errorf("trajectory audit: stat %s root: %w", source.Name, err)
	}
	res.denominator.RootPresent = true
	dbPath := filepath.Join(source.Root, auditOpenCodeDB)
	if st, err := os.Stat(dbPath); err != nil || st.IsDir() {
		res.denominator.TokenSemantics = "unsupported; OpenCode root has no " + auditOpenCodeDB + " snapshot, source was not scanned"
		auditOpenCodeRefusal(&res, source, "unsupported_coverage", "OpenCode corpus coverage is unsupported; source was not scanned")
		return res, nil
	}
	res.denominator.FilesDiscovered = 1
	res.denominator.TokenSemantics = "opencode sqlite snapshot: per-assistant-message usage buckets are disjoint and counted once per message id; missing usage is never invented"

	rctx, cancel := context.WithTimeout(ctx, auditOpenCodeTimeout)
	defer cancel()
	var lim OpenCodeSQLiteLimits
	if opts.Since > 0 {
		now := opts.Now
		if now.IsZero() {
			now = time.Now()
		}
		lim.SinceMillis = now.Add(-opts.Since).UnixMilli()
	}
	snap, err := auditOpenCodeReader(rctx, dbPath, lim)
	if err != nil {
		if perr := ctx.Err(); perr != nil {
			return res, perr
		}
		switch {
		case errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled):
			auditOpenCodeRefusal(&res, source, "reader_timeout", "OpenCode snapshot read timed out; coverage is incomplete")
		case errors.Is(err, ErrOpenCodeSQLiteSchema):
			auditOpenCodeRefusal(&res, source, "unknown_schema", "OpenCode snapshot schema is not recognized; source was not scanned")
		default:
			auditOpenCodeRefusal(&res, source, "read_error", "OpenCode snapshot could not be read; coverage is incomplete")
		}
		return res, nil
	}

	res.denominator.FilesScanned = 1
	res.denominator.Records = snap.Parsed + snap.Unknown
	for reason, n := range snap.UnknownReasons {
		res.denominator.RecordTypes["unknown:"+reason] += n
	}
	res.denominator.RecordTypes["parsed"] = snap.Parsed
	res.denominator.RefusedRecords += snap.Unknown

	rows := map[string]*AuditTranscriptRow{}
	var ids []string
	row := func(sid string) *AuditTranscriptRow {
		if r, ok := rows[sid]; ok {
			return r
		}
		r := &AuditTranscriptRow{
			Schema: AuditSchema, Kind: "session", Source: source.Name,
			TranscriptID: sid, SourcePath: auditOpenCodeDB,
		}
		rows[sid] = r
		ids = append(ids, sid)
		return r
	}
	for _, sid := range snap.Sessions {
		row(sid)
	}
	seenMsg := map[string]struct{}{}
	for _, u := range snap.Usage {
		res.denominator.UsageRecordsSeen++
		key := u.SessionID + "\x00" + u.MessageID
		if _, dup := seenMsg[key]; dup {
			res.denominator.DuplicateUsageRecords++
			continue
		}
		seenMsg[key] = struct{}{}
		r := row(u.SessionID)
		if u.Model != "" {
			found := false
			for _, m := range r.Models {
				found = found || m == u.Model
			}
			if !found {
				r.Models = append(r.Models, u.Model)
			}
		}
		if u.Tokens == nil || !u.Exact {
			continue
		}
		res.denominator.UsageRecordsExact++
		res.denominator.UsageRecordsApplied++
		r.Tokens.add(*u.Tokens)
		r.UsageRecords++
	}
	seenPart := map[string]struct{}{}
	for _, t := range snap.Tools {
		key := t.SessionID + "\x00" + t.PartID
		if _, dup := seenPart[key]; dup {
			continue
		}
		seenPart[key] = struct{}{}
		r := row(t.SessionID)
		r.ToolCalls++
		if t.Failed {
			r.ToolErrors++
		}
	}
	sort.Strings(ids)
	for _, sid := range ids {
		r := rows[sid]
		sort.Strings(r.Models)
		res.transcripts = append(res.transcripts, *r)
	}

	switch {
	case snap.Truncated || snap.LimitHit != "":
		auditOpenCodeRefusal(&res, source, "partial_coverage", "OpenCode snapshot exceeded read bounds; coverage is incomplete")
	case snap.Unknown > 0:
		auditOpenCodeRefusal(&res, source, "partial_coverage", "OpenCode snapshot contains unparsed records; coverage is incomplete")
	}
	return res, nil
}
