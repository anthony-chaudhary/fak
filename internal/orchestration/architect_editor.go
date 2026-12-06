// architect_editor.go enforces architect-editor role partitioning, untrusted tainting, and 500-token egress bounds.
package orchestration

import (
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
)

const (
	ArchitectEditorEgressSchema = "fak.architect-editor.egress.v1"
	MaxEgressSummaryTokens      = 500
	TaintUntrustedExternal      = "UNTRUSTED_EXTERNAL"
)

var (
	ErrInvalidDualLoopPlan   = errors.New("orchestration: invalid architect-editor plan")
	ErrEgressBudgetExceeded  = errors.New("orchestration: worker egress summary exceeds 500-token ceiling")
	ErrRawTranscriptRejected = errors.New("orchestration: raw transcript output rejected from architect context")
	ErrInvalidEgressTaint    = errors.New("orchestration: worker egress must carry UNTRUSTED_EXTERNAL taint")
	ErrInvalidEgressSummary  = errors.New("orchestration: invalid worker egress summary")
)

type DualLoopRole string

const (
	RoleArchitect DualLoopRole = "architect"
	RoleEditor    DualLoopRole = "editor"
)

type DualLoopPlan struct {
	Task            string       `json:"task"`
	ArchitectRole   DualLoopRole `json:"architect_role"`
	ArchitectModel  string       `json:"architect_model"`
	EditorRole      DualLoopRole `json:"editor_role"`
	EditorModel     string       `json:"editor_model"`
	EditorEffort    string       `json:"editor_effort"`
	EditorAccess    ChildAccess  `json:"editor_access"`
	MaxEgressTokens int          `json:"max_egress_tokens"`
	RequiredTaint   string       `json:"required_taint"`
}

func BuildDualLoopPlan(task, architectModel, editorOverride, effortOverride string, access ChildAccess) (DualLoopPlan, error) {
	if strings.TrimSpace(task) == "" {
		return DualLoopPlan{}, fmt.Errorf("%w: task is required", ErrInvalidDualLoopPlan)
	}
	if strings.TrimSpace(architectModel) == "" {
		architectModel = "gpt-6-astra"
	}
	switch access.Mode {
	case ChildAccessObserve:
		if len(access.WriteSet) != 0 || strings.TrimSpace(access.Lane) != "" || strings.TrimSpace(access.WriteTree) != "" {
			return DualLoopPlan{}, fmt.Errorf("%w: %v", ErrInvalidDualLoopPlan, ErrObserverWriteSet)
		}
	case ChildAccessEffect:
		if len(access.WriteSet) == 0 && strings.TrimSpace(access.WriteTree) == "" {
			return DualLoopPlan{}, fmt.Errorf("%w: %v", ErrInvalidDualLoopPlan, ErrEffectWriteSetRequired)
		}
	default:
		return DualLoopPlan{}, fmt.Errorf("%w: %v", ErrInvalidDualLoopPlan, ErrUnknownChildAccessMode)
	}
	edModel, edEffort := ChildWorkerRoute(architectModel, editorOverride, effortOverride)
	return DualLoopPlan{
		Task:            strings.TrimSpace(task),
		ArchitectRole:   RoleArchitect,
		ArchitectModel:  architectModel,
		EditorRole:      RoleEditor,
		EditorModel:     edModel,
		EditorEffort:    edEffort,
		EditorAccess:    access,
		MaxEgressTokens: MaxEgressSummaryTokens,
		RequiredTaint:   TaintUntrustedExternal,
	}, nil
}

type EgressAssertion struct {
	Name   string `json:"name"`
	Passed bool   `json:"passed"`
}

type EgressSummary struct {
	Schema        string            `json:"schema"`
	TaskID        string            `json:"task_id"`
	WorkerRole    DualLoopRole      `json:"worker_role"`
	Taint         string            `json:"taint"`
	ModifiedFiles []string          `json:"modified_files"`
	Symbols       []string          `json:"symbols,omitempty"`
	Assertions    []EgressAssertion `json:"assertions"`
	Summary       string            `json:"summary"`
	TokenCount    int               `json:"token_count"`
}

var rawTranscriptPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?m)^(?:=== RUN|--- (?:PASS|FAIL):|goroutine \d+ \[)`),
	regexp.MustCompile(`(?m)^(?:\S+:\d+:\d+:|\S+\.go:\d+:\s)`),
	regexp.MustCompile(`(?m)^panic:\s`),
}

func EstimateTokens(text string) int {
	if strings.TrimSpace(text) == "" {
		return 0
	}
	words := len(strings.Fields(text))
	charEst := (len(text) + 3) / 4
	if charEst > words {
		return charEst
	}
	return words
}

func RejectRawTranscript(raw string) error {
	for _, re := range rawTranscriptPatterns {
		if re.MatchString(raw) {
			return fmt.Errorf("%w: matched raw compiler/test/grep output", ErrRawTranscriptRejected)
		}
	}
	if lines := strings.Count(raw, "\n") + 1; lines > 12 {
		return fmt.Errorf("%w: %d lines exceeds structured summary limit", ErrRawTranscriptRejected, lines)
	}
	if toks := EstimateTokens(raw); toks > MaxEgressSummaryTokens {
		return fmt.Errorf("%w: %d tokens exceeds %d", ErrEgressBudgetExceeded, toks, MaxEgressSummaryTokens)
	}
	return nil
}

func StampEgressSummary(s EgressSummary) (EgressSummary, error) {
	if s.Schema == "" {
		s.Schema = ArchitectEditorEgressSchema
	}
	if s.WorkerRole == "" {
		s.WorkerRole = RoleEditor
	}
	if s.Taint != "" && s.Taint != TaintUntrustedExternal {
		return EgressSummary{}, fmt.Errorf("%w: got %q", ErrInvalidEgressTaint, s.Taint)
	}
	s.Taint = TaintUntrustedExternal
	if s.ModifiedFiles == nil {
		s.ModifiedFiles = []string{}
	}
	if s.Assertions == nil {
		s.Assertions = []EgressAssertion{}
	}
	if err := RejectRawTranscript(s.Summary); err != nil {
		return EgressSummary{}, err
	}
	s.TokenCount = 0
	encoded, err := json.Marshal(s)
	if err != nil {
		return EgressSummary{}, fmt.Errorf("%w: %v", ErrInvalidEgressSummary, err)
	}
	s.TokenCount = EstimateTokens(string(encoded))
	if err := ValidateEgressSummary(s); err != nil {
		return EgressSummary{}, err
	}
	return s, nil
}

func ValidateEgressSummary(s EgressSummary) error {
	if s.Schema != ArchitectEditorEgressSchema {
		return fmt.Errorf("%w: unsupported schema %q", ErrInvalidEgressSummary, s.Schema)
	}
	if strings.TrimSpace(s.TaskID) == "" {
		return fmt.Errorf("%w: task_id is required", ErrInvalidEgressSummary)
	}
	if s.WorkerRole != RoleEditor {
		return fmt.Errorf("%w: worker_role must be %q", ErrInvalidEgressSummary, RoleEditor)
	}
	if s.Taint != TaintUntrustedExternal {
		return fmt.Errorf("%w: got %q", ErrInvalidEgressTaint, s.Taint)
	}
	if err := RejectRawTranscript(s.Summary); err != nil {
		return err
	}
	if s.TokenCount <= 0 || s.TokenCount > MaxEgressSummaryTokens {
		return fmt.Errorf("%w: token_count=%d limit=%d", ErrEgressBudgetExceeded, s.TokenCount, MaxEgressSummaryTokens)
	}
	return nil
}

type DualLoopController struct {
	Plan   DualLoopPlan
	Digest *EgressSummary
}

func NewDualLoopController(plan DualLoopPlan) (*DualLoopController, error) {
	if plan.ArchitectRole != RoleArchitect || plan.EditorRole != RoleEditor || plan.MaxEgressTokens <= 0 || plan.MaxEgressTokens > MaxEgressSummaryTokens || plan.RequiredTaint != TaintUntrustedExternal {
		return nil, fmt.Errorf("%w: invalid controller plan", ErrInvalidDualLoopPlan)
	}
	return &DualLoopController{Plan: plan}, nil
}

func (c *DualLoopController) IngestWorkerOutput(rawJSON []byte) (EgressSummary, error) {
	if err := RejectRawTranscript(string(rawJSON)); err != nil {
		return EgressSummary{}, err
	}
	var s EgressSummary
	dec := json.NewDecoder(strings.NewReader(string(rawJSON)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&s); err != nil {
		return EgressSummary{}, fmt.Errorf("%w: %v", ErrInvalidEgressSummary, err)
	}
	stamped, err := StampEgressSummary(s)
	if err != nil {
		return EgressSummary{}, err
	}
	c.Digest = &stamped
	return stamped, nil
}
