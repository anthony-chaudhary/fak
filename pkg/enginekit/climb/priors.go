package climb

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

const WinnerClimbPairSchema = "fak.sass-climb-pairs/1"

type PriorCandidate struct {
	ID          string            `json:"id,omitempty"`
	Name        string            `json:"name,omitempty"`
	Description string            `json:"description,omitempty"`
	KernelName  string            `json:"kernel_name,omitempty"`
	OpFamily    string            `json:"op_family,omitempty"`
	Arch        string            `json:"arch,omitempty"`
	SourcePath  string            `json:"source_path,omitempty"`
	Disasm      string            `json:"disasm,omitempty"`
	Cost        float64           `json:"cost,omitempty"`
	Hypothesis  string            `json:"hypothesis,omitempty"`
	Config      map[string]string `json:"config,omitempty"`
}

type PriorScore struct {
	ExpectedGain        float64  `json:"expected_gain"`
	Cost                float64  `json:"cost"`
	Score               float64  `json:"score"`
	RootCausePipe       string   `json:"root_cause_pipe,omitempty"`
	MatchedClimbPairs   []string `json:"matched_climb_pairs,omitempty"`
	MatchedAntiPatterns []string `json:"matched_anti_patterns,omitempty"`
	Reason              string   `json:"reason,omitempty"`
}

func (s PriorScore) EffectiveScore() float64 {
	if s.Score != 0 && !math.IsNaN(s.Score) && !math.IsInf(s.Score, 0) {
		return s.Score
	}
	if s.ExpectedGain == 0 || math.IsNaN(s.ExpectedGain) || math.IsInf(s.ExpectedGain, 0) {
		return 0
	}
	if s.Cost > 0 && !math.IsNaN(s.Cost) && !math.IsInf(s.Cost, 0) {
		return s.ExpectedGain / s.Cost
	}
	return s.ExpectedGain
}

type PriorScorer interface {
	Score(ctx context.Context, cand PriorCandidate) (PriorScore, error)
}

type StaticCheckInput struct {
	CandidateName  string            `json:"candidate_name,omitempty"`
	KernelName     string            `json:"kernel_name,omitempty"`
	OpFamily       string            `json:"op_family,omitempty"`
	Arch           string            `json:"arch,omitempty"`
	SourcePath     string            `json:"source_path,omitempty"`
	ArtifactPath   string            `json:"artifact_path,omitempty"`
	Disasm         string            `json:"disasm,omitempty"`
	RegCount       int               `json:"reg_count,omitempty"`
	LocalSizeBytes int               `json:"local_size_bytes,omitempty"`
	Config         map[string]string `json:"config,omitempty"`
}

type StaticGateResult struct {
	Passed   bool     `json:"passed"`
	Reason   string   `json:"reason,omitempty"`
	Findings []string `json:"findings,omitempty"`
}

type StaticGate interface {
	Check(ctx context.Context, in StaticCheckInput) (StaticGateResult, error)
}

type WinnerClimbPair struct {
	Schema         string   `json:"schema"`
	ID             string   `json:"id"`
	OpFamily       string   `json:"op_family"`
	KernelBefore   string   `json:"kernel_before"`
	KernelAfter    string   `json:"kernel_after"`
	Backend        string   `json:"backend"`
	TargetArch     string   `json:"target_arch"`
	RootCausePipe  string   `json:"root_cause_pipe"`
	BeforeSASSOrIR []string `json:"before_sass_or_ir"`
	AfterSASSOrIR  []string `json:"after_sass_or_ir"`
	BeforeMetric   string   `json:"before_metric"`
	AfterMetric    string   `json:"after_metric"`
	SpeedupNote    string   `json:"speedup_note"`
	FixSummary     string   `json:"fix_summary"`
	BitExactSafe   bool     `json:"bit_exact_safe"`
	ProvenanceTag  string   `json:"provenance_tag"`
	LessonOrCommit string   `json:"lesson_or_commit"`
	SourceRef      string   `json:"source_ref"`
}

type WinnerPairSink interface {
	RecordWinnerPair(ctx context.Context, pair WinnerClimbPair) error
}

type JSONLWinnerPairSink struct {
	mu   sync.Mutex
	w    io.Writer
	path string
}

func NewJSONLWinnerPairSink(w io.Writer) *JSONLWinnerPairSink {
	return &JSONLWinnerPairSink{w: w}
}

func NewFileWinnerPairSink(path string) *JSONLWinnerPairSink {
	return &JSONLWinnerPairSink{path: path}
}

func (s *JSONLWinnerPairSink) RecordWinnerPair(ctx context.Context, pair WinnerClimbPair) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if pair.Schema == "" {
		pair.Schema = WinnerClimbPairSchema
	}
	if pair.BeforeSASSOrIR == nil {
		pair.BeforeSASSOrIR = []string{}
	}
	if pair.AfterSASSOrIR == nil {
		pair.AfterSASSOrIR = []string{}
	}
	raw, err := json.Marshal(pair)
	if err != nil {
		return err
	}
	raw = append(raw, '\n')

	s.mu.Lock()
	defer s.mu.Unlock()

	if s.w != nil {
		_, err = s.w.Write(raw)
		return err
	}
	if strings.TrimSpace(s.path) == "" {
		return errors.New("climb: jsonl winner pair sink requires a writer or file path")
	}
	if dir := filepath.Dir(s.path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	f, err := os.OpenFile(s.path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	_, writeErr := f.Write(raw)
	closeErr := f.Close()
	if writeErr != nil {
		return writeErr
	}
	return closeErr
}

func splitDisasmLines(disasm string) []string {
	if strings.TrimSpace(disasm) == "" {
		return []string{}
	}
	rawLines := strings.Split(disasm, "\n")
	out := make([]string, 0, len(rawLines))
	for _, line := range rawLines {
		if trimmed := strings.TrimSpace(line); trimmed != "" {
			out = append(out, trimmed)
		}
	}
	return out
}

func priorCandidateFromRung(rung Rung) PriorCandidate {
	return PriorCandidate{
		ID:          rung.ID,
		Name:        rung.ID,
		Description: rung.Description,
		KernelName:  rung.KernelName,
		OpFamily:    rung.OpFamily,
		Arch:        rung.Arch,
		SourcePath:  rung.SourcePath,
		Disasm:      rung.Disasm,
		Cost:        rung.Cost,
		Config:      rung.Config,
	}
}

func staticCheckInputFromRung(rung Rung) StaticCheckInput {
	kernelName := rung.KernelName
	if kernelName == "" {
		kernelName = rung.ID
	}
	return StaticCheckInput{
		CandidateName:  rung.ID,
		KernelName:     kernelName,
		OpFamily:       rung.OpFamily,
		Arch:           rung.Arch,
		SourcePath:     rung.SourcePath,
		ArtifactPath:   rung.ArtifactPath,
		Disasm:         rung.Disasm,
		RegCount:       rung.RegCount,
		LocalSizeBytes: rung.LocalSizeBytes,
		Config:         rung.Config,
	}
}

func priorCandidateFromHotReloadCandidate(cand HotReloadCandidate, fallbackName string) PriorCandidate {
	name := cand.Name
	if name == "" {
		name = fallbackName
	}
	return PriorCandidate{
		ID:         name,
		Name:       name,
		KernelName: cand.KernelName,
		OpFamily:   cand.OpFamily,
		Arch:       cand.Arch,
		SourcePath: cand.SourcePath,
		Disasm:     cand.Disasm,
		Cost:       cand.Cost,
		Config:     cand.Config,
	}
}

func staticCheckInputFromHotReloadCandidate(cand HotReloadCandidate, fallbackName string) StaticCheckInput {
	name := cand.Name
	if name == "" {
		name = fallbackName
	}
	kernelName := cand.KernelName
	if kernelName == "" {
		kernelName = name
	}
	return StaticCheckInput{
		CandidateName:  name,
		KernelName:     kernelName,
		OpFamily:       cand.OpFamily,
		Arch:           cand.Arch,
		SourcePath:     cand.SourcePath,
		ArtifactPath:   cand.ArtifactPath,
		Disasm:         cand.Disasm,
		RegCount:       cand.RegCount,
		LocalSizeBytes: cand.LocalSizeBytes,
		Config:         cand.Config,
	}
}
