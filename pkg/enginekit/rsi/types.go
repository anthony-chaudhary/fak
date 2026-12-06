package rsi

import (
	"context"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
	"github.com/anthony-chaudhary/fak/pkg/enginekit/climb"
)

const ReportSchema = "fak.engine.rsi.report/v1alpha1"

type BatchProposer interface {
	ProposeBatch(ctx context.Context, input ProposalInput, k int) ([]Proposal, error)
}

type LoopConfig struct {
	TargetURL    string
	Objective    Objective
	MaxRounds    int
	BatchSize    int
	Patience     int
	DisableDedup bool
	Proposer     Proposer
	Evaluator    Evaluator
	Client       *Client
}

type Invariants struct {
	MaxP95TTFTMs  float64 `json:"max_p95_ttft_ms,omitempty"`
	MinAdmitRate  float64 `json:"min_admit_rate,omitempty"`
	MaxKVPressure float64 `json:"max_kv_pressure,omitempty"`
	MaxErrorRate  float64 `json:"max_error_rate,omitempty"`
}

type Objective struct {
	Name              string     `json:"name"`
	TargetMetric      string     `json:"target_metric"`
	Direction         string     `json:"direction"`
	MinImprovementPct float64    `json:"min_improvement_pct,omitempty"`
	Invariants        Invariants `json:"invariants,omitempty"`
}

type ProposalInput struct {
	Round           int                          `json:"round"`
	Objective       Objective                    `json:"objective"`
	Spec            enginekit.EngineSpec         `json:"spec"`
	ControlState    enginekit.ControlState       `json:"control_state"`
	ActivePolicy    enginekit.ExternalPolicy     `json:"active_policy"`
	BestScore       float64                      `json:"best_score,omitempty"`
	BestPolicy      enginekit.ExternalPolicy     `json:"best_policy,omitempty"`
	SeenDigests     []string                     `json:"seen_digests,omitempty"`
	BottleneckHints []string                     `json:"bottleneck_hints,omitempty"`
	FailureLessons  []string                     `json:"failure_lessons,omitempty"`
	Observation     enginekit.TrafficObservation `json:"observation"`
	PriorRounds     []RoundReceipt               `json:"prior_rounds,omitempty"`
}

type Proposal struct {
	Hypothesis string                   `json:"hypothesis"`
	Rationale  string                   `json:"rationale,omitempty"`
	Policy     enginekit.ExternalPolicy `json:"policy"`
}

type EvalResult struct {
	Score        float64                      `json:"score"`
	Metrics      map[string]float64           `json:"metrics,omitempty"`
	Observation  enginekit.TrafficObservation `json:"observation"`
	GateFailures []string                     `json:"gate_failures,omitempty"`
}

type RoundReceipt struct {
	Round             int      `json:"round"`
	Hypothesis        string   `json:"hypothesis"`
	CandidateDigest   string   `json:"candidate_digest,omitempty"`
	BaselineScore     float64  `json:"baseline_score"`
	CandidateScore    float64  `json:"candidate_score"`
	DeltaPct          float64  `json:"delta_pct"`
	GateFailures      []string `json:"gate_failures,omitempty"`
	Decision          string   `json:"decision"`
	Reason            string   `json:"reason"`
	ActiveDigestAfter string   `json:"active_digest_after,omitempty"`
}

type LoopReport struct {
	Schema              string         `json:"schema"`
	TargetURL           string         `json:"target_url"`
	EngineID            string         `json:"engine_id"`
	SpecDigest          string         `json:"spec_digest"`
	Objective           Objective      `json:"objective"`
	ProposerName        string         `json:"proposer_name"`
	BaselineScore       float64        `json:"baseline_score"`
	FinalScore          float64        `json:"final_score"`
	ImprovementPct      float64        `json:"improvement_pct"`
	KeptRounds          int            `json:"kept_rounds"`
	RevertedRounds      int            `json:"reverted_rounds"`
	RejectedRounds      int            `json:"rejected_rounds"`
	EvaluatedCandidates int            `json:"evaluated_candidates,omitempty"`
	SkippedDuplicates   int            `json:"skipped_duplicates,omitempty"`
	DurationMs          float64        `json:"duration_ms,omitempty"`
	CandidatesPerSec    float64        `json:"candidates_per_sec,omitempty"`
	UsefulProgressRate  float64        `json:"useful_progress_rate,omitempty"`
	EarlyStopped        bool           `json:"early_stopped,omitempty"`
	FinalPolicyDigest   string         `json:"final_policy_digest,omitempty"`
	Passed              bool           `json:"passed"`
	Rounds              []RoundReceipt `json:"rounds"`
}

const JointReportSchema = "fak.engine.rsi.joint_report/v1alpha1"

type JointProposer interface {
	Name() string
	Propose(ctx context.Context, input JointProposalInput) (JointProposal, error)
}

type JointBatchProposer interface {
	ProposeBatch(ctx context.Context, input JointProposalInput, k int) ([]JointProposal, error)
}

type JointProposalInput struct {
	Round           int                          `json:"round"`
	Objective       Objective                    `json:"objective"`
	Spec            enginekit.EngineSpec         `json:"spec"`
	SpecDigest      string                       `json:"spec_digest"`
	Generation      int                          `json:"generation"`
	ControlState    enginekit.ControlState       `json:"control_state"`
	ActivePolicy    enginekit.ExternalPolicy     `json:"active_policy"`
	BestScore       float64                      `json:"best_score,omitempty"`
	BestPolicy      enginekit.ExternalPolicy     `json:"best_policy,omitempty"`
	SeenDigests     []string                     `json:"seen_digests,omitempty"`
	BottleneckHints []string                     `json:"bottleneck_hints,omitempty"`
	FailureLessons  []string                     `json:"failure_lessons,omitempty"`
	Observation     enginekit.TrafficObservation `json:"observation"`
	PriorRounds     []JointRoundReceipt          `json:"prior_rounds,omitempty"`
}

type JointProposal struct {
	Hypothesis string                      `json:"hypothesis"`
	Rationale  string                      `json:"rationale,omitempty"`
	Policy     *enginekit.ExternalPolicy   `json:"policy,omitempty"`
	Kernel     *enginekit.HotReloadRequest `json:"kernel,omitempty"`
}

type JointRoundReceipt struct {
	Round             int      `json:"round"`
	Hypothesis        string   `json:"hypothesis"`
	Kind              string   `json:"kind,omitempty"`
	CandidateDigest   string   `json:"candidate_digest,omitempty"`
	BaselineScore     float64  `json:"baseline_score"`
	CandidateScore    float64  `json:"candidate_score"`
	DeltaPct          float64  `json:"delta_pct"`
	ParityChecked     bool     `json:"parity_checked,omitempty"`
	ParityPassed      bool     `json:"parity_passed,omitempty"`
	GateFailures      []string `json:"gate_failures,omitempty"`
	Decision          string   `json:"decision"`
	Reason            string   `json:"reason"`
	GenerationAfter   int      `json:"generation_after,omitempty"`
	ActiveDigestAfter string   `json:"active_digest_after,omitempty"`
}

type JointLoopConfig struct {
	Runner         *enginekit.Runner
	Objective      Objective
	MaxRounds      int
	BatchSize      int
	MaxConcurrency int
	Patience       int
	DisableDedup   bool
	RequireParity  bool
	Probes         []WorkloadProbe
	Proposer       JointProposer
	ScoreFunc      func(obj Objective, obs enginekit.TrafficObservation, interactiveTTFT []float64) float64
	StaticGate     climb.StaticGate
	WinnerPairSink climb.WinnerPairSink
}

type JointLoopReport struct {
	Schema              string              `json:"schema"`
	EngineID            string              `json:"engine_id"`
	BaselineSpecDigest  string              `json:"baseline_spec_digest"`
	FinalSpecDigest     string              `json:"final_spec_digest"`
	BaselineGeneration  int                 `json:"baseline_generation"`
	FinalGeneration     int                 `json:"final_generation"`
	Objective           Objective           `json:"objective"`
	ProposerName        string              `json:"proposer_name"`
	BaselineScore       float64             `json:"baseline_score"`
	FinalScore          float64             `json:"final_score"`
	ImprovementPct      float64             `json:"improvement_pct"`
	KeptRounds          int                 `json:"kept_rounds"`
	RevertedRounds      int                 `json:"reverted_rounds"`
	RejectedRounds      int                 `json:"rejected_rounds"`
	EvaluatedCandidates int                 `json:"evaluated_candidates,omitempty"`
	SkippedDuplicates   int                 `json:"skipped_duplicates,omitempty"`
	DurationMs          float64             `json:"duration_ms,omitempty"`
	CandidatesPerSec    float64             `json:"candidates_per_sec,omitempty"`
	UsefulProgressRate  float64             `json:"useful_progress_rate,omitempty"`
	EarlyStopped        bool                `json:"early_stopped,omitempty"`
	FinalPolicyDigest   string              `json:"final_policy_digest,omitempty"`
	Passed              bool                `json:"passed"`
	Rounds              []JointRoundReceipt `json:"rounds"`
}

type TraceEvaluator interface {
	EvaluateTraces(ctx context.Context, client *Client, obj Objective, traces []WorkloadProbe) (EvalResult, error)
}

type ExperimentRecord struct {
	RecordDigest         string   `json:"record_digest"`
	Signature            string   `json:"signature,omitempty"`
	CandidateDigest      string   `json:"candidate_digest,omitempty"`
	BaselineDigest       string   `json:"baseline_digest,omitempty"`
	Direction            string   `json:"direction,omitempty"`
	MinImprovementPct    float64  `json:"min_improvement_pct,omitempty"`
	BaselineTrainScore   float64  `json:"baseline_train_score"`
	TrainScore           float64  `json:"train_score"`
	TrainDeltaPct        float64  `json:"train_delta_pct"`
	BaselineHeldOutScore float64  `json:"baseline_held_out_score"`
	HeldOutScore         float64  `json:"held_out_score"`
	NetGainPct           float64  `json:"net_gain_pct"`
	GateFailures         []string `json:"gate_failures,omitempty"`
	SafetyRefused        bool     `json:"safety_refused,omitempty"`
	PolicyRejected       bool     `json:"policy_rejected,omitempty"`
	Promoted             bool     `json:"promoted"`
	RolledBack           bool     `json:"rolled_back"`
	Reason               string   `json:"reason"`
}
