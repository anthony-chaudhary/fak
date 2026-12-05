package rsi

import "github.com/anthony-chaudhary/fak/pkg/enginekit"

const ReportSchema = "fak.engine.rsi.report/v1alpha1"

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
	Round        int                          `json:"round"`
	Objective    Objective                    `json:"objective"`
	Spec         enginekit.EngineSpec         `json:"spec"`
	ControlState enginekit.ControlState       `json:"control_state"`
	ActivePolicy enginekit.ExternalPolicy     `json:"active_policy"`
	Observation  enginekit.TrafficObservation `json:"observation"`
	PriorRounds  []RoundReceipt               `json:"prior_rounds,omitempty"`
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
	Schema            string         `json:"schema"`
	TargetURL         string         `json:"target_url"`
	EngineID          string         `json:"engine_id"`
	SpecDigest        string         `json:"spec_digest"`
	Objective         Objective      `json:"objective"`
	ProposerName      string         `json:"proposer_name"`
	BaselineScore     float64        `json:"baseline_score"`
	FinalScore        float64        `json:"final_score"`
	ImprovementPct    float64        `json:"improvement_pct"`
	KeptRounds        int            `json:"kept_rounds"`
	RevertedRounds    int            `json:"reverted_rounds"`
	RejectedRounds    int            `json:"rejected_rounds"`
	FinalPolicyDigest string         `json:"final_policy_digest,omitempty"`
	Passed            bool           `json:"passed"`
	Rounds            []RoundReceipt `json:"rounds"`
}
