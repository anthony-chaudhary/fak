package model

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
)

// CheckpointToolMode identifies one of the supported checkpoint tool modes.
type CheckpointToolMode string

const (
	CheckpointModeVerify  CheckpointToolMode = "verify"
	CheckpointModeInspect CheckpointToolMode = "inspect"
	CheckpointModePPL     CheckpointToolMode = "ppl"
	CheckpointModeNIAH    CheckpointToolMode = "niah"
)

// CheckpointToolSchemaVersion is the current --json output schema version.
const CheckpointToolSchemaVersion = "v1"

// CheckpointToolRequest describes a checkpoint tool invocation.
type CheckpointToolRequest struct {
	Mode           CheckpointToolMode `json:"mode"`
	CheckpointPath string             `json:"checkpoint_path"`
	JSONOutput     bool               `json:"json_output"`
	Prompt         string             `json:"prompt,omitempty"`
	Needle         string             `json:"needle,omitempty"`
	HaystackTokens int                `json:"haystack_tokens,omitempty"`
}

// CheckpointVerifyResult holds the verify mode payload.
type CheckpointVerifyResult struct {
	Valid       bool     `json:"valid"`
	Format      string   `json:"format"`
	TensorCount int      `json:"tensor_count"`
	MissingKeys []string `json:"missing_keys,omitempty"`
	Checksum    string   `json:"checksum,omitempty"`
}

// CheckpointInspectResult holds the inspect mode payload.
type CheckpointInspectResult struct {
	Architecture string `json:"architecture"`
	Layers       int    `json:"layers"`
	HiddenSize   int    `json:"hidden_size"`
	VocabSize    int    `json:"vocab_size"`
	DType        string `json:"dtype"`
	Quantization string `json:"quantization,omitempty"`
	Parameters   uint64 `json:"parameters"`
}

// CheckpointPPLResult holds the perplexity evaluation payload.
type CheckpointPPLResult struct {
	Perplexity float64 `json:"perplexity"`
	TokenCount int     `json:"token_count"`
	WindowSize int     `json:"window_size"`
	Stride     int     `json:"stride"`
}

// CheckpointNIAHResult holds the needle-in-a-haystack evaluation payload.
type CheckpointNIAHResult struct {
	Found         bool    `json:"found"`
	RecallRate    float64 `json:"recall_rate"`
	ContextLength int     `json:"context_length"`
	NeedleDepth   float64 `json:"needle_depth"`
	LatencyMS     float64 `json:"latency_ms"`
}

// CheckpointToolReport is the canonical --json output schema for all modes.
type CheckpointToolReport struct {
	SchemaVersion  string                   `json:"schema_version"`
	Mode           CheckpointToolMode       `json:"mode"`
	Status         string                   `json:"status"`
	CheckpointPath string                   `json:"checkpoint_path"`
	Verify         *CheckpointVerifyResult  `json:"verify,omitempty"`
	Inspect        *CheckpointInspectResult `json:"inspect,omitempty"`
	PPL            *CheckpointPPLResult     `json:"ppl,omitempty"`
	NIAH           *CheckpointNIAHResult    `json:"niah,omitempty"`
	Error          string                   `json:"error,omitempty"`
}

// CheckpointToolRunner executes a validated checkpoint tool request.
type CheckpointToolRunner interface {
	Run(req CheckpointToolRequest) (CheckpointToolReport, error)
}

// ValidateCheckpointToolRequest validates mode and mode-specific inputs.
func ValidateCheckpointToolRequest(req CheckpointToolRequest) error {
	if strings.TrimSpace(req.CheckpointPath) == "" {
		return errors.New("checkpoint_path must be non-empty")
	}
	switch req.Mode {
	case CheckpointModeVerify, CheckpointModeInspect, CheckpointModePPL:
		return nil
	case CheckpointModeNIAH:
		if strings.TrimSpace(req.Needle) == "" {
			return errors.New("needle must be non-empty for niah mode")
		}
		if req.HaystackTokens <= 0 {
			return errors.New("haystack_tokens must be > 0 for niah mode")
		}
		return nil
	default:
		return fmt.Errorf("unsupported checkpoint tool mode %q", req.Mode)
	}
}

// ValidateCheckpointToolReport enforces the --json output schema contract.
func ValidateCheckpointToolReport(rep CheckpointToolReport) error {
	if rep.SchemaVersion != CheckpointToolSchemaVersion {
		return fmt.Errorf("unexpected schema_version %q", rep.SchemaVersion)
	}
	if rep.Status != "ok" && rep.Status != "fail" {
		return fmt.Errorf("invalid status %q", rep.Status)
	}
	if rep.Status == "fail" {
		if strings.TrimSpace(rep.Error) == "" {
			return errors.New("fail report must include error")
		}
		return nil
	}
	switch rep.Mode {
	case CheckpointModeVerify:
		if rep.Verify == nil {
			return errors.New("verify report missing verify payload")
		}
	case CheckpointModeInspect:
		if rep.Inspect == nil {
			return errors.New("inspect report missing inspect payload")
		}
	case CheckpointModePPL:
		if rep.PPL == nil || rep.PPL.Perplexity <= 0 {
			return errors.New("ppl report missing valid ppl payload")
		}
	case CheckpointModeNIAH:
		if rep.NIAH == nil || rep.NIAH.RecallRate < 0 || rep.NIAH.RecallRate > 1 {
			return errors.New("niah report missing valid niah payload")
		}
	default:
		return fmt.Errorf("unsupported mode %q", rep.Mode)
	}
	return nil
}

// ExecuteCheckpointTool validates the request, invokes runner, enforces the
// output schema, and optionally encodes the --json payload.
func ExecuteCheckpointTool(req CheckpointToolRequest, runner CheckpointToolRunner) (CheckpointToolReport, []byte, error) {
	if err := ValidateCheckpointToolRequest(req); err != nil {
		return CheckpointToolReport{}, nil, err
	}
	if runner == nil {
		return CheckpointToolReport{}, nil, errors.New("runner must be non-nil")
	}
	rep, err := runner.Run(req)
	if err != nil {
		return CheckpointToolReport{}, nil, err
	}
	if rep.SchemaVersion == "" {
		rep.SchemaVersion = CheckpointToolSchemaVersion
	}
	if rep.Mode == "" {
		rep.Mode = req.Mode
	}
	if rep.CheckpointPath == "" {
		rep.CheckpointPath = req.CheckpointPath
	}
	if err := ValidateCheckpointToolReport(rep); err != nil {
		return CheckpointToolReport{}, nil, err
	}
	if !req.JSONOutput {
		return rep, nil, nil
	}
	raw, err := json.Marshal(rep)
	if err != nil {
		return CheckpointToolReport{}, nil, err
	}
	return rep, raw, nil
}
