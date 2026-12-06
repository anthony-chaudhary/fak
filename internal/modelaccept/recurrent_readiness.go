package modelaccept

import (
	"fmt"
	"sort"
	"strings"
)

const RecurrentParityReceiptSchema = "fak.modelaccept.recurrent-parity/v1"

const NativeEngineIdentity = "fak-native"

type RecurrentSupportStatus string

const (
	RecurrentStatusPlanned               RecurrentSupportStatus = "planned"
	RecurrentStatusImplementedUnverified RecurrentSupportStatus = "implemented_unverified"
	RecurrentStatusSkippedParity         RecurrentSupportStatus = "skipped_parity"
	RecurrentStatusNonNativeEngine       RecurrentSupportStatus = "non_native_engine"
	RecurrentStatusArtifactMismatch      RecurrentSupportStatus = "artifact_mismatch"
	RecurrentStatusNativeReady           RecurrentSupportStatus = "native_ready"
)

type RecurrentParityReceipt struct {
	Schema           string  `json:"schema"`
	ModelID          string  `json:"model_id"`
	Architecture     string  `json:"architecture"`
	EngineIdentity   string  `json:"engine_identity"`
	ArtifactSHA256   string  `json:"artifact_sha256"`
	ConfigSHA256     string  `json:"config_sha256"`
	ParityStatus     string  `json:"parity_status"`
	TokenCount       int     `json:"token_count"`
	CosineSimilarity float64 `json:"cosine_similarity"`
	MaxAbsError      float64 `json:"max_abs_error"`
}

type RecurrentReadinessRequest struct {
	ModelID                string
	Architecture           string
	LoaderImplemented      bool
	ExpectedArtifactSHA256 string
	ExpectedConfigSHA256   string
	MinCosineSimilarity    float64
	Receipt                *RecurrentParityReceipt
}

type RecurrentReadinessDecision struct {
	ModelID      string                 `json:"model_id"`
	Architecture string                 `json:"architecture"`
	Verdict      Verdict                `json:"verdict"`
	CellStatus   ReadinessCellStatus    `json:"cell_status"`
	Status       RecurrentSupportStatus `json:"status"`
	Reasons      []string               `json:"reasons,omitempty"`
}

func EvaluateRecurrentReadiness(req RecurrentReadinessRequest) RecurrentReadinessDecision {
	out := RecurrentReadinessDecision{
		ModelID:      strings.TrimSpace(req.ModelID),
		Architecture: strings.TrimSpace(req.Architecture),
		Verdict:      Hold,
		CellStatus:   ReadinessCellHold,
	}
	if !req.LoaderImplemented {
		out.Status = RecurrentStatusPlanned
		out.CellStatus = ReadinessCellUnwitnessed
		out.Reasons = []string{"recurrent loader is not implemented"}
		return out
	}
	if req.Receipt == nil {
		out.Status = RecurrentStatusImplementedUnverified
		out.CellStatus = ReadinessCellUnwitnessed
		out.Reasons = []string{"missing native parity receipt"}
		return out
	}

	r := req.Receipt
	var reasons []string
	status := RecurrentStatusImplementedUnverified

	if strings.TrimSpace(r.Schema) != RecurrentParityReceiptSchema {
		reasons = append(reasons, fmt.Sprintf("unsupported parity receipt schema %q", r.Schema))
	}
	if strings.TrimSpace(r.ModelID) != out.ModelID || out.ModelID == "" {
		reasons = append(reasons, fmt.Sprintf("receipt model_id %q does not match %q", r.ModelID, out.ModelID))
		status = RecurrentStatusArtifactMismatch
	}
	if strings.TrimSpace(r.Architecture) != out.Architecture || out.Architecture == "" {
		reasons = append(reasons, fmt.Sprintf("receipt architecture %q does not match %q", r.Architecture, out.Architecture))
		status = RecurrentStatusArtifactMismatch
	}

	parityStatus := strings.ToLower(strings.TrimSpace(r.ParityStatus))
	if parityStatus == "skipped" {
		reasons = append(reasons, "parity receipt status is skipped; skipped parity cannot establish native readiness")
		status = RecurrentStatusSkippedParity
	} else if parityStatus != "passed" {
		reasons = append(reasons, fmt.Sprintf("parity receipt status %q is not passed", r.ParityStatus))
	}

	engine := strings.ToLower(strings.TrimSpace(r.EngineIdentity))
	if engine != NativeEngineIdentity {
		reasons = append(reasons, fmt.Sprintf("engine_identity %q is not %q", r.EngineIdentity, NativeEngineIdentity))
		if status != RecurrentStatusSkippedParity {
			status = RecurrentStatusNonNativeEngine
		}
	}

	expArt := strings.ToLower(strings.TrimSpace(req.ExpectedArtifactSHA256))
	gotArt := strings.ToLower(strings.TrimSpace(r.ArtifactSHA256))
	if expArt == "" || gotArt == "" || expArt != gotArt {
		reasons = append(reasons, "artifact_sha256 missing or does not match pinned artifact")
		status = RecurrentStatusArtifactMismatch
	}
	expCfg := strings.ToLower(strings.TrimSpace(req.ExpectedConfigSHA256))
	gotCfg := strings.ToLower(strings.TrimSpace(r.ConfigSHA256))
	if expCfg == "" || gotCfg == "" || expCfg != gotCfg {
		reasons = append(reasons, "config_sha256 missing or does not match pinned config")
		status = RecurrentStatusArtifactMismatch
	}

	if r.TokenCount <= 0 {
		reasons = append(reasons, "token_count must be > 0")
	}
	minCos := req.MinCosineSimilarity
	if minCos <= 0 {
		minCos = 0.999
	}
	if r.CosineSimilarity < minCos {
		reasons = append(reasons, fmt.Sprintf("cosine_similarity %.6f below floor %.6f", r.CosineSimilarity, minCos))
	}

	if len(reasons) > 0 {
		sort.Strings(reasons)
		out.Status = status
		out.Reasons = reasons
		return out
	}

	out.Verdict = Pass
	out.CellStatus = ReadinessCellPass
	out.Status = RecurrentStatusNativeReady
	return out
}
