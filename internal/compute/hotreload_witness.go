package compute

import (
	"errors"
	"fmt"
	"strings"
)

const (
	WitnessEvidenceHWWitnessed = "HW-WITNESSED"
	WitnessEvidenceSWVerified  = "SW-VERIFIED"
	WitnessEvidenceIncomplete  = "INCOMPLETE"
)

type HotReloadZeroOverheadPoint struct {
	Passed       bool    `json:"passed"`
	ActiveMask   uint32  `json:"active_mask"`
	BaselineTokS float64 `json:"baseline_tok_s"`
	GreedyHash   string  `json:"greedy_hash"`
	Detail       string  `json:"detail,omitempty"`
}

type HotReloadRealShapeParityPoint struct {
	Passed               bool    `json:"passed"`
	ValidReloadApplied   bool    `json:"valid_reload_applied"`
	GenerationAfterApply int     `json:"generation_after_apply"`
	CorruptedHTTPStatus  int     `json:"corrupted_http_status"`
	CorruptedRejected    bool    `json:"corrupted_rejected"`
	WeightReuploadBytes  uint64  `json:"weight_reupload_bytes"`
	MaxAbsDiff           float64 `json:"max_abs_diff"`
	Detail               string  `json:"detail,omitempty"`
}

type HotReloadLiveDecodeLaunchesPoint struct {
	Passed             bool   `json:"passed"`
	LaunchesBefore     uint64 `json:"launches_before"`
	LaunchesAfter      uint64 `json:"launches_after"`
	LiveDecodeLaunches uint64 `json:"live_decode_launches"`
	RequestsCompleted  int    `json:"requests_completed"`
	Detail             string `json:"detail,omitempty"`
}

type HotReloadGraphRecapturePoint struct {
	Passed                bool   `json:"passed"`
	GraphGenerationBefore uint64 `json:"graph_generation_before"`
	GraphGenerationAfter  uint64 `json:"graph_generation_after"`
	ActiveGraphGeneration uint64 `json:"active_graph_generation"`
	ConcurrentRequests    int    `json:"concurrent_requests"`
	DroppedRequests       int    `json:"dropped_requests"`
	Detail                string `json:"detail,omitempty"`
}

type HotReloadRollbackPoint struct {
	Passed              bool   `json:"passed"`
	RolledBack          bool   `json:"rolled_back"`
	GenerationAfter     int    `json:"generation_after"`
	GreedyHashAfter     string `json:"greedy_hash_after"`
	ByteIdenticalGreedy bool   `json:"byte_identical_greedy"`
	Detail              string `json:"detail,omitempty"`
}

type HotReloadHWWitnessReceipt struct {
	EvidenceClass                string                           `json:"evidence_class"`
	PhysicalGPU                  bool                             `json:"physical_gpu"`
	ModelFamily                  string                           `json:"model_family"`
	ModelID                      string                           `json:"model_id"`
	GPUArch                      string                           `json:"gpu_arch"`
	CommitRev                    string                           `json:"commit_rev"`
	Op                           string                           `json:"op"`
	ZeroOverheadInactive         HotReloadZeroOverheadPoint       `json:"zero_overhead_inactive"`
	RealShapeParityAndFailClosed HotReloadRealShapeParityPoint    `json:"real_shape_parity_and_fail_closed"`
	LiveDecodeLaunches           HotReloadLiveDecodeLaunchesPoint `json:"live_decode_launches"`
	GraphRecaptureSafe           HotReloadGraphRecapturePoint     `json:"graph_recapture_safe"`
	RollbackVerified             HotReloadRollbackPoint           `json:"rollback_verified"`
}

func ClassifyHotReloadWitnessEvidence(physicalGPU bool, receipt HotReloadHWWitnessReceipt) string {
	tmp := receipt
	tmp.PhysicalGPU = physicalGPU
	tmp.EvidenceClass = WitnessEvidenceSWVerified
	if err := validateHotReloadWitnessPoints(tmp); err != nil {
		return WitnessEvidenceIncomplete
	}
	if physicalGPU && receipt.LiveDecodeLaunches.LiveDecodeLaunches > 0 {
		arch := strings.ToLower(strings.TrimSpace(receipt.GPUArch))
		if arch != "" && arch != "mock" && arch != "none" {
			return WitnessEvidenceHWWitnessed
		}
	}
	return WitnessEvidenceSWVerified
}

func ValidateHotReloadHWWitness(receipt HotReloadHWWitnessReceipt) error {
	if err := validateHotReloadWitnessPoints(receipt); err != nil {
		return err
	}
	switch receipt.EvidenceClass {
	case WitnessEvidenceHWWitnessed:
		if !receipt.PhysicalGPU {
			return errors.New("witness: HW-WITNESSED requires physical_gpu=true")
		}
		if receipt.LiveDecodeLaunches.LiveDecodeLaunches == 0 {
			return errors.New("witness: HW-WITNESSED requires live_decode_launches > 0")
		}
		arch := strings.ToLower(strings.TrimSpace(receipt.GPUArch))
		if arch == "" || arch == "mock" || arch == "none" {
			return fmt.Errorf("witness: HW-WITNESSED requires real gpu_arch, got %q", receipt.GPUArch)
		}
	case WitnessEvidenceSWVerified:
	case WitnessEvidenceIncomplete, "":
		return fmt.Errorf("witness: evidence_class %q is not complete", receipt.EvidenceClass)
	default:
		return fmt.Errorf("witness: unknown evidence_class %q", receipt.EvidenceClass)
	}
	return nil
}

func validateHotReloadWitnessPoints(r HotReloadHWWitnessReceipt) error {
	if strings.TrimSpace(r.Op) == "" {
		return errors.New("witness: op is required")
	}
	if strings.TrimSpace(r.ModelFamily) == "" {
		return errors.New("witness: model_family is required")
	}

	p1 := r.ZeroOverheadInactive
	if !p1.Passed {
		return fmt.Errorf("witness point 1 (ZeroOverheadInactive) failed: %s", p1.Detail)
	}
	if p1.ActiveMask != 0 {
		return fmt.Errorf("witness point 1: active_mask=%d, want 0", p1.ActiveMask)
	}
	if p1.BaselineTokS <= 0 {
		return fmt.Errorf("witness point 1: baseline_tok_s=%.3f, want > 0", p1.BaselineTokS)
	}
	if strings.TrimSpace(p1.GreedyHash) == "" {
		return errors.New("witness point 1: greedy_hash is required")
	}

	p2 := r.RealShapeParityAndFailClosed
	if !p2.Passed {
		return fmt.Errorf("witness point 2 (RealShapeParityAndFailClosed) failed: %s", p2.Detail)
	}
	if !p2.ValidReloadApplied {
		return errors.New("witness point 2: valid reload was not applied")
	}
	if !p2.CorruptedRejected || p2.CorruptedHTTPStatus != 400 {
		return fmt.Errorf("witness point 2: corrupted candidate rejected=%t status=%d, want rejected=true status=400", p2.CorruptedRejected, p2.CorruptedHTTPStatus)
	}
	if p2.WeightReuploadBytes != 0 {
		return fmt.Errorf("witness point 2: weight_reupload_bytes=%d, want 0", p2.WeightReuploadBytes)
	}

	p3 := r.LiveDecodeLaunches
	if !p3.Passed {
		return fmt.Errorf("witness point 3 (LiveDecodeLaunches) failed: %s", p3.Detail)
	}
	if p3.LiveDecodeLaunches == 0 {
		return errors.New("witness point 3: live_decode_launches == 0")
	}
	if p3.RequestsCompleted <= 0 {
		return fmt.Errorf("witness point 3: requests_completed=%d, want > 0", p3.RequestsCompleted)
	}

	p4 := r.GraphRecaptureSafe
	if !p4.Passed {
		return fmt.Errorf("witness point 4 (GraphRecaptureSafe) failed: %s", p4.Detail)
	}
	if p4.ActiveGraphGeneration < p4.GraphGenerationBefore || p4.GraphGenerationAfter < p4.GraphGenerationBefore {
		return fmt.Errorf("witness point 4: graph generation not monotonic (before=%d after=%d active=%d)", p4.GraphGenerationBefore, p4.GraphGenerationAfter, p4.ActiveGraphGeneration)
	}
	if p4.ConcurrentRequests <= 0 {
		return fmt.Errorf("witness point 4: concurrent_requests=%d, want > 0", p4.ConcurrentRequests)
	}
	if p4.DroppedRequests != 0 {
		return fmt.Errorf("witness point 4: dropped_requests=%d, want 0", p4.DroppedRequests)
	}

	p5 := r.RollbackVerified
	if !p5.Passed {
		return fmt.Errorf("witness point 5 (RollbackVerified) failed: %s", p5.Detail)
	}
	if !p5.RolledBack {
		return errors.New("witness point 5: rollback was not executed")
	}
	if p5.GenerationAfter != 0 {
		return fmt.Errorf("witness point 5: generation_after=%d, want 0", p5.GenerationAfter)
	}
	if !p5.ByteIdenticalGreedy {
		return errors.New("witness point 5: greedy output after rollback is not byte-identical")
	}
	if p5.GreedyHashAfter != "" && p5.GreedyHashAfter != p1.GreedyHash {
		return fmt.Errorf("witness point 5: greedy_hash_after=%s != baseline %s", p5.GreedyHashAfter, p1.GreedyHash)
	}

	return nil
}
