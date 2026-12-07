package compute

import (
	"strings"
	"testing"
)

func validWitnessReceiptFixture() HotReloadHWWitnessReceipt {
	return HotReloadHWWitnessReceipt{
		EvidenceClass: WitnessEvidenceHWWitnessed,
		PhysicalGPU:   true,
		ModelFamily:   "inkling2",
		ModelID:       "inkling-2-mini",
		GPUArch:       "sm_120",
		CommitRev:     "abc1234",
		Op:            "rmsnorm",
		ZeroOverheadInactive: HotReloadZeroOverheadPoint{
			Passed:       true,
			ActiveMask:   0,
			BaselineTokS: 142.5,
			GreedyHash:   "deadbeef",
		},
		RealShapeParityAndFailClosed: HotReloadRealShapeParityPoint{
			Passed:               true,
			ValidReloadApplied:   true,
			GenerationAfterApply: 1,
			CorruptedHTTPStatus:  400,
			CorruptedRejected:    true,
			WeightReuploadBytes:  0,
			MaxAbsDiff:           0.0001,
		},
		LiveDecodeLaunches: HotReloadLiveDecodeLaunchesPoint{
			Passed:             true,
			LaunchesBefore:     0,
			LaunchesAfter:      32,
			LiveDecodeLaunches: 32,
			RequestsCompleted:  4,
		},
		GraphRecaptureSafe: HotReloadGraphRecapturePoint{
			Passed:                true,
			GraphGenerationBefore: 0,
			GraphGenerationAfter:  1,
			ActiveGraphGeneration: 1,
			ConcurrentRequests:    4,
			DroppedRequests:       0,
		},
		RollbackVerified: HotReloadRollbackPoint{
			Passed:              true,
			RolledBack:          true,
			GenerationAfter:     0,
			GreedyHashAfter:     "deadbeef",
			ByteIdenticalGreedy: true,
		},
	}
}

func TestValidateHotReloadHWWitnessPassAndClassify(t *testing.T) {
	r := validWitnessReceiptFixture()
	if err := ValidateHotReloadHWWitness(r); err != nil {
		t.Fatalf("expected valid witness, got %v", err)
	}
	if got := ClassifyHotReloadWitnessEvidence(true, r); got != WitnessEvidenceHWWitnessed {
		t.Fatalf("classify(true)=%q, want %q", got, WitnessEvidenceHWWitnessed)
	}
	if got := ClassifyHotReloadWitnessEvidence(false, r); got != WitnessEvidenceSWVerified {
		t.Fatalf("classify(false)=%q, want %q", got, WitnessEvidenceSWVerified)
	}
}

func TestValidateHotReloadHWWitnessFailClosed(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(*HotReloadHWWitnessReceipt)
		wantErr string
	}{
		{
			name: "zero live decode launches",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.LiveDecodeLaunches.LiveDecodeLaunches = 0
			},
			wantErr: "live_decode_launches == 0",
		},
		{
			name: "nonzero active mask at baseline",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.ZeroOverheadInactive.ActiveMask = 1
			},
			wantErr: "active_mask=1",
		},
		{
			name: "corrupted candidate not rejected 400",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.RealShapeParityAndFailClosed.CorruptedHTTPStatus = 200
				r.RealShapeParityAndFailClosed.CorruptedRejected = false
			},
			wantErr: "status=200",
		},
		{
			name: "nonzero weight reupload",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.RealShapeParityAndFailClosed.WeightReuploadBytes = 1024
			},
			wantErr: "weight_reupload_bytes=1024",
		},
		{
			name: "dropped concurrent requests",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.GraphRecaptureSafe.DroppedRequests = 1
			},
			wantErr: "dropped_requests=1",
		},
		{
			name: "non-monotonic graph generation",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.GraphRecaptureSafe.GraphGenerationBefore = 3
				r.GraphRecaptureSafe.ActiveGraphGeneration = 2
			},
			wantErr: "not monotonic",
		},
		{
			name: "rollback generation not zero",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.RollbackVerified.GenerationAfter = 1
			},
			wantErr: "generation_after=1",
		},
		{
			name: "rollback greedy mismatch",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.RollbackVerified.GreedyHashAfter = "cafebabe"
			},
			wantErr: "greedy_hash_after",
		},
		{
			name: "hw-witnessed without physical gpu",
			mutate: func(r *HotReloadHWWitnessReceipt) {
				r.PhysicalGPU = false
			},
			wantErr: "physical_gpu=true",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := validWitnessReceiptFixture()
			tc.mutate(&r)
			err := ValidateHotReloadHWWitness(r)
			if err == nil {
				t.Fatalf("expected error containing %q, got nil", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err=%q, want substring %q", err.Error(), tc.wantErr)
			}
		})
	}
}
