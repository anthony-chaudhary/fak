package modelengine

import (
	"errors"
	"testing"
)

func TestDPCoherentVoteAndAdmission(t *testing.T) {
	// Any rank with waiting prefill forces collective prefill.
	phase := VoteDPPhase([]DPRankVote{
		{Rank: 0, HasRunningDecode: true, RunningTokens: 128},
		{Rank: 1, HasWaitingPrefill: true, HasRunningDecode: true, WaitingTokens: 64},
	})
	if phase != DPPhasePrefill {
		t.Fatalf("got phase %v, want %v", phase, DPPhasePrefill)
	}

	// Only decode running across ranks -> decode.
	phase = VoteDPPhase([]DPRankVote{
		{Rank: 0, HasRunningDecode: true},
		{Rank: 1, HasRunningDecode: false},
	})
	if phase != DPPhaseDecode {
		t.Fatalf("got phase %v, want %v", phase, DPPhaseDecode)
	}

	if got := VoteDPPhase([]DPRankVote{{Rank: 0}, {Rank: 1}}); got != DPPhaseIdle {
		t.Fatalf("got phase %v, want %v", got, DPPhaseIdle)
	}

	// Impossible block or state capacity fails closed.
	_, err := PlanCoherentPromptAdmission(DPAdmissionRequest{
		PromptTokens:     32,
		NeededBlocks:     10,
		FreeBlocks:       8,
		MaxBlocks:        8,
		NeededStateSlots: 1,
		FreeStateSlots:   2,
		MaxStateSlots:    2,
	})
	if !errors.Is(err, ErrDPImpossibleAllocation) {
		t.Fatalf("expected ErrDPImpossibleAllocation, got %v", err)
	}

	// Transient state slot exhaustion defers instead of rejecting.
	dec, err := PlanCoherentPromptAdmission(DPAdmissionRequest{
		PromptTokens:        32,
		PartiallyPrefetched: true,
		NeededBlocks:        2,
		FreeBlocks:          4,
		MaxBlocks:           8,
		NeededStateSlots:    2,
		FreeStateSlots:      1,
		MaxStateSlots:       4,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if dec.Admitted || !dec.Defer || !dec.HeadPriority {
		t.Fatalf("expected deferred head-priority decision, got %+v", dec)
	}

	// Image span [40, 80) must not be split at budget 64; chunk pulls back to 40.
	dec, err = PlanCoherentPromptAdmission(DPAdmissionRequest{
		PromptTokens:     120,
		TokenBudget:      64,
		MaxChunkTokens:   100,
		ImageSpans:       []ImageSpan{{Start: 40, End: 80}},
		NeededBlocks:     4,
		FreeBlocks:       8,
		MaxBlocks:        16,
		NeededStateSlots: 1,
		FreeStateSlots:   2,
		MaxStateSlots:    4,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !dec.Admitted || !dec.AdjustedForImage || dec.ChunkEnd != 40 || dec.AdmitTokens != 40 {
		t.Fatalf("expected chunk boundary adjusted to 40, got %+v", dec)
	}

	// Partially prefetched requests stay at the head of waiting queue.
	sorted := SortDPWaitingQueue([]DPAdmissionRequest{
		{RequestID: "new-1", PartiallyPrefetched: false},
		{RequestID: "cont-1", PartiallyPrefetched: true},
		{RequestID: "new-2", PartiallyPrefetched: false},
		{RequestID: "cont-2", PartiallyPrefetched: true},
	})
	if sorted[0].RequestID != "cont-1" || sorted[1].RequestID != "cont-2" {
		t.Fatalf("expected partially prefetched requests first, got %+v", sorted)
	}
}

func TestTieredPDLoadBalance(t *testing.T) {
	prefillWorkers := []PrefillWorkerLoad{
		{
			WorkerID:     "p-short-busy",
			Tier:         ContextTier{Name: "4k", MaxTokens: 4096, ComputeQuota: 1000},
			QueuedTokens: 800,
		},
		{
			WorkerID:     "p-short-free",
			Tier:         ContextTier{Name: "4k", MaxTokens: 4096, ComputeQuota: 1000},
			QueuedTokens: 200,
		},
		{
			WorkerID:     "p-long",
			Tier:         ContextTier{Name: "32k", MaxTokens: 32768, ComputeQuota: 4000},
			QueuedTokens: 0,
		},
	}

	pw, ok := SelectPrefillWorker(prefillWorkers, 2048, 300)
	if !ok || pw.WorkerID != "p-short-free" {
		t.Fatalf("expected p-short-free, got %+v (ok=%v)", pw, ok)
	}

	// Long prompt must skip 4k tier and pick 32k tier.
	pw, ok = SelectPrefillWorker(prefillWorkers, 16384, 500)
	if !ok || pw.WorkerID != "p-long" {
		t.Fatalf("expected p-long, got %+v (ok=%v)", pw, ok)
	}

	// Decode balances request count and KV length jointly.
	decodeWorkers := []DecodeWorkerLoad{
		{WorkerID: "d-heavy-kv", ActiveRequests: 1, MaxRequests: 10, TotalKVTokens: 9000, MaxKVTokens: 10000},
		{WorkerID: "d-balanced", ActiveRequests: 2, MaxRequests: 10, TotalKVTokens: 2000, MaxKVTokens: 10000},
	}
	dw, ok := SelectDecodeWorker(decodeWorkers, 512)
	if !ok || dw.WorkerID != "d-balanced" {
		t.Fatalf("expected d-balanced, got %+v (ok=%v)", dw, ok)
	}
}
