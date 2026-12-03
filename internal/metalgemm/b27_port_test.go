package metalgemm

import (
	"errors"
	"sync/atomic"
	"testing"
)

func TestB27RoundPipeliningOverlapAndPoll(t *testing.T) {
	pipe, err := NewRoundPipeline(RoundPipelineConfig{
		MaxDraftDepth:       4,
		EnableEarlyProposal: true,
		EnableAsyncReplay:   true,
	})
	if err != nil {
		t.Fatalf("NewRoundPipeline failed: %v", err)
	}

	overlapped0, err := pipe.SubmitEarlyProposal(0, []int32{10, 11, 12})
	if err != nil {
		t.Fatalf("SubmitEarlyProposal(0) failed: %v", err)
	}
	if overlapped0 {
		t.Fatal("round 0 should not be marked overlapped")
	}

	// Poll before completion must return Ready=false.
	if pkt, ready := pipe.PollPacket(0); ready || pkt.Ready {
		t.Fatalf("expected round 0 packet not ready, got %+v", pkt)
	}

	// Submit round 1 early while round 0 is still in flight.
	overlapped1, err := pipe.SubmitEarlyProposal(1, []int32{20, 21})
	if err != nil {
		t.Fatalf("SubmitEarlyProposal(1) failed: %v", err)
	}
	if !overlapped1 {
		t.Fatal("expected round 1 early proposal to overlap with in-flight round 0")
	}

	if err := pipe.CompletePacket(0, 2, 99, nil); err != nil {
		t.Fatalf("CompletePacket(0) failed: %v", err)
	}
	pkt, ready := pipe.PollPacket(0)
	if !ready || pkt.AcceptedCount != 2 || pkt.BonusToken != 99 || pkt.Err != nil {
		t.Fatalf("unexpected polled packet: %+v ready=%v", pkt, ready)
	}

	var replayed atomic.Int32
	if err := pipe.StartAsyncReplay(0, func() error {
		replayed.Add(1)
		return nil
	}); err != nil {
		t.Fatalf("StartAsyncReplay(0) failed: %v", err)
	}
	if err := pipe.WaitReplay(0); err != nil {
		t.Fatalf("WaitReplay(0) failed: %v", err)
	}
	if replayed.Load() != 1 {
		t.Fatalf("expected replay to run once, got %d", replayed.Load())
	}

	rcpt := pipe.Receipt()
	if rcpt.RoundsCompleted != 1 || rcpt.OverlappedProposals != 1 || rcpt.PolledPackets != 2 || rcpt.AsyncReplays != 1 {
		t.Fatalf("unexpected pipeline receipt: %+v", rcpt)
	}
}

func TestB27RoundPipeliningErrorsAndValidation(t *testing.T) {
	if _, err := NewRoundPipeline(RoundPipelineConfig{MaxDraftDepth: 0}); err == nil {
		t.Fatal("expected error for non-positive MaxDraftDepth")
	}

	pipe, err := NewRoundPipeline(RoundPipelineConfig{
		MaxDraftDepth:       2,
		EnableEarlyProposal: false,
		EnableAsyncReplay:   true,
	})
	if err != nil {
		t.Fatalf("NewRoundPipeline failed: %v", err)
	}

	if _, err := pipe.SubmitEarlyProposal(0, []int32{1, 2, 3}); err == nil {
		t.Fatal("expected error when draft length exceeds MaxDraftDepth")
	}
	if _, err := pipe.SubmitEarlyProposal(0, []int32{1, 2}); err != nil {
		t.Fatalf("SubmitEarlyProposal(0) failed: %v", err)
	}

	wantErr := errors.New("replay device fault")
	if err := pipe.StartAsyncReplay(0, func() error { return wantErr }); err != nil {
		t.Fatalf("StartAsyncReplay(0) failed: %v", err)
	}
	if err := pipe.WaitReplay(0); !errors.Is(err, wantErr) {
		t.Fatalf("expected %v, got %v", wantErr, err)
	}
}
