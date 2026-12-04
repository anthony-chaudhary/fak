package modelengine

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestNativeAdmissionReleasesRejectedReservation(t *testing.T) {
	s := NewNativeScheduler(model.NewSynthetic(SyntheticConfig()))
	defer s.Close()
	s.SetMaxRunning(1)
	s.SetKVPreemptionPolicy(NativePreemptionPolicy{Mode: NativePreemptRecompute, MaxBlocks: 1, BlockTokens: 4})
	if err := s.SetTransferAdmission(1, 1); err != nil {
		t.Fatal(err)
	}
	if _, err := s.AdmitTokenIDs(t.Context(), "oversize", []int{1, 2, 3, 4, 5}); !errors.Is(err, ErrNativePromptExceedsKVCapacity) {
		t.Fatalf("oversize: %v", err)
	}
	req, err := s.AdmitTokenIDs(t.Context(), "next", []int{1})
	if err != nil {
		t.Fatalf("next admission: %v", err)
	}
	req.Cancel()
	for range req.Tokens() {
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestNativeAdmissionResizeKeepsActiveReservations(t *testing.T) {
	s := NewNativeScheduler(model.NewSynthetic(SyntheticConfig()))
	defer s.Close()
	if err := s.SetTransferAdmission(2, 1); err != nil {
		t.Fatal(err)
	}
	holdCapacityNativeDecode(t, s)
	call := &abi.ToolCall{Tool: "a", Meta: map[string]string{"kv_transfer": "1"}}
	first, err := s.Admit(t.Context(), call)
	if err != nil {
		t.Fatal(err)
	}
	defer first.Cancel()
	if err := s.SetTransferAdmission(3, 1); err != nil {
		t.Fatal(err)
	}
	second, err := s.Admit(t.Context(), call)
	if second != nil {
		second.Cancel()
	}
	if !errors.Is(err, ErrTransferAdmissionDeferred) {
		t.Fatalf("second transfer: %v", err)
	}
	first.Cancel()
	for range first.Tokens() {
	}
	if stats, ok := s.TransferAdmissionStats(); !ok || stats.TransferUsed != 0 || stats.ExecutionCap != 3 {
		t.Fatalf("transfer admission after release: %+v, %v", stats, ok)
	}
	retry, err := s.Admit(t.Context(), call)
	if err != nil {
		t.Fatalf("retry transfer: %v", err)
	}
	retry.Cancel()
	for range retry.Tokens() {
	}
}

func TestNativeAdmissionReleasesOriginalKVLoadBookkeeper(t *testing.T) {
	s := NewNativeScheduler(model.NewSynthetic(SyntheticConfig()))
	defer s.Close()
	holdCapacityNativeDecode(t, s)
	if err := s.EnableKVLoadBookkeeping(1); err != nil {
		t.Fatal(err)
	}
	owner := s.kvLoadBookkeeper
	req, err := s.AdmitTokenIDs(t.Context(), "original", []int{1})
	if err != nil {
		t.Fatal(err)
	}
	defer req.Cancel()
	if stats := owner.Aggregates(); stats.FreeBlocks != 0 {
		t.Fatalf("original bookkeeper after admission: %+v", stats)
	}
	if err := s.EnableKVLoadBookkeeping(2); err != nil {
		t.Fatal(err)
	}
	req.Cancel()
	for range req.Tokens() {
	}
	if stats := owner.Aggregates(); stats != (KVLoadAggregates{FreeBlocks: 1}) {
		t.Fatalf("original bookkeeper after release: %+v", stats)
	}
	if stats, ok := s.KVLoadAggregates(); !ok || stats != (KVLoadAggregates{FreeBlocks: 2}) {
		t.Fatalf("replacement bookkeeper after release: %+v, %v", stats, ok)
	}
}
