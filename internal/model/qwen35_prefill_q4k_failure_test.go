package model

import (
	"errors"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

type failNthPanelRunner struct {
	*recordingQwen35PanelRunner
	failOn int

	mu    sync.Mutex
	calls int
}

func (r *failNthPanelRunner) Qwen35MetalForwardSequence(s *Session, ids []int) ([]float32, Qwen35MetalForwardSequenceReceipt, bool, error) {
	r.mu.Lock()
	r.calls++
	n := r.calls
	r.mu.Unlock()
	if n == r.failOn {
		return nil, Qwen35MetalForwardSequenceReceipt{}, true, errors.New("metalgemm: Qwen full-attention device-KV encode failed")
	}
	return r.recordingQwen35PanelRunner.Qwen35MetalForwardSequence(s, ids)
}

func (r *failNthPanelRunner) callCount() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.calls
}

func newFailureSessionRunner() *recordingQwen35PanelRunner {
	return &recordingQwen35PanelRunner{Qwen35GDNPreprojectedSequenceBackend: newFakeQwen35GDNSequenceBackend()}
}

type failDeviceKVPanelRunner struct {
	*fakeQwen35GDNSequenceBackend
	mu            sync.Mutex
	calls         int
	failOn        int
	reconciles    int
	reconcileBase int
	reconcileRows int
}

func (r *failDeviceKVPanelRunner) Qwen35MetalForwardSequence(s *Session, ids []int) ([]float32, Qwen35MetalForwardSequenceReceipt, bool, error) {
	r.mu.Lock()
	r.calls++
	n := r.calls
	r.mu.Unlock()
	if n == r.failOn {
		return nil, Qwen35MetalForwardSequenceReceipt{}, true, errors.New("metalgemm: Qwen full-attention device-KV encode failed")
	}
	if s != nil {
		s.q4kHybridPrefillDevicePanels++
		s.q4kHybridPrefillDeviceRows += len(ids)
	}
	return make([]float32, 256), Qwen35MetalForwardSequenceReceipt{
		Path: Qwen35MetalGDNSequenceForwardPath, Available: true,
		SelectorState: Qwen35MetalSequenceSelectorOn, EvidenceState: Qwen35MetalSequenceEvidenceExecuted,
		Tokens: len(ids), CommandBuffers: 1, TerminalWaits: 1, Committed: true, CompletedWait: true,
	}, true, nil
}

func (r *failDeviceKVPanelRunner) Qwen35MetalForwardSequenceReceipt() (Qwen35MetalForwardSequenceReceipt, bool) {
	return Qwen35MetalForwardSequenceReceipt{}, false
}

func (r *failDeviceKVPanelRunner) AdmitDeviceKV(_ *Session, _ int) *metalgemm.DeviceKV {
	return &metalgemm.DeviceKV{}
}

func (r *failDeviceKVPanelRunner) DetachDeviceKV() *metalgemm.DeviceKV {
	return &metalgemm.DeviceKV{}
}

func (r *failDeviceKVPanelRunner) ReconcileDeviceKV(_ *Session, base, rows int) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.reconciles++
	r.reconcileBase, r.reconcileRows = base, rows
	return nil
}

func (r *failDeviceKVPanelRunner) geometry() (reconciles, base, rows int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.reconciles, r.reconcileBase, r.reconcileRows
}

func newPanelFailureSession(t *testing.T, runner Qwen35GDNPreprojectedSequenceBackend) *Session {
	t.Helper()
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	m.Quantize()
	fillQ4KMajority(t, m, cfg)
	s := m.NewSession()
	t.Cleanup(s.Close)
	s.Q4K, s.MetalQ4K = true, true
	backend := newFakeQwen35GDNSequenceBackend()
	layers := make([]Qwen35GDNAuxState, cfg.NumLayers)
	geom := s.qwen35GDNSequenceGeometry()
	for l := 0; l < cfg.NumLayers; l++ {
		if !cfg.isLinearAttnLayer(l) {
			continue
		}
		st, err := backend.NewQwen35GDNAuxState(l, geom)
		if err != nil {
			t.Fatalf("allocate aux state for layer %d: %v", l, err)
		}
		layers[l] = st
	}
	s.qwen35HAL = &qwen35HALState{sequenceAccepted: true, sequenceBackend: runner, sequenceLayers: layers}
	return s
}

func TestPrefillQwen35HybridQ4KPanelFailureDoesNotPanic(t *testing.T) {
	runner := &failNthPanelRunner{recordingQwen35PanelRunner: newFailureSessionRunner(), failOn: 2}
	s := newPanelFailureSession(t, runner)

	defer func() {
		if rec := recover(); rec != nil {
			t.Fatalf("pre-commit panel decline panicked out of tryPrefillQwen35HybridQ4K: %v", rec)
		}
	}()
	ids := make([]int, 2*metalgemm.PromptPanelMaxTokens)
	for i := range ids {
		ids[i] = i % 512
	}
	if _, accepted := s.tryPrefillQwen35HybridQ4K(ids, false); !accepted {
		t.Fatal("panel-decline walk returned accepted=false, want the fail-open host path to accept")
	}
	if s.q4kHybridPrefillChunks < 1 {
		t.Fatalf("host fallback did not run after a mid-walk panel decline: chunks=%d", s.q4kHybridPrefillChunks)
	}
	const executedRows = metalgemm.PromptPanelMaxTokens
	if got := s.Cache.Len(); got != len(ids)-executedRows {
		t.Fatalf("host remainder len after a mid-walk decline=%d, want %d", got, len(ids)-executedRows)
	}
	agg := s.Qwen35MetalForwardSequenceReceipt()
	if agg.Tokens != len(ids) {
		t.Fatalf("aggregate receipt Tokens=%d, want %d (no token skipped across the declined panel)", agg.Tokens, len(ids))
	}
}

func TestPrefillQwen35HybridQ4KDeviceKVPanelFailureReconcilesExecutedRows(t *testing.T) {
	runner := &failDeviceKVPanelRunner{
		fakeQwen35GDNSequenceBackend: newFakeQwen35GDNSequenceBackend(),
		failOn:                       2,
	}
	s := newPanelFailureSession(t, runner)

	defer func() {
		if rec := recover(); rec != nil {
			t.Fatalf("device-KV panel decline panicked out of tryPrefillQwen35HybridQ4K: %v", rec)
		}
	}()
	ids := make([]int, 2*metalgemm.PromptPanelMaxTokens)
	for i := range ids {
		ids[i] = i % 512
	}
	if _, accepted := s.tryPrefillQwen35HybridQ4K(ids, false); !accepted {
		t.Fatal("device-KV panel-decline walk returned accepted=false, want the fail-open host path to accept")
	}

	reconciles, base, rows := runner.geometry()
	if reconciles != 1 {
		t.Fatalf("ReconcileDeviceKV calls=%d, want exactly 1", reconciles)
	}
	if base != 0 {
		t.Fatalf("reconcile base=%d, want 0 for a fresh session", base)
	}
	if rows != metalgemm.PromptPanelMaxTokens {
		t.Fatalf("reconcile rows=%d, want %d (executed panel only, not the planned %d)", rows, metalgemm.PromptPanelMaxTokens, len(ids))
	}
	if got := s.Cache.Len(); got != len(ids)-rows {
		t.Fatalf("host remainder len after a device-panel decline=%d, want %d", got, len(ids)-rows)
	}
	if s.q4kHybridPrefillChunks < 1 {
		t.Fatal("host remainder path did not run after the device panel declined")
	}
	agg := s.Qwen35MetalForwardSequenceReceipt()
	if agg.Tokens != len(ids) {
		t.Fatalf("aggregate receipt Tokens=%d, want %d", agg.Tokens, len(ids))
	}
}

func TestPrefillQwen35HybridQ4KFirstPanelFailureFallsBack(t *testing.T) {
	runner := &failNthPanelRunner{recordingQwen35PanelRunner: newFailureSessionRunner(), failOn: 1}
	s := newPanelFailureSession(t, runner)

	defer func() {
		if rec := recover(); rec != nil {
			t.Fatalf("first-panel decline panicked: %v", rec)
		}
	}()
	ids := make([]int, 256)
	for i := range ids {
		ids[i] = i % 512
	}
	if _, accepted := s.tryPrefillQwen35HybridQ4K(ids, false); !accepted {
		t.Fatal("first-panel decline returned accepted=false, want the fail-open host path to accept")
	}
	if s.q4kHybridPrefillDevicePanels != 0 || s.q4kHybridPrefillDeviceRows != 0 {
		t.Fatalf("first-panel decline recorded device work (%d, %d), want 0",
			s.q4kHybridPrefillDevicePanels, s.q4kHybridPrefillDeviceRows)
	}
	if s.q4kHybridPrefillChunks < 1 {
		t.Fatalf("full host path did not run after a first-panel decline: chunks=%d", s.q4kHybridPrefillChunks)
	}
	if got := s.Cache.Len(); got != len(ids) {
		t.Fatalf("cache len after first-panel decline=%d, want %d", got, len(ids))
	}
}

type postCommitFailRunner struct{ *recordingQwen35PanelRunner }

func (r *postCommitFailRunner) Qwen35MetalForwardSequence(s *Session, ids []int) ([]float32, Qwen35MetalForwardSequenceReceipt, bool, error) {
	return nil, Qwen35MetalForwardSequenceReceipt{
		Path:      Qwen35MetalGDNSequenceForwardPath,
		Available: true,
		Committed: true,
	}, true, errors.New("metalgemm: incomplete Qwen graph receipt")
}

func TestPrefillQwen35HybridQ4KPostCommitFailureStaysFailClosed(t *testing.T) {
	runner := &postCommitFailRunner{recordingQwen35PanelRunner: newFailureSessionRunner()}
	s := newPanelFailureSession(t, runner)

	defer func() {
		rec := recover()
		if rec == nil {
			t.Fatal("post-commit failure fail-opened; want the fail-closed panic that retires the poisoned route")
		}
		var seq *Qwen35GDNSequenceOperationError
		if !errors.As(rec.(error), &seq) {
			t.Fatalf("post-commit failure panicked with %T (%v), want *Qwen35GDNSequenceOperationError", rec, rec)
		}
	}()
	s.tryPrefillQwen35HybridQ4K(make([]int, 256), false)
	t.Fatal("post-commit failure returned normally instead of failing closed")
}
