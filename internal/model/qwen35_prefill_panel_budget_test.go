package model

import (
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

type recordingQwen35PanelRunner struct {
	Qwen35GDNPreprojectedSequenceBackend
	mu      sync.Mutex
	calls   int
	lengths []int
}

func (r *recordingQwen35PanelRunner) Qwen35MetalForwardSequence(_ *Session, ids []int) ([]float32, Qwen35MetalForwardSequenceReceipt, bool, error) {
	r.mu.Lock()
	r.calls++
	r.lengths = append(r.lengths, len(ids))
	r.mu.Unlock()
	receipt := Qwen35MetalForwardSequenceReceipt{
		Path:           Qwen35MetalGDNSequenceForwardPath,
		Available:      true,
		SelectorState:  Qwen35MetalSequenceSelectorOn,
		EvidenceState:  Qwen35MetalSequenceEvidenceExecuted,
		Tokens:         len(ids),
		CommandBuffers: 1,
		TerminalWaits:  1,
		Committed:      true,
		CompletedWait:  true,
	}
	return make([]float32, 256), receipt, true, nil
}

func (r *recordingQwen35PanelRunner) Qwen35MetalForwardSequenceReceipt() (Qwen35MetalForwardSequenceReceipt, bool) {
	return Qwen35MetalForwardSequenceReceipt{}, false
}

func (r *recordingQwen35PanelRunner) snapshot() (int, []int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.calls, append([]int(nil), r.lengths...)
}

type deviceKVRecorder struct {
	recordingQwen35PanelRunner
	admit bool

	mu             sync.Mutex
	admits         int
	detaches       int
	reconciles     int
	reconcileBase  int
	reconcileRows  int
	reconcileErr   error
	attachedTokens int
}

func (d *deviceKVRecorder) AdmitDeviceKV(_ *Session, tokens int) *metalgemm.DeviceKV {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.admits++
	if !d.admit {
		return nil
	}
	d.attachedTokens = tokens
	return &metalgemm.DeviceKV{}
}

func (d *deviceKVRecorder) Qwen35MetalForwardSequence(s *Session, ids []int) ([]float32, Qwen35MetalForwardSequenceReceipt, bool, error) {
	if s != nil {
		d.mu.Lock()
		admitted := d.admit
		d.mu.Unlock()
		if admitted {
			s.q4kHybridPrefillDevicePanels++
			s.q4kHybridPrefillDeviceRows += len(ids)
		}
	}
	return d.recordingQwen35PanelRunner.Qwen35MetalForwardSequence(s, ids)
}

func (d *deviceKVRecorder) DetachDeviceKV() *metalgemm.DeviceKV {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.detaches++
	return &metalgemm.DeviceKV{}
}

func (d *deviceKVRecorder) ReconcileDeviceKV(_ *Session, base, rows int) error {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.reconciles++
	d.reconcileBase, d.reconcileRows = base, rows
	return d.reconcileErr
}

func (d *deviceKVRecorder) deviceSnapshot() (admits, detaches, reconciles, base, rows, tokens int) {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.admits, d.detaches, d.reconciles, d.reconcileBase, d.reconcileRows, d.attachedTokens
}

func newPanelBudgetSession(t *testing.T) (*Session, *recordingQwen35PanelRunner) {
	t.Helper()
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	runner := &recordingQwen35PanelRunner{}
	s := m.NewSession()
	t.Cleanup(s.Close)
	s.Q4K, s.MetalQ4K = true, true
	s.qwen35HAL = &qwen35HALState{
		sequenceAccepted: true,
		sequenceBackend:  runner,
		sequenceLayers:   make([]Qwen35GDNAuxState, cfg.NumLayers),
	}
	return s, runner
}

func TestPrefillPanelRoundTripBudget(t *testing.T) {
	const promptTokens = PrefillPanelRoundTripBudgetPromptTokens
	const oldPanelTokens = 32
	const oldPanelRoundTrips = promptTokens / oldPanelTokens // the pre-#13041 shape: 8

	s, runner := newPanelBudgetSession(t)
	qwen35MetalReceiptSourceRevision = "panel-witness-source-revision"
	qwen35MetalReceiptArtifactSHA256 = "panel-witness-artifact-sha256"
	defer func() {
		qwen35MetalReceiptSourceRevision = ""
		qwen35MetalReceiptArtifactSHA256 = ""
	}()
	ids := make([]int, promptTokens)
	for i := range ids {
		ids[i] = i % 512
	}
	if _, accepted := s.tryPrefillQwen35HybridQ4K(ids, false); !accepted {
		t.Fatalf("tryPrefillQwen35HybridQ4K declined a %d-token prompt, want accepted", promptTokens)
	}

	calls, lengths := runner.snapshot()
	if calls == 0 {
		t.Fatal("panel walk issued no panels")
	}
	for _, l := range lengths {
		if l < 1 || l > metalgemm.PromptPanelMaxTokens {
			t.Fatalf("panel length %d outside the witnessed [1,%d] range (lengths=%v)", l, metalgemm.PromptPanelMaxTokens, lengths)
		}
	}

	agg := s.Qwen35MetalForwardSequenceReceipt()
	if agg.EvidenceState != Qwen35MetalSequenceEvidenceExecuted {
		t.Fatalf("aggregate receipt evidence=%q, want executed (receipt=%+v)", agg.EvidenceState, agg)
	}
	if agg.Tokens != promptTokens {
		t.Fatalf("aggregate Tokens=%d, want %d", agg.Tokens, promptTokens)
	}
	if agg.SourceRevision != "panel-witness-source-revision" || agg.ArtifactSHA256 != "panel-witness-artifact-sha256" {
		t.Fatalf("aggregate receipt provenance revision=%q artifact=%q, want the build stamps",
			agg.SourceRevision, agg.ArtifactSHA256)
	}

	if agg.CommandBuffers > PrefillPanelRoundTripBudget {
		t.Fatalf("prefill CommandBuffers=%d exceeds PrefillPanelRoundTripBudget=%d for a %d-token prompt",
			agg.CommandBuffers, PrefillPanelRoundTripBudget, promptTokens)
	}
	if agg.TerminalWaits > PrefillPanelRoundTripBudget {
		t.Fatalf("prefill TerminalWaits=%d exceeds PrefillPanelRoundTripBudget=%d for a %d-token prompt",
			agg.TerminalWaits, PrefillPanelRoundTripBudget, promptTokens)
	}

	if oldPanelRoundTrips <= PrefillPanelRoundTripBudget {
		t.Fatalf("control is vacuous: old panel round-trips=%d <= budget=%d", oldPanelRoundTrips, PrefillPanelRoundTripBudget)
	}
	if agg.CommandBuffers >= oldPanelRoundTrips {
		t.Fatalf("round-trips did not collapse: CommandBuffers=%d >= old per-32 count=%d", agg.CommandBuffers, oldPanelRoundTrips)
	}
}

func TestPrefillPanelRoundTripBudgetDeclineFallsBack(t *testing.T) {
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	s := m.NewSession()
	t.Cleanup(s.Close)
	s.Q4K, s.MetalQ4K = true, true
	s.qwen35HAL = &qwen35HALState{
		sequenceAccepted: false,
		sequenceBackend:  &recordingQwen35PanelRunner{},
		sequenceLayers:   make([]Qwen35GDNAuxState, cfg.NumLayers),
	}
	if _, accepted := s.tryPrefillQwen35HybridQ4K(make([]int, 96), false); !accepted {
		t.Fatal("declined-sequence session returned accepted=false, want the fail-open host path to accept")
	}
	if r := s.Qwen35MetalForwardSequenceReceipt(); r.EvidenceState == Qwen35MetalSequenceEvidenceExecuted {
		t.Fatalf("declined admission fabricated executed panel evidence: %+v", r)
	}
}

func newDeviceKVSession(t *testing.T, admit bool) (*Session, *deviceKVRecorder) {
	t.Helper()
	cfg := qwen35HybridQ4KTestCfg()
	m := NewSynthetic(cfg)
	rec := &deviceKVRecorder{admit: admit}
	s := m.NewSession()
	t.Cleanup(s.Close)
	s.Q4K, s.MetalQ4K = true, true
	s.qwen35HAL = &qwen35HALState{
		sequenceAccepted: true,
		sequenceBackend:  rec,
		sequenceLayers:   make([]Qwen35GDNAuxState, cfg.NumLayers),
	}
	return s, rec
}

func TestPrefillQwen35HybridQ4KDeviceKVReceiptCollapse(t *testing.T) {
	const promptTokens = 2 * metalgemm.PromptPanelMaxTokens
	s, rec := newDeviceKVSession(t, true)
	ids := make([]int, promptTokens)
	for i := range ids {
		ids[i] = i % 512
	}
	if _, accepted := s.tryPrefillQwen35HybridQ4K(ids, false); !accepted {
		t.Fatalf("tryPrefillQwen35HybridQ4K declined a %d-token prompt, want accepted", promptTokens)
	}

	calls, _ := rec.snapshot()
	admits, detaches, reconciles, base, rows, tokens := rec.deviceSnapshot()
	if admits != 1 {
		t.Fatalf("AdmitDeviceKV calls=%d, want 1 (one pair per walk)", admits)
	}
	if tokens != promptTokens {
		t.Fatalf("AdmitDeviceKV tokens=%d, want %d", tokens, promptTokens)
	}
	if reconciles != 1 {
		t.Fatalf("ReconcileDeviceKV calls=%d, want exactly 1 terminal reconcile", reconciles)
	}
	if detaches < 1 {
		t.Fatalf("DetachDeviceKV calls=%d, want at least 1", detaches)
	}
	if base != 0 {
		t.Fatalf("reconcile base=%d, want 0 for a fresh session", base)
	}
	if rows != promptTokens {
		t.Fatalf("reconcile rows=%d, want %d (the panel-covered rows)", rows, promptTokens)
	}
	if got := s.q4kHybridPrefillDevicePanels; got != calls {
		t.Fatalf("emulated device panels=%d, want %d (every executed panel)", got, calls)
	}
	if got := s.q4kHybridPrefillDeviceRows; got != promptTokens {
		t.Fatalf("emulated device rows=%d, want %d", got, promptTokens)
	}
	if calls != 2 {
		t.Fatalf("panel calls=%d, want 2 full-width panels", calls)
	}

	agg := s.Qwen35MetalForwardSequenceReceipt()
	if agg.CommandBuffers > 2 {
		t.Fatalf("prefill CommandBuffers=%d, want at most one per panel (2)", agg.CommandBuffers)
	}
}

func TestPrefillQwen35HybridQ4KDeviceKVDeclineStaysHost(t *testing.T) {
	const promptTokens = 256
	s, rec := newDeviceKVSession(t, false)
	beforeLen := s.Cache.Len()
	ids := make([]int, promptTokens)
	for i := range ids {
		ids[i] = i % 512
	}
	if _, accepted := s.tryPrefillQwen35HybridQ4K(ids, false); !accepted {
		t.Fatalf("declined device path returned accepted=false, want the fail-open host path to accept")
	}
	admits, detaches, reconciles, _, _, _ := rec.deviceSnapshot()
	if admits != 1 {
		t.Fatalf("AdmitDeviceKV calls=%d, want 1 (the walk always probes admission)", admits)
	}
	if reconciles != 0 || detaches != 0 {
		t.Fatalf("declined admission reconciled/detached: reconciles=%d detaches=%d", reconciles, detaches)
	}
	if s.q4kHybridPrefillDevicePanels != 0 || s.q4kHybridPrefillDeviceRows != 0 {
		t.Fatalf("declined admission recorded device counters (%d, %d), want 0",
			s.q4kHybridPrefillDevicePanels, s.q4kHybridPrefillDeviceRows)
	}
	if got := s.Cache.Len(); got != beforeLen {
		t.Fatalf("declined admission mutated the host cache prefix: len=%d, want %d", got, beforeLen)
	}
}
