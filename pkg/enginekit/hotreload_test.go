package enginekit

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func testHotReloadEngine(t *testing.T, locked bool) Engine {
	t.Helper()
	cyber := CyberPolicy{
		Posture:        CyberDefaultOpen,
		SignedReceipts: true,
	}
	if locked {
		cyber.LockedFloors = []string{"tenant_isolation", "signed_receipts"}
		cyber.TenantIsolation = true
		cyber.ZeroEgress = true
	}
	eng, err := New("hotreload-test-engine", "0.1.0").
		WithHardware(HardwareTarget{Backend: "cuda", Device: "workstation", VRAMGB: 16, Count: 1}).
		WithModel(ModelTarget{ID: "qwen3.8-8b", Family: "qwen3.8", Format: "gguf", ContextWindow: 32768}).
		WithUseCase(UseCaseProfile{Audience: "local-dev", UseCase: "hotreload"}).
		WithComponent(Component{
			ID:    "decode-v1",
			Plane: PlaneDecoding,
			Provenance: Provenance{
				Source:  "builtin",
				Version: "1.0.0",
			},
		}).
		WithCyber(cyber).
		Build()
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	return eng
}

func makeDecodeHook(prefix string, tau float64) *Hooks {
	return &Hooks{
		DecodeStep: func(_ context.Context, _ EngineSpec, req TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
			return DecodeResult{
				Tokens:      4,
				Text:        prefix + ":" + req.Prompt,
				TauMsPerTok: tau,
				TTFTMs:      12.0,
				KVPressure:  0.12,
			}, nil
		},
	}
}

func TestHotReloadAtomicSwapAndConcurrentTurns(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("v1", 10.0))

	ctx := context.Background()
	var wg sync.WaitGroup
	errCh := make(chan error, 64)
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(worker int) {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				rec, err := r.ExecuteTurn(ctx, TurnRequest{
					SessionID: "sess",
					TenantID:  "tenant",
					Prompt:    "hello",
					MaxTokens: 4,
				})
				if err != nil {
					errCh <- err
					return
				}
				switch rec.Generation {
				case 1:
					if !strings.HasPrefix(rec.Decode.Text, "v1:") {
						errCh <- errors.New("torn state: gen 1 with non-v1 text")
						return
					}
				case 2:
					if !strings.HasPrefix(rec.Decode.Text, "v2:") {
						errCh <- errors.New("torn state: gen 2 with non-v2 text")
						return
					}
				default:
					errCh <- errors.New("unexpected generation")
					return
				}
			}
		}(g)
	}

	rec, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		Hook:        makeDecodeHook("v2", 4.0),
		Provenance:  Provenance{Source: "test", Version: "2.0.0"},
	})
	wg.Wait()
	close(errCh)

	for e := range errCh {
		t.Fatalf("concurrent turn error: %v", e)
	}
	if err != nil {
		t.Fatalf("HotReload: %v", err)
	}
	if rec.Status != HotReloadApplied || rec.PreviousGeneration != 1 || rec.Generation != 2 {
		t.Fatalf("unexpected receipt: %+v", rec)
	}
	if rec.Delta.Verdict != VerdictImproved || rec.Delta.SpeedupX < 2.0 {
		t.Fatalf("expected improved speedup >= 2.0, got %+v", rec.Delta)
	}
	if r.Generation() != 2 {
		t.Fatalf("Generation() = %d, want 2", r.Generation())
	}
	inv := r.Components()
	if inv.Generation != 2 || len(inv.History) != 1 {
		t.Fatalf("unexpected inventory: %+v", inv)
	}
}

func TestHotReloadParityRejection(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("oracle", 10.0))

	rec, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID:   "decode-v1",
		Plane:         PlaneDecoding,
		Hook:          makeDecodeHook("divergent", 5.0),
		RequireParity: true,
	})
	if err != nil {
		t.Fatalf("HotReload: %v", err)
	}
	if rec.Status != HotReloadRejected || rec.Parity.Passed || !rec.Parity.Checked {
		t.Fatalf("expected parity rejection, got %+v", rec)
	}
	if r.Generation() != 1 {
		t.Fatalf("Generation() = %d, want 1", r.Generation())
	}
	turnRec, err := r.ExecuteTurn(context.Background(), TurnRequest{Prompt: "check", MaxTokens: 4})
	if err != nil {
		t.Fatalf("ExecuteTurn: %v", err)
	}
	if !strings.HasPrefix(turnRec.Decode.Text, "oracle:") {
		t.Fatalf("expected oracle hook preserved, got %q", turnRec.Decode.Text)
	}
}

func TestHotReloadAutoRollbackOnRegression(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("v1", 10.0))

	rec, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID:            "decode-v1",
		Plane:                  PlaneDecoding,
		Hook:                   makeDecodeHook("v1", 20.0),
		RequireParity:          true,
		RollbackOnRegression:   true,
		RegressionTolerancePct: 2.0,
	})
	if err != nil {
		t.Fatalf("HotReload: %v", err)
	}
	if rec.Status != HotReloadRolledBack || !rec.AutoRolledBack || rec.RollbackGeneration != 1 {
		t.Fatalf("expected auto rollback, got %+v", rec)
	}
	if rec.Delta.Verdict != VerdictRegressed {
		t.Fatalf("expected regressed verdict, got %+v", rec.Delta)
	}
	if r.Generation() != 1 {
		t.Fatalf("Generation() = %d, want 1", r.Generation())
	}
}

func TestHotReloadExplicitRollback(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("v1", 10.0))
	ctx := context.Background()

	if _, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		Hook:        makeDecodeHook("v2", 8.0),
	}); err != nil {
		t.Fatalf("HotReload v2: %v", err)
	}
	if _, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		Hook:        makeDecodeHook("v3", 6.0),
	}); err != nil {
		t.Fatalf("HotReload v3: %v", err)
	}
	if r.Generation() != 3 {
		t.Fatalf("Generation() = %d, want 3", r.Generation())
	}

	rb2, err := r.Rollback(ctx, 0)
	if err != nil {
		t.Fatalf("Rollback(0): %v", err)
	}
	if rb2.Generation != 2 || rb2.PreviousGeneration != 3 || rb2.Status != HotReloadRolledBack {
		t.Fatalf("unexpected rollback receipt: %+v", rb2)
	}
	turn2, err := r.ExecuteTurn(ctx, TurnRequest{Prompt: "p", MaxTokens: 4})
	if err != nil || !strings.HasPrefix(turn2.Decode.Text, "v2:") {
		t.Fatalf("expected v2 after rollback, got %+v, err=%v", turn2.Decode, err)
	}

	rb1, err := r.Rollback(ctx, 1)
	if err != nil {
		t.Fatalf("Rollback(1): %v", err)
	}
	if rb1.Generation != 1 {
		t.Fatalf("Generation = %d, want 1", rb1.Generation)
	}
	if _, err := r.Rollback(ctx, 0); err == nil {
		t.Fatal("expected error rolling back from generation 1")
	}
}

func TestHotReloadLockedCyberFloorEnforcement(t *testing.T) {
	eng := testHotReloadEngine(t, true)
	r := NewRunner(eng, Hooks{})
	ctx := context.Background()

	cases := []map[string]string{
		{"tenant_isolation": "false"},
		{"signed_receipts": "false"},
		{"zero_egress": "false"},
		{"locked_floors": "tenant_isolation"},
	}
	for _, cfg := range cases {
		_, err := r.HotReload(ctx, HotReloadRequest{
			ComponentID: "cyber-floor",
			Plane:       PlaneCyber,
			Config:      cfg,
		})
		var kerr *Error
		if !errors.As(err, &kerr) || kerr.Code != CodePolicyViolation {
			t.Fatalf("cfg %v -> err = %v, want CodePolicyViolation", cfg, err)
		}
	}
}

func TestHotReloadDryRun(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("v1", 10.0))
	origDigest := r.Engine().SpecDigest()

	rec, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		Hook:        makeDecodeHook("v2", 5.0),
		DryRun:      true,
	})
	if err != nil {
		t.Fatalf("HotReload DryRun: %v", err)
	}
	if rec.Status != HotReloadApplied || r.Generation() != 1 || r.Engine().SpecDigest() != origDigest {
		t.Fatalf("DryRun mutated state: rec=%+v gen=%d", rec, r.Generation())
	}
}

func TestHotReloadKVAndSchedulerPlanes(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("v1", 8.0))

	kvRec, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID: "kv-evictor",
		Plane:       PlaneKVMMU,
		Config:      map[string]string{"policy": "lru-pinned"},
	})
	if err != nil || kvRec.Status != HotReloadApplied || kvRec.Generation != 2 {
		t.Fatalf("kvmmu reload failed: %+v err=%v", kvRec, err)
	}

	schedHook := &Hooks{
		Schedule: func(_ context.Context, _ EngineSpec, _ TurnRequest, _ ControlState) (ScheduleDecision, error) {
			return ScheduleDecision{Admitted: true, BatchSize: 4, Reason: "batch4-hotreload"}, nil
		},
	}
	schedRec, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID: "batch-sched",
		Plane:       PlaneScheduler,
		Hook:        schedHook,
		Config:      map[string]string{"max_batch": "4"},
	})
	if err != nil || schedRec.Status != HotReloadApplied || schedRec.Generation != 3 {
		t.Fatalf("scheduler reload failed: %+v err=%v", schedRec, err)
	}

	turn, err := r.ExecuteTurn(context.Background(), TurnRequest{SessionID: "s", TenantID: "t", Prompt: "hi", MaxTokens: 2})
	if err != nil || turn.Schedule.BatchSize != 4 || turn.Schedule.Reason != "batch4-hotreload" {
		t.Fatalf("unexpected turn after scheduler reload: %+v err=%v", turn, err)
	}

	rb, err := r.Rollback(context.Background(), 2)
	if err != nil || rb.Status != HotReloadRolledBack || r.Generation() != 2 {
		t.Fatalf("rollback to kvmmu gen 2 failed: %+v err=%v", rb, err)
	}
}

func TestHotReloadBaselineProbeCacheAndInvalidation(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	var baselineCalls atomic.Int32
	baseHook := Hooks{
		DecodeStep: func(_ context.Context, _ EngineSpec, req TurnRequest, _ ScheduleDecision, _ ControlState) (DecodeResult, error) {
			baselineCalls.Add(1)
			return DecodeResult{
				Tokens:      4,
				Text:        "base:" + req.Prompt,
				TauMsPerTok: 10.0,
				TTFTMs:      12.0,
				KVPressure:  0.12,
			}, nil
		},
	}
	r := NewRunner(eng, baseHook)
	ctx := context.Background()

	rec1, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID:   "decode-v1",
		Plane:         PlaneDecoding,
		Hook:          makeDecodeHook("divergent", 5.0),
		RequireParity: true,
	})
	if err != nil {
		t.Fatalf("HotReload 1: %v", err)
	}
	if rec1.Timing == nil || rec1.Timing.BaselineCached {
		t.Fatalf("expected uncached baseline on first call, got %+v", rec1.Timing)
	}
	callsAfterFirst := baselineCalls.Load()
	if callsAfterFirst == 0 {
		t.Fatal("expected baseline probe to run")
	}

	rec2, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID:   "decode-v1",
		Plane:         PlaneDecoding,
		Hook:          makeDecodeHook("divergent-2", 4.0),
		RequireParity: true,
	})
	if err != nil {
		t.Fatalf("HotReload 2: %v", err)
	}
	if rec2.Timing == nil || !rec2.Timing.BaselineCached || rec2.Timing.BaselineEvalMs != 0 {
		t.Fatalf("expected cached baseline on second call, got %+v", rec2.Timing)
	}
	if baselineCalls.Load() != callsAfterFirst {
		t.Fatalf("baselineCalls = %d, want %d (cached)", baselineCalls.Load(), callsAfterFirst)
	}

	rec3, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID:   "decode-v1",
		Plane:         PlaneDecoding,
		Hook:          makeDecodeHook("base", 4.0),
		RequireParity: true,
	})
	if err != nil {
		t.Fatalf("HotReload 3: %v", err)
	}
	if rec3.Status != HotReloadApplied || rec3.Generation != 2 {
		t.Fatalf("expected applied gen 2, got %+v", rec3)
	}
	if !rec3.Timing.BaselineCached {
		t.Fatalf("expected cached baseline before gen 2 commit, got %+v", rec3.Timing)
	}

	r.mu.Lock()
	cacheLen := len(r.baselineCache)
	r.mu.Unlock()
	if cacheLen != 0 {
		t.Fatalf("expected baselineCache cleared on generation change, got len=%d", cacheLen)
	}
}

type mockPrecompileLoader struct {
	precompileCount atomic.Int32
	active          atomic.Int32
	maxConcurrent   atomic.Int32
	closedIDs       []string
	mu              sync.Mutex
}

func (m *mockPrecompileLoader) Precompile(_ context.Context, req HotReloadRequest) (string, string, error) {
	if strings.Contains(req.SourcePath, "fail") {
		return "", "", errors.New("compile failed")
	}
	cur := m.active.Add(1)
	for {
		prev := m.maxConcurrent.Load()
		if cur <= prev || m.maxConcurrent.CompareAndSwap(prev, cur) {
			break
		}
	}
	time.Sleep(25 * time.Millisecond)
	m.active.Add(-1)
	m.precompileCount.Add(1)
	return "artifact:" + req.SourcePath, "sha256:precompiled", nil
}

func (m *mockPrecompileLoader) Load(_ context.Context, req HotReloadRequest, _ EngineSpec) (LoadedComponent, error) {
	tau := 8.0
	prefix := "ok"
	switch req.ArtifactPath {
	case "artifact:fast":
		tau = 2.0
	case "artifact:medium":
		tau = 5.0
	case "artifact:slow":
		tau = 20.0
	case "artifact:divergent":
		tau = 1.0
		prefix = "bad"
	}
	src := req.ArtifactPath
	return LoadedComponent{
		Component: Component{
			ID:    req.ComponentID,
			Plane: req.Plane,
		},
		Hooks:          makeDecodeHook(prefix, tau),
		ArtifactDigest: "sha256:" + src,
		Close: func() error {
			m.mu.Lock()
			m.closedIDs = append(m.closedIDs, src)
			m.mu.Unlock()
			return nil
		},
	}, nil
}

func TestHotReloadBatchTournamentAndParallelPrecompile(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("ok", 10.0))
	loader := &mockPrecompileLoader{}
	r.RegisterLoader(PlaneDecoding, loader)

	report, err := r.HotReloadBatch(context.Background(), HotReloadBatchRequest{
		MaxConcurrency:  4,
		ContinueOnError: true,
		SelectBest:      true,
		Candidates: []HotReloadRequest{
			{ComponentID: "decode-v1", Plane: PlaneDecoding, SourcePath: "fail"},
			{ComponentID: "decode-v1", Plane: PlaneDecoding, SourcePath: "divergent", RequireParity: true},
			{ComponentID: "decode-v1", Plane: PlaneDecoding, SourcePath: "slow", RequireParity: true},
			{ComponentID: "decode-v1", Plane: PlaneDecoding, SourcePath: "medium", RequireParity: true},
			{ComponentID: "decode-v1", Plane: PlaneDecoding, SourcePath: "fast", RequireParity: true},
		},
	})
	if err != nil {
		t.Fatalf("HotReloadBatch: %v", err)
	}
	if report.WinnerIndex != 4 || report.WinnerGeneration != 2 || r.Generation() != 2 {
		t.Fatalf("unexpected batch winner: %+v gen=%d", report, r.Generation())
	}
	if !report.BaselineCached || report.CandidatesPerSec <= 0 || report.UsefulProgressRate <= 0 {
		t.Fatalf("unexpected batch metrics: %+v", report)
	}
	if loader.maxConcurrent.Load() < 2 {
		t.Fatalf("expected parallel precompile >= 2, got %d", loader.maxConcurrent.Load())
	}
	if report.Results[0].Error == "" {
		t.Fatalf("expected compile error recorded on item 0: %+v", report.Results[0])
	}
	if report.Results[4].Receipt.Status != HotReloadApplied {
		t.Fatalf("expected winner status applied, got %+v", report.Results[4].Receipt)
	}

	loader.mu.Lock()
	closedCount := len(loader.closedIDs)
	for _, id := range loader.closedIDs {
		if id == "artifact:fast" {
			loader.mu.Unlock()
			t.Fatal("winner handle should not be closed")
		}
	}
	loader.mu.Unlock()
	if closedCount != 3 {
		t.Fatalf("expected 3 losing handles closed, got %d", closedCount)
	}

	turn, err := r.ExecuteTurn(context.Background(), TurnRequest{Prompt: "hello", MaxTokens: 4})
	if err != nil || turn.Generation != 2 || turn.Decode.TauMsPerTok != 2.0 {
		t.Fatalf("unexpected turn after batch commit: %+v err=%v", turn, err)
	}
}

type stagedMockLoader struct {
	mu       sync.Mutex
	commits  []string
	closes   []string
	rollback []string
}

func (s *stagedMockLoader) Load(_ context.Context, req HotReloadRequest, _ EngineSpec) (LoadedComponent, error) {
	key := req.SourcePath
	prefix := "ok"
	tau := 5.0
	var kp *ParityReport
	switch key {
	case "divergent":
		prefix = "bad"
		tau = 2.0
	case "regressed":
		tau = 20.0
	case "zero-tau":
		tau = 0.0
	case "fast":
		tau = 3.0
	case "kernel-parity-fail":
		tau = 1.0
		kp = &ParityReport{Checked: true, Passed: false, MaxDiff: 0.5, Reason: "kernel parity failed"}
	}
	return LoadedComponent{
		Component:      Component{ID: req.ComponentID, Plane: req.Plane},
		Hooks:          makeDecodeHook(prefix, tau),
		ArtifactDigest: "sha256:" + key,
		SlotName:       "rmsnorm",
		KernelParity:   kp,
		Close: func() error {
			s.mu.Lock()
			s.closes = append(s.closes, key)
			s.mu.Unlock()
			return nil
		},
		Commit: func() error {
			s.mu.Lock()
			s.commits = append(s.commits, key)
			s.mu.Unlock()
			return nil
		},
		Rollback: func() error {
			s.mu.Lock()
			s.rollback = append(s.rollback, key)
			s.mu.Unlock()
			return nil
		},
	}, nil
}

func TestHotReloadNoCommitOnParityRejectDryRunOrRegression(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("ok", 10.0))
	loader := &stagedMockLoader{}
	r.RegisterLoader(PlaneDecoding, loader)
	ctx := context.Background()

	recParity, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID:   "decode-v1",
		Plane:         PlaneDecoding,
		SourcePath:    "divergent",
		RequireParity: true,
	})
	if err != nil || recParity.Status != HotReloadRejected {
		t.Fatalf("parity reject: rec=%+v err=%v", recParity, err)
	}

	recDryOK, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  "fast",
		DryRun:      true,
	})
	if err != nil || recDryOK.Status != HotReloadApplied {
		t.Fatalf("dry run ok: rec=%+v err=%v", recDryOK, err)
	}

	recDryReg, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID:          "decode-v1",
		Plane:                PlaneDecoding,
		SourcePath:           "regressed",
		RollbackOnRegression: true,
		DryRun:               true,
	})
	if err != nil || recDryReg.Status != HotReloadRolledBack {
		t.Fatalf("dry run regressed: rec=%+v err=%v", recDryReg, err)
	}

	recReg, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID:          "decode-v1",
		Plane:                PlaneDecoding,
		SourcePath:           "regressed",
		RollbackOnRegression: true,
	})
	if err != nil || recReg.Status != HotReloadRolledBack {
		t.Fatalf("regressed: rec=%+v err=%v", recReg, err)
	}

	if len(loader.commits) != 0 {
		t.Fatalf("expected 0 commits on non-commit paths, got %v", loader.commits)
	}
	if len(loader.closes) != 4 {
		t.Fatalf("expected 4 closes on non-commit paths, got %v", loader.closes)
	}

	recApply, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v1",
		Plane:       PlaneDecoding,
		SourcePath:  "fast",
	})
	if err != nil || recApply.Status != HotReloadApplied {
		t.Fatalf("apply: rec=%+v err=%v", recApply, err)
	}
	if len(loader.commits) != 1 || loader.commits[0] != "fast" {
		t.Fatalf("expected 1 commit for fast, got %v", loader.commits)
	}
}

func TestHotReloadBatchCommitRollbackKernelParityAndZeroTau(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("ok", 10.0))
	loader := &stagedMockLoader{}
	r.RegisterLoader(PlaneDecoding, loader)
	ctx := context.Background()

	report, err := r.HotReloadBatch(ctx, HotReloadBatchRequest{
		SelectBest:      true,
		ContinueOnError: true,
		Candidates: []HotReloadRequest{
			{ComponentID: "decode-v1", Plane: PlaneDecoding, SourcePath: "kernel-parity-fail", RequireParity: true},
			{ComponentID: "decode-v1", Plane: PlaneDecoding, SourcePath: "fast", RequireParity: true},
			{ComponentID: "decode-v1", Plane: PlaneDecoding, SourcePath: "zero-tau", RequireParity: true},
		},
	})
	if err != nil {
		t.Fatalf("HotReloadBatch: %v", err)
	}
	if report.Results[0].Receipt.Status != HotReloadRolledBack {
		t.Fatalf("expected kernel parity fail rolled_back, got %+v", report.Results[0].Receipt)
	}
	if report.WinnerIndex != 1 {
		t.Fatalf("expected timed candidate 1 (fast) to beat zero-tau, got winner=%d", report.WinnerIndex)
	}
	if len(loader.commits) != 1 || loader.commits[0] != "fast" {
		t.Fatalf("expected winner commit called once for fast, got %v", loader.commits)
	}
	if len(loader.closes) != 2 {
		t.Fatalf("expected 2 losers closed, got %v", loader.closes)
	}

	if _, err := r.Rollback(ctx, 1); err != nil {
		t.Fatalf("Rollback: %v", err)
	}
	if len(loader.rollback) != 1 || loader.rollback[0] != "fast" {
		t.Fatalf("expected slot rollback called for fast, got %v", loader.rollback)
	}
}

func TestRollbackMultiReloadSlotDisarmsAndCloses(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("ok", 10.0))
	loader := &stagedMockLoader{}
	r.RegisterLoader(PlaneDecoding, loader)
	ctx := context.Background()

	rec2, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v2",
		Plane:       PlaneDecoding,
		SourcePath:  "v2",
	})
	if err != nil || rec2.Status != HotReloadApplied || rec2.Generation != 2 {
		t.Fatalf("gen2 reload: rec=%+v err=%v", rec2, err)
	}

	rec3, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v3",
		Plane:       PlaneDecoding,
		SourcePath:  "v3",
	})
	if err != nil || rec3.Status != HotReloadApplied || rec3.Generation != 3 {
		t.Fatalf("gen3 reload: rec=%+v err=%v", rec3, err)
	}

	if _, err := r.Rollback(ctx, 2); err != nil {
		t.Fatalf("Rollback(2): %v", err)
	}
	if len(loader.rollback) != 1 || loader.rollback[0] != "v3" {
		t.Fatalf("expected gen3 slot disarm [v3], got %v", loader.rollback)
	}
	if len(loader.closes) != 1 || loader.closes[0] != "v3" {
		t.Fatalf("expected gen3 close [v3], got %v", loader.closes)
	}

	if _, err := r.Rollback(ctx, 1); err != nil {
		t.Fatalf("Rollback(1): %v", err)
	}
	if len(loader.rollback) != 2 || loader.rollback[1] != "v2" {
		t.Fatalf("expected gen2 slot disarm [v3 v2], got %v", loader.rollback)
	}
	if len(loader.closes) != 2 || loader.closes[1] != "v2" {
		t.Fatalf("expected gen2 close [v3 v2], got %v", loader.closes)
	}
}

func TestHotReloadClosesEvictedSnapshots(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("ok", 10.0))
	loader := &stagedMockLoader{}
	r.RegisterLoader(PlaneDecoding, loader)
	ctx := context.Background()

	for i := 0; i < maxRunnerSnapshots; i++ {
		rec, err := r.HotReload(ctx, HotReloadRequest{
			ComponentID: "decode-v",
			Plane:       PlaneDecoding,
			SourcePath:  "evict-check",
		})
		if err != nil || rec.Status != HotReloadApplied {
			t.Fatalf("reload %d: rec=%+v err=%v", i, rec, err)
		}
	}
	if len(loader.closes) != 0 {
		t.Fatalf("expected 0 closes before eviction, got %v", loader.closes)
	}

	rec, err := r.HotReload(ctx, HotReloadRequest{
		ComponentID: "decode-v",
		Plane:       PlaneDecoding,
		SourcePath:  "evict-check-overflow",
	})
	if err != nil || rec.Status != HotReloadApplied {
		t.Fatalf("overflow reload: rec=%+v err=%v", rec, err)
	}
	if len(loader.closes) != 1 || loader.closes[0] != "evict-check" {
		t.Fatalf("expected evicted snapshot close [evict-check], got %v", loader.closes)
	}
}
