package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
)

type w3b2CapBackend struct {
	compute.Backend
	total, free int64
	known       bool
}

func (b w3b2CapBackend) Caps() compute.Caps {
	return compute.Caps{CapacityProbe: true}
}

func (b w3b2CapBackend) Tier() string {
	return "discrete:test"
}

func (b w3b2CapBackend) DeviceMemory() (int64, int64, bool) {
	return b.total, b.free, b.known
}

func TestHotPathNext100Bug26_LayoutForKnownZero(t *testing.T) {
	t.Run("sizing_cut_reaches_zero", func(t *testing.T) {
		cfg := serveFitCommitConfig{
			OriginalTokens: 1024,
			ContextCSC: compute.ContextSizeConfig{
				KV:         compute.KVConfig{NumLayers: 1, NumKVHeads: 1, HeadDim: 64},
				MaxContext: 8192,
			},
			Weights: compute.MemoryPlan{{
				Scope: compute.MemoryScopeDevice,
				Class: compute.MemoryWeights,
				Bytes: 1 << 20,
			}},
			SizingFit: serveFitBudget{Base: 100},
		}
		l := cfg.layoutFor(8)
		if l.SizingFit.Base != 0 {
			t.Fatalf("SizingFit.Base = %d, want 0", l.SizingFit.Base)
		}
		if !l.SizingFit.KnownZero {
			t.Fatalf("SizingFit.KnownZero = false, want true")
		}
		if got := l.SizingFit.avail(); got != 0 {
			t.Fatalf("SizingFit.avail() = %d, want 0", got)
		}
		if l.ContextTokens != compute.MinAutoContextTokens {
			t.Fatalf("ContextTokens = %d, want %d (must not fail open to MaxContext)", l.ContextTokens, compute.MinAutoContextTokens)
		}
	})

	t.Run("device_cut_reaches_zero_refuses_positive_demand", func(t *testing.T) {
		cfg := serveFitCommitConfig{
			OriginalTokens: 1024,
			SizingFit:      serveFitBudget{Base: 10000},
			DeviceFit:      &serveFitBudget{Base: 50, Headroom: 0.05},
		}
		l := cfg.layoutFor(1)
		if l.DeviceFit == nil {
			t.Fatal("DeviceFit is nil")
		}
		if l.DeviceFit.Base != 0 {
			t.Fatalf("DeviceFit.Base = %d, want 0", l.DeviceFit.Base)
		}
		if !l.DeviceFit.KnownZero {
			t.Fatalf("DeviceFit.KnownZero = false, want true")
		}
		if got := l.DeviceFit.avail(); got != 0 {
			t.Fatalf("DeviceFit.avail() = %d, want 0", got)
		}
		plan := compute.MemoryPlan{{
			Scope:  compute.MemoryScopeDevice,
			Class:  compute.MemoryWeights,
			Detail: "weights",
			Bytes:  4096,
		}}
		_, err := refuseDevicePlanAgainstFit(w3b2CapBackend{total: 50, free: 50, known: true}, plan, *l.DeviceFit)
		var fe *compute.FitError
		if !errors.As(err, &fe) || fe.Verdict != compute.FitTooBig || fe.Avail != 0 {
			t.Fatalf("refuseDevicePlanAgainstFit err = %v, want FitTooBig with Avail 0", err)
		}
	})

	t.Run("device_cut_preserves_existing_total", func(t *testing.T) {
		cfg := serveFitCommitConfig{
			OriginalTokens: 1024,
			SizingFit:      serveFitBudget{Base: 10000},
			DeviceFit:      &serveFitBudget{Base: 50, Total: 2048, Headroom: 0.05},
		}
		l := cfg.layoutFor(1)
		if l.DeviceFit == nil || !l.DeviceFit.KnownZero || l.DeviceFit.Total != 2048 {
			t.Fatalf("DeviceFit = %+v, want KnownZero=true Total=2048", l.DeviceFit)
		}
		plan := compute.MemoryPlan{{
			Scope:  compute.MemoryScopeDevice,
			Class:  compute.MemoryWeights,
			Detail: "weights",
			Bytes:  4096,
		}}
		_, err := refuseDevicePlanAgainstFit(w3b2CapBackend{total: 2048, free: 50, known: true}, plan, *l.DeviceFit)
		var fe *compute.FitError
		if !errors.As(err, &fe) || fe.Verdict != compute.FitTooBig || fe.Avail != 0 {
			t.Fatalf("refuseDevicePlanAgainstFit err = %v, want FitTooBig with Avail 0", err)
		}
	})
}

type w3b2KVPlanner struct {
	restoreCalls atomic.Int64
	warmCalls    atomic.Int64
	inFlight     atomic.Int64
	maxInFlight  atomic.Int64
	onRestore    func(ctx context.Context, call int64) (agent.PriorSessionReloadReport, error)
	onWarm       func(ctx context.Context, call int64, spec agent.WarmPrefixSpec) (agent.WarmReceipt, error)
}

func (p *w3b2KVPlanner) enterFlight() {
	cur := p.inFlight.Add(1)
	for {
		prev := p.maxInFlight.Load()
		if cur <= prev || p.maxInFlight.CompareAndSwap(prev, cur) {
			return
		}
	}
}

func (p *w3b2KVPlanner) exitFlight() {
	p.inFlight.Add(-1)
}

func (p *w3b2KVPlanner) DeriveWarmPrefix(tenant, agentName string, in agent.WarmPrefixInputs) (agent.WarmPrefixSpec, error) {
	h := sha256.New()
	_, _ = h.Write([]byte(tenant))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(agentName))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write(in.Instructions)
	for _, b := range in.SystemBlocks {
		_, _ = h.Write(b)
	}
	return agent.WarmPrefixSpec{
		StableTokens: 16,
		Identity:     "sha256:" + hex.EncodeToString(h.Sum(nil)),
	}, nil
}

func (p *w3b2KVPlanner) SetWarmPrefixInputs(_ agent.WarmPrefixInputs) {}

func (p *w3b2KVPlanner) WarmPrefix(ctx context.Context, spec agent.WarmPrefixSpec) (agent.WarmReceipt, error) {
	p.enterFlight()
	defer p.exitFlight()
	call := p.warmCalls.Add(1)
	if p.onWarm != nil {
		return p.onWarm(ctx, call, spec)
	}
	return agent.WarmReceipt{
		Ready:           true,
		Status:          agent.WarmStatusReady,
		Identity:        spec.Identity,
		RequestedTokens: 16,
		AdmittedTokens:  16,
		RestoredTokens:  16,
		PrefilledTokens: 16,
		ZeroGenerated:   true,
	}, nil
}

func (p *w3b2KVPlanner) RestorePriorSessions(ctx context.Context, _ agent.PriorSessionReloadOptions) (agent.PriorSessionReloadReport, error) {
	p.enterFlight()
	defer p.exitFlight()
	call := p.restoreCalls.Add(1)
	if p.onRestore != nil {
		return p.onRestore(ctx, call)
	}
	return agent.PriorSessionReloadReport{Scanned: 1, Restored: 1}, nil
}

func TestHotPathNext100Bug28_ConcurrentReload(t *testing.T) {
	t.Run("superseded_restorer_cancel_suppresses_reject", func(t *testing.T) {
		firstStarted := make(chan struct{})
		planner := &w3b2KVPlanner{
			onRestore: func(ctx context.Context, call int64) (agent.PriorSessionReloadReport, error) {
				if call == 1 {
					close(firstStarted)
					<-ctx.Done()
					return agent.PriorSessionReloadReport{}, ctx.Err()
				}
				return agent.PriorSessionReloadReport{Scanned: 1, Restored: 1}, nil
			},
		}
		var logBuf bytes.Buffer
		ctrl := newKVReloadController(planner, kvReloadConfig{
			ReloadSessions:    true,
			ReloadSessionsMax: 4,
			DefaultTenant:     "t",
		}, &logBuf)

		var err2 error
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = ctrl.Reload(t.Context(), gateway.KVReloadRequest{
				Mode:    "all",
				Entries: []gateway.KVReloadEntry{{ID: "a", Instructions: "v1"}},
			})
		}()

		<-firstStarted
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err2 = ctrl.Reload(t.Context(), gateway.KVReloadRequest{
				Mode:    "all",
				Entries: []gateway.KVReloadEntry{{ID: "a", Instructions: "v2"}},
			})
		}()
		wg.Wait()

		if err2 != nil {
			t.Fatalf("second reload failed: %v", err2)
		}
		wantSet, err := agent.ComputeKVPromptSetSignature([]agent.KVPromptSetEntry{{ID: "a", Tenant: "t", Instructions: "v2"}})
		if err != nil {
			t.Fatal(err)
		}
		st := ctrl.Status()
		if st.Rejects != 0 || st.LastError != "" {
			t.Fatalf("superseded reload corrupted reject status: %+v", st)
		}
		if st.Generation != 1 || st.Reloads != 1 || st.LastSignature != wantSet.Signature {
			t.Fatalf("unexpected status after superseded reload: got=%+v wantSig=%s", st, wantSet.Signature)
		}
	})

	t.Run("superseded_warmer_cancel_does_not_corrupt_status", func(t *testing.T) {
		firstStarted := make(chan struct{})
		planner := &w3b2KVPlanner{
			onWarm: func(ctx context.Context, call int64, spec agent.WarmPrefixSpec) (agent.WarmReceipt, error) {
				if call == 1 {
					close(firstStarted)
					<-ctx.Done()
					return agent.WarmReceipt{}, ctx.Err()
				}
				return agent.WarmReceipt{
					Ready:           true,
					Status:          agent.WarmStatusReady,
					Identity:        spec.Identity,
					RequestedTokens: 16,
					AdmittedTokens:  16,
					RestoredTokens:  16,
					PrefilledTokens: 16,
					ZeroGenerated:   true,
				}, nil
			},
		}
		var logBuf bytes.Buffer
		ctrl := newKVReloadController(planner, kvReloadConfig{
			ReloadSessions: false,
			DefaultTenant:  "t",
		}, &logBuf)

		var err2 error
		var wg sync.WaitGroup
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = ctrl.Reload(t.Context(), gateway.KVReloadRequest{
				Mode:    "prompt_set",
				Entries: []gateway.KVReloadEntry{{ID: "a", Instructions: "v1"}},
			})
		}()

		<-firstStarted
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err2 = ctrl.Reload(t.Context(), gateway.KVReloadRequest{
				Mode:    "prompt_set",
				Entries: []gateway.KVReloadEntry{{ID: "a", Instructions: "v2"}},
			})
		}()
		wg.Wait()

		if err2 != nil {
			t.Fatalf("second reload failed: %v", err2)
		}
		wantSet, err := agent.ComputeKVPromptSetSignature([]agent.KVPromptSetEntry{{ID: "a", Tenant: "t", Instructions: "v2"}})
		if err != nil {
			t.Fatal(err)
		}
		st := ctrl.Status()
		if st.Rejects != 0 || st.LastError != "" {
			t.Fatalf("superseded reload corrupted reject status: %+v", st)
		}
		if st.Generation != 1 || st.Reloads != 1 || st.LastSignature != wantSet.Signature {
			t.Fatalf("unexpected status after superseded warm: got=%+v wantSig=%s", st, wantSet.Signature)
		}
	})

	t.Run("concurrent_reloads_serialized", func(t *testing.T) {
		planner := &w3b2KVPlanner{
			onWarm: func(_ context.Context, _ int64, spec agent.WarmPrefixSpec) (agent.WarmReceipt, error) {
				runtime.Gosched()
				return agent.WarmReceipt{
					Ready:           true,
					Status:          agent.WarmStatusReady,
					Identity:        spec.Identity,
					RequestedTokens: 16,
					AdmittedTokens:  16,
					RestoredTokens:  16,
					PrefilledTokens: 16,
					ZeroGenerated:   true,
				}, nil
			},
		}
		var logBuf bytes.Buffer
		ctrl := newKVReloadController(planner, kvReloadConfig{
			ReloadSessions: true,
			DefaultTenant:  "t",
		}, &logBuf)

		const workers = 6
		start := make(chan struct{})
		done := make(chan struct{})
		var wg sync.WaitGroup
		for i := range workers {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				<-start
				_, _ = ctrl.Reload(t.Context(), gateway.KVReloadRequest{
					Mode:    "all",
					Entries: []gateway.KVReloadEntry{{ID: "shared", Instructions: string(rune('a' + idx))}},
				})
			}(i)
		}
		var readerWG sync.WaitGroup
		readerWG.Add(1)
		go func() {
			defer readerWG.Done()
			for {
				select {
				case <-done:
					return
				default:
					_ = ctrl.Status()
					runtime.Gosched()
				}
			}
		}()

		close(start)
		wg.Wait()
		close(done)
		readerWG.Wait()

		if got := planner.maxInFlight.Load(); got > 1 {
			t.Fatalf("max concurrent reloads in flight = %d, want <= 1", got)
		}
		st := ctrl.Status()
		if st.Rejects != 0 || st.LastError != "" || st.Generation == 0 {
			t.Fatalf("unexpected status after concurrent reloads: %+v", st)
		}
	})
}
