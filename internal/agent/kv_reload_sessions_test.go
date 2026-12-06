package agent

import (
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/l3kv"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func newReloadTestPlanner(t *testing.T, dir, digest string) *InKernelPlanner {
	t.Helper()
	p := NewInKernelPlanner(model.NewSynthetic(warmCfg()), loadProbeTok(t), "reload-test", false, nil, false)
	p.quant = false
	p.SetWarmDiskConfig(WarmDiskConfig{Dir: dir, MaxEntries: 8, MaxBytes: 8 << 20})
	p.SetWarmDiskModelDigest(digest)
	return p
}

func persistTestSession(t *testing.T, p *InKernelPlanner, tenant, agent string, in WarmPrefixInputs) WarmPrefixSpec {
	t.Helper()
	ctx := context.Background()
	spec, err := p.DeriveWarmPrefix(tenant, agent, in)
	if err != nil {
		t.Fatalf("DeriveWarmPrefix(%s/%s): %v", tenant, agent, err)
	}
	p.SetWarmPrefixInputs(in)
	receipt, err := p.WarmPrefix(WithPrefixCacheIdentity(ctx, spec.Scope.Tenant, spec.Scope.Agent), spec)
	if err != nil {
		t.Fatalf("WarmPrefix(%s/%s): %v", tenant, agent, err)
	}
	if receipt.Disk == nil || receipt.Disk.Outcome != WarmDiskPersisted {
		t.Fatalf("WarmPrefix(%s/%s) disk = %+v, want persisted", tenant, agent, receipt.Disk)
	}
	return spec
}

func TestRestorePriorSessions(t *testing.T) {
	ctx := context.Background()

	t.Run("nil_and_disabled_and_missing_dir", func(t *testing.T) {
		var nilPlanner *InKernelPlanner
		rep, err := nilPlanner.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil || rep.Scanned != 0 || rep.Restored != 0 {
			t.Fatalf("nil planner = (%+v, %v), want empty nil", rep, err)
		}

		p := newReloadTestPlanner(t, filepath.Join(t.TempDir(), "does-not-exist"), "sha256:reload-test")
		rep, err = p.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil || rep.Scanned != 0 || rep.Restored != 0 {
			t.Fatalf("missing dir = (%+v, %v), want empty nil", rep, err)
		}

		p.SetWarmDiskConfig(WarmDiskConfig{Dir: t.TempDir(), Disabled: true})
		rep, err = p.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil || rep.Scanned != 0 || rep.Restored != 0 {
			t.Fatalf("disabled = (%+v, %v), want empty nil", rep, err)
		}
	})

	t.Run("restores_persisted_sessions_into_live_tree", func(t *testing.T) {
		dir := t.TempDir()
		inA := warmFixtureInputs()
		inB := warmFixtureInputs()
		inB.Instructions = []byte("Secondary tenant instructions.")

		first := newReloadTestPlanner(t, dir, "sha256:reload-test")
		specA := persistTestSession(t, first, "tenant-a", "agent-1", inA)
		specB := persistTestSession(t, first, "tenant-b", "agent-2", inB)

		second := newReloadTestPlanner(t, dir, "sha256:reload-test")
		rep, err := second.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil {
			t.Fatalf("RestorePriorSessions: %v", err)
		}
		if rep.Scanned != 2 || rep.Restored != 2 || rep.Skipped != 0 || rep.Faulted != 0 {
			t.Fatalf("report = %+v, want scanned=2 restored=2 skipped=0 faulted=0", rep)
		}
		if rep.RestoredTokens <= 0 || rep.ReadBytes <= 0 || len(rep.Entries) != 2 {
			t.Fatalf("report totals = %+v", rep)
		}
		if rep.Entries[0].Key != warmDiskKey(specB, "sha256:reload-test", second.warmDiskExecutionIdentity()) {
			t.Fatalf("first entry key = %s, want MRU specB", rep.Entries[0].Key)
		}

		second.SetWarmPrefixInputs(inA)
		tokensA, err := second.warmStableTokens(ctx, second.warmInputs)
		if err != nil {
			t.Fatalf("encodeWarmInputs(A): %v", err)
		}
		primeA, err := second.PrimeCacheState(WithPrefixCacheIdentity(ctx, specA.Scope.Tenant, specA.Scope.Agent), tokensA)
		if err != nil {
			t.Fatalf("PrimeCacheState(A): %v", err)
		}
		if primeA.ReusedTokens != len(tokensA) || primeA.PrefilledTokens != 0 {
			t.Fatalf("PrimeCacheState(A) = %+v, want reused=%d prefilled=0", primeA, len(tokensA))
		}

		second.SetWarmPrefixInputs(inB)
		tokensB, err := second.warmStableTokens(ctx, second.warmInputs)
		if err != nil {
			t.Fatalf("encodeWarmInputs(B): %v", err)
		}
		primeB, err := second.PrimeCacheState(WithPrefixCacheIdentity(ctx, specB.Scope.Tenant, specB.Scope.Agent), tokensB)
		if err != nil {
			t.Fatalf("PrimeCacheState(B): %v", err)
		}
		if primeB.ReusedTokens != len(tokensB) || primeB.PrefilledTokens != 0 {
			t.Fatalf("PrimeCacheState(B) = %+v, want reused=%d prefilled=0", primeB, len(tokensB))
		}

		revDir := t.TempDir()
		revFirst := newReloadTestPlanner(t, revDir, "sha256:reload-test")
		persistTestSession(t, revFirst, "tenant-b", "agent-2", inB)
		revSpecA := persistTestSession(t, revFirst, "tenant-a", "agent-1", inA)
		revSecond := newReloadTestPlanner(t, revDir, "sha256:reload-test")
		revRep, err := revSecond.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil {
			t.Fatalf("RestorePriorSessions(reverse): %v", err)
		}
		if len(revRep.Entries) != 2 || revRep.Entries[0].Key != warmDiskKey(revSpecA, "sha256:reload-test", revSecond.warmDiskExecutionIdentity()) {
			t.Fatalf("reverse first entry key = %+v, want MRU revSpecA", revRep.Entries)
		}
	})

	t.Run("max_entries_max_bytes_and_scope_filter", func(t *testing.T) {
		dir := t.TempDir()
		inA := warmFixtureInputs()
		inB := warmFixtureInputs()
		inB.Instructions = []byte("Other scope instructions.")

		first := newReloadTestPlanner(t, dir, "sha256:reload-bounds")
		specA := persistTestSession(t, first, "tenant-a", "agent-1", inA)
		persistTestSession(t, first, "tenant-b", "agent-2", inB)

		byEntries := newReloadTestPlanner(t, dir, "sha256:reload-bounds")
		rep, err := byEntries.RestorePriorSessions(ctx, PriorSessionReloadOptions{MaxEntries: 1})
		if err != nil || rep.Restored != 1 || rep.Scanned != 1 {
			t.Fatalf("MaxEntries=1 report = (%+v, %v), want restored=1 scanned=1", rep, err)
		}

		byBytes := newReloadTestPlanner(t, dir, "sha256:reload-bounds")
		rep, err = byBytes.RestorePriorSessions(ctx, PriorSessionReloadOptions{MaxBytes: 1})
		if err != nil || rep.Restored != 1 || rep.Scanned != 1 {
			t.Fatalf("MaxBytes=1 report = (%+v, %v), want restored=1 scanned=1", rep, err)
		}

		byScope := newReloadTestPlanner(t, dir, "sha256:reload-bounds")
		scope := specA.Scope
		rep, err = byScope.RestorePriorSessions(ctx, PriorSessionReloadOptions{ScopeFilter: &scope})
		if err != nil || rep.Restored != 1 || rep.Skipped != 1 {
			t.Fatalf("ScopeFilter report = (%+v, %v), want restored=1 skipped=1", rep, err)
		}
		var sawFiltered bool
		for _, e := range rep.Entries {
			if e.Outcome == "skipped" && e.Reason == "scope_filtered" {
				sawFiltered = true
			}
		}
		if !sawFiltered {
			t.Fatalf("expected scope_filtered entry in %+v", rep.Entries)
		}
	})

	t.Run("validation_and_fault_reasons", func(t *testing.T) {
		dir := t.TempDir()
		in := warmFixtureInputs()
		first := newReloadTestPlanner(t, dir, "sha256:reload-v1")
		spec := persistTestSession(t, first, "tenant-v", "agent-v", in)

		mismatch := newReloadTestPlanner(t, dir, "sha256:reload-v2")
		rep, err := mismatch.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil || rep.Skipped != 1 || rep.Entries[0].Reason != "model_identity_changed" {
			t.Fatalf("model mismatch = (%+v, %v)", rep, err)
		}

		idDir := filepath.Join(dir, learnedPrefixIdentity(spec.Scope))
		ds, err := l3kv.NewDiskStore(idDir)
		if err != nil {
			t.Fatalf("NewDiskStore: %v", err)
		}
		key := warmDiskKey(spec, "sha256:reload-v1", first.warmDiskExecutionIdentity())
		raw, found, err := ds.GetBounded(ctx, key, 8<<20)
		if err != nil || !found {
			t.Fatalf("GetBounded: found=%v err=%v", found, err)
		}

		var env warmDiskEnvelope
		if err := json.Unmarshal(raw, &env); err != nil {
			t.Fatalf("Unmarshal: %v", err)
		}

		badLogits := env
		badLogits.Logits = []float32{1.0}
		b, _ := json.Marshal(badLogits)
		if err := ds.Put(ctx, key, b); err != nil {
			t.Fatalf("Put badLogits: %v", err)
		}
		p := newReloadTestPlanner(t, dir, "sha256:reload-v1")
		rep, err = p.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil || rep.Faulted != 1 || rep.Entries[0].Reason != "logits_shape_mismatch" {
			t.Fatalf("bad logits = (%+v, %v)", rep, err)
		}

		badPolicy := env
		badPolicy.ExecutionPolicy = model.ExecutionPolicy(99)
		b, _ = json.Marshal(badPolicy)
		if err := ds.Put(ctx, key, b); err != nil {
			t.Fatalf("Put badPolicy: %v", err)
		}
		rep, err = p.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil || rep.Faulted != 1 || rep.Entries[0].Reason != "snapshot_policy_invalid" {
			t.Fatalf("bad policy = (%+v, %v)", rep, err)
		}

		badVer := env
		badVer.Version = warmDiskEnvelopeVersion + 1
		b, _ = json.Marshal(badVer)
		if err := ds.Put(ctx, key, b); err != nil {
			t.Fatalf("Put badVer: %v", err)
		}
		rep, err = p.RestorePriorSessions(ctx, PriorSessionReloadOptions{})
		if err != nil || rep.Skipped != 1 || rep.Entries[0].Reason != "version_mismatch" {
			t.Fatalf("bad version = (%+v, %v)", rep, err)
		}
	})

	t.Run("cancelled_context", func(t *testing.T) {
		dir := t.TempDir()
		first := newReloadTestPlanner(t, dir, "sha256:reload-cancel")
		persistTestSession(t, first, "tenant-c", "agent-c", warmFixtureInputs())

		cctx, cancel := context.WithCancel(ctx)
		cancel()

		second := newReloadTestPlanner(t, dir, "sha256:reload-cancel")
		_, err := second.RestorePriorSessions(cctx, PriorSessionReloadOptions{})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled ctx err = %v, want context.Canceled", err)
		}
	})
}
