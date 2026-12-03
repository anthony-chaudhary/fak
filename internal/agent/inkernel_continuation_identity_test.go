package agent

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

// TestNativeContinuationIdentity pins the #13386 contract: a request-local observer
// receives a dormant, generation-bound handle only after a scoped native admission
// of the exact forwarded-token path actually succeeded.
func TestNativeContinuationIdentity(t *testing.T) {
	cfg := tinyCfg()
	newPlanner := func() *InKernelPlanner {
		p := reusePlanner(true, false, cfg)
		p.scopedTree = radixkv.WrapScopedWithLocker(p.tree, &p.mu)
		return p
	}
	run := func(p *InKernelPlanner, ctx context.Context, prompt []int, maxNew int) ([]int, error) {
		var gen []int
		_, _, _, _, _, _, _, _, err := p.generateReusedContextWithBias(ctx, prompt, maxNew, 0, 0, 0, nil, 0, 0, map[int]bool{}, func(id int) bool {
			gen = append(gen, id)
			return false
		})
		return gen, err
	}
	observe := func(ctx context.Context) (context.Context, *[]NativeContinuationReceipt) {
		var got []NativeContinuationReceipt
		return WithNativeContinuationObserver(ctx, func(r NativeContinuationReceipt) { got = append(got, r) }), &got
	}

	t.Run("ExactForwardedPathDormantHandle", func(t *testing.T) {
		p := newPlanner()
		prompt := synthIDs(cfg.VocabSize, 12, 13386)
		ctx, got := observe(WithPrefixCacheIdentity(context.Background(), "tenant-a", "agent-a"))
		gen, err := run(p, ctx, prompt, 4)
		if err != nil || len(gen) != 4 {
			t.Fatalf("generate len=%d err=%v", len(gen), err)
		}
		if len(*got) != 1 {
			t.Fatalf("receipts=%d want 1", len(*got))
		}
		r := (*got)[0]
		// The terminal sampled token is never forwarded: path = prompt + gen[:3].
		if want := len(prompt) + len(gen) - 1; r.Tokens != want {
			t.Fatalf("Tokens=%d want exact forwarded prefix %d", r.Tokens, want)
		}
		if r.Handle == nil || !r.Handle.Dormant() || r.Handle.Active() || r.Handle.Generation() == 0 {
			t.Fatalf("handle must be dormant and generation-bound: %+v", r.Handle)
		}
		if r.Owner.Tenant != "tenant-a" || r.Owner != r.Handle.Owner() {
			t.Fatalf("owner mismatch: %+v vs %+v", r.Owner, r.Handle.Owner())
		}
		if r.Opaque == "" || len(r.Opaque) > 64 {
			t.Fatalf("opaque receipt must be bounded and non-empty: %q", r.Opaque)
		}
		// Admission alone changes no retention: the handle was not activated.
		st, err := p.scopedTree.ContinuationStatus(r.Handle)
		if err != nil {
			t.Fatalf("ContinuationStatus: %v", err)
		}
		_ = st
		if r.Handle.Active() {
			t.Fatal("admission must not activate retention")
		}
	})

	t.Run("CrossOwnerIdentitiesDiffer", func(t *testing.T) {
		p := newPlanner()
		prompt := synthIDs(cfg.VocabSize, 12, 13387)
		ctxA, gotA := observe(WithPrefixCacheIdentity(context.Background(), "tenant-a", ""))
		ctxB, gotB := observe(WithPrefixCacheIdentity(context.Background(), "tenant-b", ""))
		if _, err := run(p, ctxA, prompt, 3); err != nil {
			t.Fatal(err)
		}
		if _, err := run(p, ctxB, prompt, 3); err != nil {
			t.Fatal(err)
		}
		if len(*gotA) != 1 || len(*gotB) != 1 {
			t.Fatalf("receipts A/B=%d/%d want 1/1", len(*gotA), len(*gotB))
		}
		a, b := (*gotA)[0], (*gotB)[0]
		if a.Opaque == b.Opaque || a.Owner == b.Owner {
			t.Fatalf("cross-owner identities must differ: %q vs %q", a.Opaque, b.Opaque)
		}
		if a.Tokens != b.Tokens {
			t.Fatalf("same path length expected: %d vs %d", a.Tokens, b.Tokens)
		}
	})

	t.Run("ModelIdentityBinds", func(t *testing.T) {
		o := radixkv.CacheIdentity{Tenant: "t"}
		toks := []int{1, 2, 3}
		if nativeContinuationOpaque(o, "m1", "cpu", 7, toks) == nativeContinuationOpaque(o, "m2", "cpu", 7, toks) {
			t.Fatal("model identity must bind into the opaque receipt")
		}
		if nativeContinuationOpaque(o, "m1", "cpu", 7, toks) == nativeContinuationOpaque(o, "m1", "cpu", 8, toks) {
			t.Fatal("state generation must bind into the opaque receipt")
		}
		if nativeContinuationOpaque(o, "m1", "cpu", 7, toks) == nativeContinuationOpaque(o, "m1", "cpu", 7, []int{1, 2, 4}) {
			t.Fatal("exact token path must bind into the opaque receipt")
		}
	})

	t.Run("NoEmissionWithoutAuthority", func(t *testing.T) {
		// Missing authoritative model identity.
		p := newPlanner()
		p.modelID = ""
		ctx, got := observe(WithPrefixCacheIdentity(context.Background(), "tenant-a", ""))
		if _, err := run(p, ctx, synthIDs(cfg.VocabSize, 12, 1), 3); err != nil {
			t.Fatal(err)
		}
		if len(*got) != 0 {
			t.Fatalf("no model identity must emit nothing, got %d", len(*got))
		}
		// Unscoped traffic has no owner to bind.
		p = newPlanner()
		ctx, got = observe(context.Background())
		if _, err := run(p, ctx, synthIDs(cfg.VocabSize, 12, 2), 3); err != nil {
			t.Fatal(err)
		}
		if len(*got) != 0 {
			t.Fatalf("unscoped request must emit nothing, got %d", len(*got))
		}
		// Canceled request emits neither success nor handle.
		p = newPlanner()
		cctx, cancel := context.WithCancel(WithPrefixCacheIdentity(context.Background(), "tenant-a", ""))
		cctx, got = observe(cctx)
		cancel()
		_, _ = run(p, cctx, synthIDs(cfg.VocabSize, 12, 3), 3)
		if len(*got) != 0 {
			t.Fatalf("canceled request must emit nothing, got %d", len(*got))
		}
	})

	t.Run("NoObserverUnchanged", func(t *testing.T) {
		p := newPlanner()
		prompt := synthIDs(cfg.VocabSize, 12, 13388)
		ctx := WithPrefixCacheIdentity(context.Background(), "tenant-a", "")
		gen, err := run(p, ctx, prompt, 3)
		if err != nil || len(gen) != 3 {
			t.Fatalf("generate len=%d err=%v", len(gen), err)
		}
		key := append(append([]int(nil), prompt...), gen[:2]...)
		if _, _, _, matched, _, _, _, _, err := p.generateReusedContextWithBias(ctx, key, 0, 0, 0, 0, nil, 0, 0, map[int]bool{}, nil); err != nil || matched != len(key) {
			t.Fatalf("admission without observer changed: matched=%d err=%v", matched, err)
		}
	})
}
