package gateway

import (
	"context"
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxplan"
	"github.com/anthony-chaudhary/fak/internal/recall"
)

func TestTombstoneRestoreWiredThroughContextChange(t *testing.T) {
	srv := newTestServer(t)
	ctx := context.Background()

	dir, digest := writeRecallImage(t, "gateway-gate-e2e")

	const trace = "t-gate-e2e"
	taskBytes := []byte(`{"role":"user","content":"the originating task"}`)
	srv.stashRestore(trace, digest, "the originating task", taskBytes)

	if _, err := srv.restoreContext("", ContextRestoreRequest{ID: digest, TraceID: trace}); err != nil {
		t.Fatalf("precondition: handle should restore before the tombstone, got %v", err)
	}

	resp, err := srv.contextChange(ctx, ContextChangeRequest{
		ImageDir:    dir,
		Step:        0,
		Digest:      digest,
		Reason:      "operator suppressed this span",
		RequestedBy: "operator",
	})
	if err != nil {
		t.Fatalf("contextChange: %v", err)
	}
	if resp.Action != string(recall.ContextActionTombstone) || !resp.Applied || !resp.Tombstoned {
		t.Fatalf("contextChange not an applied tombstone: %+v", resp)
	}

	_, err = srv.restoreContext("", ContextRestoreRequest{ID: digest, TraceID: trace})
	if !errors.Is(err, ErrRestoreRefused) || !errors.Is(err, ctxplan.ErrTombstoned) {
		t.Fatalf("post-tombstone restore err = %v, want refused+ErrTombstoned", err)
	}

	spans, err := srv.contextSpans("", ContextSpansRequest{TraceID: trace})
	if err != nil {
		t.Fatalf("contextSpans err = %v, want nil (self-read)", err)
	}
	if spans.Count != 1 {
		t.Fatalf("spans count = %d, want 1 (the suppressed span is still LISTED)", spans.Count)
	}
	if sp := spans.Spans[0]; sp.ID != digest || !sp.Tombstoned || sp.Restorable {
		t.Fatalf("span = %+v, want id=%s Tombstoned=true Restorable=false", sp, digest)
	}
}

func TestTombstoneRestoreDirectMethod(t *testing.T) {
	srv := newTestServer(t)
	const trace = "t-gate-direct"
	taskBytes := []byte(`{"role":"user","content":"rotate the auth tokens"}`)
	id := ctxplan.Digest(taskBytes)
	srv.stashRestore(trace, id, "rotate the auth tokens", taskBytes)

	if n := srv.tombstoneRestore(id); n != 1 {
		t.Fatalf("tombstoneRestore flipped %d, want 1", n)
	}
	_, err := srv.restoreContext("", ContextRestoreRequest{ID: id, TraceID: trace})
	if !errors.Is(err, ErrRestoreRefused) || !errors.Is(err, ctxplan.ErrTombstoned) {
		t.Fatalf("restore err = %v, want refused+ErrTombstoned", err)
	}
	spans, err := srv.contextSpans("", ContextSpansRequest{TraceID: trace})
	if err != nil {
		t.Fatalf("contextSpans err = %v, want nil (self-read)", err)
	}
	if sp := spans.Spans[0]; !sp.Tombstoned || sp.Restorable {
		t.Fatalf("span Tombstoned=%v Restorable=%v, want true/false", sp.Tombstoned, sp.Restorable)
	}
}

func TestSealRestoreSuppressesHandle(t *testing.T) {
	srv := newTestServer(t)
	const trace = "t-gate-seal"
	taskBytes := []byte(`{"role":"user","content":"quarantine me"}`)
	id := ctxplan.Digest(taskBytes)
	srv.stashRestore(trace, id, "quarantine me", taskBytes)

	if n := srv.sealRestore(id); n != 1 {
		t.Fatalf("sealRestore flipped %d, want 1", n)
	}
	_, err := srv.restoreContext("", ContextRestoreRequest{ID: id, TraceID: trace})
	if !errors.Is(err, ErrRestoreRefused) || !errors.Is(err, ctxplan.ErrSealed) {
		t.Fatalf("restore err = %v, want refused+ErrSealed", err)
	}
	spans, err := srv.contextSpans("", ContextSpansRequest{TraceID: trace})
	if err != nil {
		t.Fatalf("contextSpans err = %v, want nil (self-read)", err)
	}
	if sp := spans.Spans[0]; !sp.Sealed || sp.Restorable {
		t.Fatalf("span Sealed=%v Restorable=%v, want true/false", sp.Sealed, sp.Restorable)
	}
}

func TestGateRestoreDigestNotStashedIsNoop(t *testing.T) {
	srv := newTestServer(t)
	const trace = "t-gate-noop"
	keepBytes := []byte(`{"role":"user","content":"keep me restorable"}`)
	keepID := ctxplan.Digest(keepBytes)
	srv.stashRestore(trace, keepID, "keep me", keepBytes)

	if n := srv.tombstoneRestore(ctxplan.Digest([]byte("never-stashed"))); n != 0 {
		t.Fatalf("tombstoneRestore of an unstashed digest flipped %d, want 0", n)
	}
	if n := srv.tombstoneRestore("   "); n != 0 {
		t.Fatalf("tombstoneRestore of a blank digest flipped %d, want 0", n)
	}
	if _, err := srv.restoreContext("", ContextRestoreRequest{ID: keepID, TraceID: trace}); err != nil {
		t.Fatalf("unrelated handle should still restore, got %v", err)
	}
}

func TestGateRestoreCrossTrace(t *testing.T) {
	srv := newTestServer(t)
	const traceA, traceB = "t-gate-A", "t-gate-B"
	shared := []byte(`{"role":"user","content":"the same dropped span, two traces"}`)
	id := ctxplan.Digest(shared)
	srv.stashRestore(traceA, id, "shared span", shared)
	srv.stashRestore(traceB, id, "shared span", shared)

	if n := srv.tombstoneRestore(id); n != 2 {
		t.Fatalf("cross-trace tombstone flipped %d handles, want 2 (one per trace)", n)
	}
	for _, trace := range []string{traceA, traceB} {
		_, err := srv.restoreContext("", ContextRestoreRequest{ID: id, TraceID: trace})
		if !errors.Is(err, ErrRestoreRefused) || !errors.Is(err, ctxplan.ErrTombstoned) {
			t.Fatalf("trace %s restore err = %v, want refused+ErrTombstoned", trace, err)
		}
	}
}

func TestGateRestoreIdempotent(t *testing.T) {
	srv := newTestServer(t)
	const trace = "t-gate-idem"
	taskBytes := []byte(`{"role":"user","content":"suppress me twice"}`)
	id := ctxplan.Digest(taskBytes)
	srv.stashRestore(trace, id, "suppress me twice", taskBytes)

	if n := srv.tombstoneRestore(id); n != 1 {
		t.Fatalf("first tombstone flipped %d, want 1", n)
	}
	if n := srv.tombstoneRestore(id); n != 1 {
		t.Fatalf("second (idempotent) tombstone flipped %d, want 1 (still matched, still set)", n)
	}
	if _, err := srv.restoreContext("", ContextRestoreRequest{ID: id, TraceID: trace}); !errors.Is(err, ctxplan.ErrTombstoned) {
		t.Fatalf("after a repeat tombstone restore err = %v, want still ErrTombstoned", err)
	}
}
