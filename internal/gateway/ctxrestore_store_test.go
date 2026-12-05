package gateway

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxplan"
)

func TestRestoreFromStoreResolvesByDigest(t *testing.T) {
	store := ctxplan.NewMemStore()
	body := []byte(`{"role":"user","content":"the elided ctxview span"}`)
	span := store.Add("user", ctxplan.DurabilitySession, body, false)

	sp, got, err := restoreFromStore(context.Background(), store, span.Digest)
	if err != nil {
		t.Fatalf("restoreFromStore: %v", err)
	}
	if string(got) != string(body) {
		t.Fatalf("restored bytes = %q, want %q", got, body)
	}
	if sp.Digest != span.Digest {
		t.Fatalf("matched span digest = %q, want %q", sp.Digest, span.Digest)
	}
}

func TestRestoreFromStoreRefusesSealed(t *testing.T) {
	store := ctxplan.NewMemStore()
	span := store.Add("tool", ctxplan.DurabilityBounded, []byte("quarantined bytes"), true)

	_, _, err := restoreFromStore(context.Background(), store, span.Digest)
	if !errors.Is(err, ErrRestoreRefused) {
		t.Fatalf("sealed span: want ErrRestoreRefused, got %v", err)
	}
	if !errors.Is(err, ctxplan.ErrSealed) {
		t.Fatalf("sealed span: want the ctxplan.ErrSealed sentinel, got %v", err)
	}
}

func TestRestoreFromStoreMissUnknownDigest(t *testing.T) {
	store := ctxplan.NewMemStore()
	store.Add("user", ctxplan.DurabilitySession, []byte("present"), false)

	if _, _, err := restoreFromStore(context.Background(), store, ctxplan.Digest([]byte("absent"))); !errors.Is(err, ErrRestoreMiss) {
		t.Fatalf("unknown digest: want ErrRestoreMiss, got %v", err)
	}
	if _, _, err := restoreFromStore(context.Background(), nil, "x"); !errors.Is(err, ErrRestoreMiss) {
		t.Fatalf("nil store: want ErrRestoreMiss, got %v", err)
	}
	if _, _, err := restoreFromStore(context.Background(), store, "   "); !errors.Is(err, ErrRestoreMiss) {
		t.Fatalf("blank digest: want ErrRestoreMiss, got %v", err)
	}
}

func TestRestoreContextRoutesToRecallImage(t *testing.T) {
	srv := newTestServer(t)
	dir, digest := writeRecallImage(t, "sess-restore-recall")

	got, err := srv.restoreContext("", ContextRestoreRequest{ID: digest, TraceID: "t-recall", ImageDir: dir})
	if err != nil {
		t.Fatalf("restore from recall image: %v", err)
	}
	if !strings.Contains(got.Bytes, "prefer short answers") {
		t.Fatalf("restored recall page bytes = %q, want the recorded body", got.Bytes)
	}
	if got.ID != digest || got.Provenance != "WITNESSED" {
		t.Fatalf("restore identity = id %q provenance %q, want %q / WITNESSED", got.ID, got.Provenance, digest)
	}
}

func TestRestoreContextRefusesTombstonedRecallPage(t *testing.T) {
	srv := newTestServer(t)
	dir, digest := writeRecallImage(t, "sess-restore-recall-tomb")

	if _, err := srv.contextChange(context.Background(), ContextChangeRequest{ImageDir: dir, Action: "tombstone", Step: 0, Reason: "suppress the recalled page for this witness"}); err != nil {
		t.Fatalf("tombstone recall page: %v", err)
	}

	_, err := srv.restoreContext("", ContextRestoreRequest{ID: digest, TraceID: "t-recall-tomb", ImageDir: dir})
	if !errors.Is(err, ErrRestoreRefused) {
		t.Fatalf("tombstoned recall page: want ErrRestoreRefused, got %v", err)
	}
	if !errors.Is(err, ctxplan.ErrTombstoned) {
		t.Fatalf("tombstoned recall page: want the ctxplan.ErrTombstoned sentinel, got %v", err)
	}
}

func TestRestoreContextStashHitBeatsImage(t *testing.T) {
	srv := newTestServer(t)
	dir, _ := writeRecallImage(t, "sess-restore-stash-priority")
	const trace = "t-stash-priority"
	taskBytes := []byte(`{"role":"user","content":"the stashed originating task"}`)
	id := ctxplan.Digest(taskBytes)
	srv.stashRestore(trace, id, "the stashed originating task", taskBytes)

	got, err := srv.restoreContext("", ContextRestoreRequest{ID: id, TraceID: trace, ImageDir: dir})
	if err != nil {
		t.Fatalf("restore stash hit with image set: %v", err)
	}
	if got.Bytes != string(taskBytes) {
		t.Fatalf("restored bytes = %q, want the stashed task %q", got.Bytes, taskBytes)
	}
}
