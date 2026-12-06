package microagent_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/idempotency"
	"github.com/anthony-chaudhary/fak/internal/microagent"
)

func TestEffectCoordinatorSerializesConflictAndDedupesRestart(t *testing.T) {
	path := filepath.Join(t.TempDir(), "effects.jsonl")
	s, err := idempotency.Open(path, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	c := microagent.NewEffectCoordinator(s)
	started := make(chan struct{})
	release := make(chan struct{})
	var applied atomic.Int32
	intent := microagent.EffectIntent{ContextID: "a", Capability: "write", Resource: "row:1", Operation: "set", IdempotencyToken: "k1"}
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_, _ = c.Run(context.Background(), intent, []string{"write"}, func() (string, error) { applied.Add(1); close(started); <-release; return "v1", nil }, func(context.Context, microagent.EffectIntent, string) error { return nil })
	}()
	<-started
	other := intent
	other.ContextID = "b"
	if _, err = c.Run(context.Background(), other, []string{"write"}, func() (string, error) { return "bad", nil }, func(context.Context, microagent.EffectIntent, string) error { return nil }); !errors.Is(err, microagent.ErrEffectConflict) {
		t.Fatalf("conflict err=%v", err)
	}
	close(release)
	wg.Wait()
	s2, err := idempotency.Open(path, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	c2 := microagent.NewEffectCoordinator(s2)
	out, err := c2.Run(context.Background(), intent, []string{"write"}, func() (string, error) { applied.Add(1); return "bad", nil }, func(_ context.Context, _ microagent.EffectIntent, result string) error {
		if result != "v1" {
			return errors.New("wrong readback")
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if !out.Replayed || applied.Load() != 1 {
		t.Fatalf("out=%+v applied=%d", out, applied.Load())
	}
}
func TestEffectCoordinatorCapabilityAndIndependentReadback(t *testing.T) {
	s, _ := idempotency.Open(filepath.Join(t.TempDir(), "e"), time.Hour)
	c := microagent.NewEffectCoordinator(s)
	in := microagent.EffectIntent{ContextID: "x", Capability: "write", Resource: "r", Operation: "set", IdempotencyToken: "k"}
	if _, err := c.Run(context.Background(), in, []string{"read"}, func() (string, error) { return "x", nil }, func(context.Context, microagent.EffectIntent, string) error { return nil }); !errors.Is(err, microagent.ErrAuthorityRefused) {
		t.Fatal(err)
	}
	if _, err := c.Run(context.Background(), in, []string{"write"}, func() (string, error) { return "x", nil }, func(context.Context, microagent.EffectIntent, string) error { return errors.New("not observed") }); err == nil {
		t.Fatal("expected verification refusal")
	}
}

func TestEffectCoordinatorBoundIdentityRestart(t *testing.T) {
	dir := t.TempDir()
	ledgerPath := filepath.Join(dir, "bound-effects.jsonl")
	sinkPath := filepath.Join(dir, "sink.log")

	appendSink := func(line string) error {
		f, err := os.OpenFile(sinkPath, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
		if err != nil {
			return err
		}
		defer f.Close()
		_, err = f.WriteString(line + "\n")
		return err
	}
	sinkCount := func() int {
		b, err := os.ReadFile(sinkPath)
		if err != nil {
			return 0
		}
		trimmed := strings.TrimSpace(string(b))
		if trimmed == "" {
			return 0
		}
		return len(strings.Split(trimmed, "\n"))
	}

	s1, err := idempotency.Open(ledgerPath, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	c1 := microagent.NewEffectCoordinator(s1)
	auth := microagent.BoundAuthority{Principal: "svc-worker", Domain: "local.fak"}
	intent := microagent.BoundEffectIntent{
		EffectIntent: microagent.EffectIntent{
			ContextID:        "attempt-1",
			Capability:       "write",
			Resource:         "repo/file.go",
			Operation:        "append_sink",
			IdempotencyToken: "tok-bound-1",
		},
		PayloadDigest: "sha256:aaaa",
	}

	if _, err := c1.RunBound(context.Background(), microagent.BoundAuthority{Principal: "", Domain: "local.fak"}, intent, []string{"write"}, func() (string, error) {
		_ = appendSink("bad-auth")
		return "bad", nil
	}, func(context.Context, microagent.EffectIntent, string) error { return nil }); !errors.Is(err, microagent.ErrBoundIdentityInvalid) {
		t.Fatalf("missing principal err=%v, want ErrBoundIdentityInvalid", err)
	}
	if _, err := c1.RunBound(context.Background(), auth, microagent.BoundEffectIntent{EffectIntent: intent.EffectIntent}, []string{"write"}, func() (string, error) {
		_ = appendSink("bad-digest")
		return "bad", nil
	}, func(context.Context, microagent.EffectIntent, string) error { return nil }); !errors.Is(err, microagent.ErrBoundIdentityInvalid) {
		t.Fatalf("missing digest err=%v, want ErrBoundIdentityInvalid", err)
	}
	if sinkCount() != 0 {
		t.Fatalf("sink mutated on invalid binding: count=%d", sinkCount())
	}

	out1, err := c1.RunBound(context.Background(), auth, intent, []string{"write"}, func() (string, error) {
		if err := appendSink("entry-1"); err != nil {
			return "", err
		}
		return "ok-1", nil
	}, func(_ context.Context, _ microagent.EffectIntent, res string) error {
		if res != "ok-1" || sinkCount() != 1 {
			return errors.New("readback mismatch")
		}
		return nil
	})
	if err != nil || out1.Replayed || !out1.Verified || sinkCount() != 1 {
		t.Fatalf("first RunBound out=%+v err=%v sink=%d", out1, err, sinkCount())
	}

	s2, err := idempotency.Open(ledgerPath, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	c2 := microagent.NewEffectCoordinator(s2)

	retryNewAttempt := intent
	retryNewAttempt.ContextID = "attempt-2"
	out2, err := c2.RunBound(context.Background(), auth, retryNewAttempt, []string{"write"}, func() (string, error) {
		_ = appendSink("dup-should-not-run")
		return "dup", nil
	}, func(_ context.Context, _ microagent.EffectIntent, res string) error {
		if res != "ok-1" {
			return errors.New("wrong replay result")
		}
		return nil
	})
	if err != nil || !out2.Replayed || !out2.Verified || sinkCount() != 1 {
		t.Fatalf("restart replay out=%+v err=%v sink=%d", out2, err, sinkCount())
	}

	badPayload := retryNewAttempt
	badPayload.PayloadDigest = "sha256:bbbb"
	if _, err := c2.RunBound(context.Background(), auth, badPayload, []string{"write"}, func() (string, error) {
		_ = appendSink("conflict-payload")
		return "bad", nil
	}, func(context.Context, microagent.EffectIntent, string) error { return nil }); !errors.Is(err, idempotency.ErrIdentityConflict) {
		t.Fatalf("payload conflict err=%v, want ErrIdentityConflict", err)
	}

	badResource := retryNewAttempt
	badResource.Resource = "repo/other.go"
	if _, err := c2.RunBound(context.Background(), auth, badResource, []string{"write"}, func() (string, error) {
		_ = appendSink("conflict-resource")
		return "bad", nil
	}, func(context.Context, microagent.EffectIntent, string) error { return nil }); !errors.Is(err, idempotency.ErrIdentityConflict) {
		t.Fatalf("resource conflict err=%v, want ErrIdentityConflict", err)
	}

	badAuth := microagent.BoundAuthority{Principal: "other-principal", Domain: "local.fak"}
	if _, err := c2.RunBound(context.Background(), badAuth, retryNewAttempt, []string{"write"}, func() (string, error) {
		_ = appendSink("conflict-principal")
		return "bad", nil
	}, func(context.Context, microagent.EffectIntent, string) error { return nil }); !errors.Is(err, idempotency.ErrIdentityConflict) {
		t.Fatalf("principal conflict err=%v, want ErrIdentityConflict", err)
	}
	if sinkCount() != 1 {
		t.Fatalf("sink mutated on identity conflicts: count=%d", sinkCount())
	}

	ambIntent := microagent.BoundEffectIntent{
		EffectIntent: microagent.EffectIntent{
			ContextID:        "attempt-amb-1",
			Capability:       "write",
			Resource:         "repo/amb.go",
			Operation:        "append_sink",
			IdempotencyToken: "tok-amb-1",
		},
		PayloadDigest: "sha256:cccc",
	}
	if _, err := c2.RunBound(context.Background(), auth, ambIntent, []string{"write"}, func() (string, error) {
		return "", errors.New("transport lost")
	}, func(context.Context, microagent.EffectIntent, string) error { return nil }); err == nil {
		t.Fatal("expected apply error")
	}

	s3, err := idempotency.Open(ledgerPath, time.Hour)
	if err != nil {
		t.Fatal(err)
	}
	c3 := microagent.NewEffectCoordinator(s3)
	ambRetry := ambIntent
	ambRetry.ContextID = "attempt-amb-2"
	if _, err := c3.RunBound(context.Background(), auth, ambRetry, []string{"write"}, func() (string, error) {
		_ = appendSink("blind-retry-forbidden")
		return "bad", nil
	}, func(context.Context, microagent.EffectIntent, string) error { return nil }); !errors.Is(err, idempotency.ErrUnknownApplied) {
		t.Fatalf("ambiguous retry err=%v, want ErrUnknownApplied", err)
	}
	if sinkCount() != 1 {
		t.Fatalf("sink mutated on ambiguous retry: count=%d", sinkCount())
	}
}
