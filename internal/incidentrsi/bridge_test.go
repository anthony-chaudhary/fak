package incidentrsi

import (
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
)

type customClassifiedErr struct {
	msg   string
	class FaultClass
}

func (e customClassifiedErr) Error() string {
	return e.msg
}

func (e customClassifiedErr) FaultClass() FaultClass {
	return e.class
}

type stubOpenStore struct {
	open map[string]string
}

func (s *stubOpenStore) IsOpen(fp string) (string, bool) {
	id, ok := s.open[fp]
	return id, ok
}

func TestClassifyFault(t *testing.T) {
	cases := []struct {
		name string
		ev   FaultEvent
		want FaultClass
	}{
		{
			name: "invalid_source",
			ev:   FaultEvent{Source: FaultSource("unknown"), Err: errors.New("boom")},
			want: ClassInvalid,
		},
		{
			name: "empty_event",
			ev:   FaultEvent{Source: SourceHook},
			want: ClassInvalid,
		},
		{
			name: "hook_panic",
			ev:   FaultEvent{Source: SourceHook, Component: "pre-commit", Panic: true, Message: "missing config"},
			want: ClassUnexpectedInternal,
		},
		{
			name: "gateway_internal_500",
			ev:   FaultEvent{Source: SourceGateway, Component: "completions", HTTPStatus: 500, Message: "nil frame"},
			want: ClassUnexpectedInternal,
		},
		{
			name: "expected_user_sentinel",
			ev:   FaultEvent{Source: SourceGateway, Err: fmt.Errorf("wrap: %w", ErrExpectedUser)},
			want: ClassExpectedUser,
		},
		{
			name: "expected_user_context_canceled",
			ev:   FaultEvent{Source: SourceGateway, Err: context.Canceled},
			want: ClassExpectedUser,
		},
		{
			name: "expected_user_code",
			ev:   FaultEvent{Source: SourceHook, Code: "policy_block", Message: "blocked"},
			want: ClassExpectedUser,
		},
		{
			name: "expected_user_http_400",
			ev:   FaultEvent{Source: SourceGateway, HTTPStatus: 400, Message: "bad body"},
			want: ClassExpectedUser,
		},
		{
			name: "expected_config_sentinel",
			ev:   FaultEvent{Source: SourceHook, Err: ErrExpectedConfig},
			want: ClassExpectedConfig,
		},
		{
			name: "expected_config_code",
			ev:   FaultEvent{Source: SourceGateway, Code: "MISSING_API_KEY", Message: "no key"},
			want: ClassExpectedConfig,
		},
		{
			name: "expected_config_message",
			ev:   FaultEvent{Source: SourceHook, Message: "invalid config in dos.toml"},
			want: ClassExpectedConfig,
		},
		{
			name: "expected_provider_sentinel",
			ev:   FaultEvent{Source: SourceGateway, Err: ErrExpectedProvider},
			want: ClassExpectedProvider,
		},
		{
			name: "expected_provider_http_429",
			ev:   FaultEvent{Source: SourceGateway, HTTPStatus: 429, Message: "slow down"},
			want: ClassExpectedProvider,
		},
		{
			name: "expected_provider_http_503",
			ev:   FaultEvent{Source: SourceGateway, HTTPStatus: 503, Message: "upstream"},
			want: ClassExpectedProvider,
		},
		{
			name: "expected_provider_message",
			ev:   FaultEvent{Source: SourceGateway, Message: "rate limit exceeded"},
			want: ClassExpectedProvider,
		},
		{
			name: "custom_classified_error",
			ev:   FaultEvent{Source: SourceHook, Err: customClassifiedErr{msg: "x", class: ClassExpectedConfig}},
			want: ClassExpectedConfig,
		},
		{
			name: "unexpected_hook_fault",
			ev:   FaultEvent{Source: SourceHook, Component: "gate_gofmt", Operation: "exec", Err: errors.New("unexpected invariant violation")},
			want: ClassUnexpectedInternal,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := ClassifyFault(tc.ev)
			if got != tc.want {
				t.Fatalf("got %q, want %q", got, tc.want)
			}
		})
	}
}

func TestFingerprintDeterministicAndCanonical(t *testing.T) {
	base := FaultEvent{
		Source:    SourceGateway,
		Component: "router",
		Operation: "dispatch",
		Code:      "internal_error",
		Message:   "nil pointer at 0xdeadbeef1234",
		Timestamp: time.Unix(100, 0),
	}
	sameLogical := FaultEvent{
		Source:    SourceGateway,
		Component: " router ",
		Operation: "dispatch",
		Code:      "INTERNAL_ERROR",
		Message:   "nil   pointer at  0XCAFEBABE9999 ",
		Timestamp: time.Unix(999, 0),
	}
	differentOp := base
	differentOp.Operation = "stream"

	fp1 := Fingerprint(base)
	fp2 := Fingerprint(sameLogical)
	fp3 := Fingerprint(differentOp)

	if len(fp1) != 64 { //boundarylint:ignore CHANGE_DETECTOR_TEST sha256 hex fingerprint width is an algorithm invariant
		t.Fatalf("fingerprint length %d, want 64", len(fp1))
	}
	if _, err := hex.DecodeString(fp1); err != nil {
		t.Fatalf("invalid hex fingerprint %q: %v", fp1, err)
	}
	if fp1 != fp2 {
		t.Fatalf("expected equal fingerprints, got %s vs %s", fp1, fp2)
	}
	if fp1 == fp3 {
		t.Fatalf("expected distinct fingerprints for different operations")
	}
}

func TestIncidentBridgeIgnoresExpectedFaults(t *testing.T) {
	b := NewIncidentBridge(DefaultConfig())

	d := b.Process(FaultEvent{
		Source:     SourceGateway,
		Component:  "completions",
		HTTPStatus: 429,
		Message:    "rate limit",
	})
	if d.Action != ActionIgnored {
		t.Fatalf("got action %q, want %q", d.Action, ActionIgnored)
	}
	if d.Class != ClassExpectedProvider {
		t.Fatalf("got class %q, want %q", d.Class, ClassExpectedProvider)
	}
	if d.Receipt != nil {
		t.Fatalf("expected nil receipt for ignored fault")
	}
	if len(b.Receipts()) != 0 {
		t.Fatalf("expected 0 receipts, got %d", len(b.Receipts()))
	}
}

func TestIncidentBridgeDebouncesAndReopensAfterResolve(t *testing.T) {
	now := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	cfg := DefaultConfig()
	cfg.Cooldown = 2 * time.Minute
	cfg.Now = func() time.Time { return now }

	b := NewIncidentBridge(cfg)
	ev := FaultEvent{
		Source:    SourceHook,
		Component: "gate_provenance",
		Operation: "verify",
		Err:       errors.New("assertion failed: nil node at 0x1234"),
	}

	first := b.Process(ev)
	if first.Action != ActionLaunched || first.Receipt == nil {
		t.Fatalf("expected ActionLaunched with receipt, got %+v", first)
	}

	now = now.Add(30 * time.Second)
	second := b.Process(ev)
	if second.Action != ActionDebounced {
		t.Fatalf("expected ActionDebounced, got %q", second.Action)
	}
	if second.SuppressedCount != 1 {
		t.Fatalf("expected SuppressedCount 1, got %d", second.SuppressedCount)
	}

	now = now.Add(3 * time.Minute)
	third := b.Process(ev)
	if third.Action != ActionDeduplicated {
		t.Fatalf("expected ActionDeduplicated for open incident after cooldown, got %q", third.Action)
	}
	if third.ExistingIncidentID != first.Receipt.ReceiptID {
		t.Fatalf("expected ExistingIncidentID %q, got %q", first.Receipt.ReceiptID, third.ExistingIncidentID)
	}

	b.ResolveIncident(first.Fingerprint)
	fourth := b.Process(ev)
	if fourth.Action != ActionLaunched || fourth.Receipt == nil {
		t.Fatalf("expected ActionLaunched after resolve and cooldown, got %+v", fourth)
	}
	if len(b.Receipts()) != 2 {
		t.Fatalf("expected 2 receipts, got %d", len(b.Receipts()))
	}
}

func TestIncidentBridgeDeduplicatesKnownOpenStore(t *testing.T) {
	ev := FaultEvent{
		Source:    SourceGateway,
		Component: "wire_codec",
		Operation: "decode",
		Err:       errors.New("unexpected frame tag"),
	}
	fp := Fingerprint(ev)
	cfg := DefaultConfig()
	cfg.OpenStore = &stubOpenStore{
		open: map[string]string{fp: "fak#10492"},
	}

	b := NewIncidentBridge(cfg)
	d := b.Process(ev)
	if d.Action != ActionDeduplicated {
		t.Fatalf("got action %q, want %q", d.Action, ActionDeduplicated)
	}
	if d.ExistingIncidentID != "fak#10492" {
		t.Fatalf("got ExistingIncidentID %q, want fak#10492", d.ExistingIncidentID)
	}
	if len(b.Receipts()) != 0 {
		t.Fatalf("expected 0 receipts, got %d", len(b.Receipts()))
	}
}

func TestIncidentBridgeBoundedReceiptAndBudget(t *testing.T) {
	cfg := DefaultConfig()
	cfg.MaxLaunches = 2
	cfg.MaxSummaryBytes = 24
	cfg.MaxMetadataKeys = 2
	cfg.MaxMetadataBytes = 8

	b := NewIncidentBridge(cfg)

	d1 := b.Process(FaultEvent{
		Source:    SourceHook,
		Component: "hooks",
		Operation: "run",
		Message:   strings.Repeat("é", 20),
		Metadata: map[string]string{
			"k3": "value-three",
			"k1": "value-one-long",
			"k2": "value-two",
		},
	})
	if d1.Action != ActionLaunched || d1.Receipt == nil {
		t.Fatalf("expected launch for first fault, got %+v", d1)
	}
	if len(d1.Receipt.Summary) > cfg.MaxSummaryBytes {
		t.Fatalf("summary exceeded max bytes: %d > %d", len(d1.Receipt.Summary), cfg.MaxSummaryBytes)
	}
	if len(d1.Receipt.Metadata) != 2 {
		t.Fatalf("metadata key count %d, want 2", len(d1.Receipt.Metadata))
	}
	if _, hasK3 := d1.Receipt.Metadata["k3"]; hasK3 {
		t.Fatalf("expected sorted key truncation to drop k3")
	}
	if len(d1.Receipt.Metadata["k1"]) > cfg.MaxMetadataBytes {
		t.Fatalf("metadata value exceeded max bytes: %d", len(d1.Receipt.Metadata["k1"]))
	}

	d2 := b.Process(FaultEvent{
		Source:    SourceGateway,
		Component: "gw",
		Operation: "op2",
		Message:   "second unique fault",
	})
	if d2.Action != ActionLaunched {
		t.Fatalf("expected launch for second unique fault, got %q", d2.Action)
	}

	d3 := b.Process(FaultEvent{
		Source:    SourceGateway,
		Component: "gw",
		Operation: "op3",
		Message:   "third unique fault",
	})
	if d3.Action != ActionBudgetCapped {
		t.Fatalf("expected ActionBudgetCapped, got %q", d3.Action)
	}
	if len(b.Receipts()) != 2 {
		t.Fatalf("expected 2 receipts, got %d", len(b.Receipts()))
	}
}

func TestIncidentBridgeConcurrentExactOnce(t *testing.T) {
	b := NewIncidentBridge(DefaultConfig())
	ev := FaultEvent{
		Source:    SourceGateway,
		Component: "stream",
		Operation: "flush",
		Err:       errors.New("unexpected state"),
	}

	const workers = 16
	var wg sync.WaitGroup
	results := make([]Decision, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			results[idx] = b.Process(ev)
		}(i)
	}
	wg.Wait()

	launched := 0
	for _, r := range results {
		if r.Action == ActionLaunched {
			launched++
		}
	}
	if launched != 1 {
		t.Fatalf("expected exactly 1 launch under concurrency, got %d", launched)
	}
	if len(b.Receipts()) != 1 {
		t.Fatalf("expected 1 receipt, got %d", len(b.Receipts()))
	}
}
