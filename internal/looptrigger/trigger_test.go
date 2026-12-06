package looptrigger

import (
	"bytes"
	"encoding/json"
	"math"
	"reflect"
	"sync"
	"testing"
	"time"
)

func base() Input {
	return Input{Loop: "super-loop", ObservedAt: time.Date(2026, 8, 31, 12, 0, 0, 0, time.UTC), EligibleUnits: 8, OldestAge: 2 * time.Hour, SourceAge: 20 * time.Second, MaxSourceAge: 5 * time.Minute, OfferedCapacity: 4, RequiredCapacity: 1, SinceLastRun: 2 * time.Hour, Cooldown: time.Hour, ServiceWindow: 4 * time.Hour, ExpectedValue: 10, ValueFloor: 5, EstimatedWall: 15 * time.Minute, EstimatedAttention: 2 * time.Minute, EvidenceRefs: []string{"issue:10352", "lease:loops"}}
}

func TestEvaluateClassifications(t *testing.T) {
	tests := []struct {
		name     string
		mutate   func(*Input)
		decision Decision
		reason   Reason
		timing   string
	}{
		{"no-demand", func(i *Input) { i.EligibleUnits = 0 }, Skip, NoDemand, "TIMELY"},
		{"stale", func(i *Input) { i.SourceAge = 6 * time.Minute }, Defer, InputStale, "TIMELY"},
		{"overlap", func(i *Input) { i.OverlapCount = 1 }, Merge, AlreadyOwned, "TIMELY"},
		{"no-capacity", func(i *Input) { i.OfferedCapacity = 0 }, Defer, NoCapacity, "TIMELY"},
		{"too-early", func(i *Input) { i.SinceLastRun = 30 * time.Minute }, Defer, Cooldown, "EARLY"},
		{"below-value", func(i *Input) { i.ExpectedValue = 4 }, Skip, BelowValueFloor, "TIMELY"},
		{"timely", func(i *Input) {}, Run, DemandReady, "TIMELY"},
		{"overdue", func(i *Input) { i.OldestAge = 5 * time.Hour }, Run, Deadline, "OVERDUE"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := base()
			tt.mutate(&in)
			got := Evaluate(in)
			if got.Decision != tt.decision || got.Reason != tt.reason || got.Timing.State != tt.timing {
				t.Fatalf("got %s/%s/%s", got.Decision, got.Reason, got.Timing.State)
			}
		})
	}
}

func TestEvaluatePrecedenceAndStableJSON(t *testing.T) {
	in := base()
	in.EligibleUnits = 0
	in.SourceAge = time.Hour
	in.OverlapCount = 1
	got := Evaluate(in)
	if got.Reason != NoDemand {
		t.Fatalf("precedence=%s", got.Reason)
	}
	b, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	var decoded Receipt
	if err := json.Unmarshal(b, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.Schema != Schema || decoded.ObservedAt != "2026-08-31T12:00:00Z" || len(decoded.EvidenceRefs) != 2 {
		t.Fatalf("unstable receipt: %s", b)
	}
}

func TestValidateAdversarialInputs(t *testing.T) {
	if err := Validate(base()); err != nil {
		t.Fatalf("valid base input rejected: %v", err)
	}
	cases := []struct {
		name   string
		mutate func(*Input)
	}{
		{"missing-loop", func(i *Input) { i.Loop = "   " }},
		{"zero-observed-at", func(i *Input) { i.ObservedAt = time.Time{} }},
		{"negative-eligible", func(i *Input) { i.EligibleUnits = -1 }},
		{"negative-overlap", func(i *Input) { i.OverlapCount = -1 }},
		{"negative-offered-capacity", func(i *Input) { i.OfferedCapacity = -1 }},
		{"zero-required-capacity", func(i *Input) { i.RequiredCapacity = 0 }},
		{"negative-required-capacity", func(i *Input) { i.RequiredCapacity = -2 }},
		{"negative-oldest-age", func(i *Input) { i.OldestAge = -time.Second }},
		{"negative-source-age", func(i *Input) { i.SourceAge = -time.Second }},
		{"negative-max-source-age", func(i *Input) { i.MaxSourceAge = -time.Second }},
		{"negative-since-last-run", func(i *Input) { i.SinceLastRun = -time.Second }},
		{"negative-cooldown", func(i *Input) { i.Cooldown = -time.Second }},
		{"negative-service-window", func(i *Input) { i.ServiceWindow = -time.Second }},
		{"negative-estimated-wall", func(i *Input) { i.EstimatedWall = -time.Second }},
		{"negative-estimated-attention", func(i *Input) { i.EstimatedAttention = -time.Second }},
		{"nan-expected-value", func(i *Input) { i.ExpectedValue = math.NaN() }},
		{"inf-value-floor", func(i *Input) { i.ValueFloor = math.Inf(1) }},
		{"blank-evidence-ref", func(i *Input) { i.EvidenceRefs = []string{"issue:1", "  "} }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			in := base()
			tc.mutate(&in)
			if err := Validate(in); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}
}

func TestEvaluateFailClosedClampingAndClockBoundaries(t *testing.T) {
	t.Run("unvalidated adversarial inputs fail closed and marshal cleanly", func(t *testing.T) {
		in := base()
		in.OldestAge = -5 * time.Second
		in.SourceAge = -2 * time.Second
		in.OverlapCount = -3
		in.OfferedCapacity = 0
		in.RequiredCapacity = 0
		got := Evaluate(in)
		if got.Decision != Defer || got.Reason != NoCapacity {
			t.Fatalf("zero required capacity = %s/%s, want DEFER/NO_CAPACITY", got.Decision, got.Reason)
		}
		if got.Demand.OldestAgeSeconds < 0 || got.Freshness.SourceAgeSeconds < 0 || got.Ownership.OverlapCount < 0 {
			t.Fatalf("negative fields leaked into receipt: %+v", got)
		}

		nanIn := base()
		nanIn.ExpectedValue = math.NaN()
		nanGot := Evaluate(nanIn)
		if nanGot.Decision != Skip || nanGot.Reason != BelowValueFloor {
			t.Fatalf("NaN expected value = %s/%s, want SKIP/BELOW_VALUE_FLOOR", nanGot.Decision, nanGot.Reason)
		}
		if _, err := json.Marshal(nanGot); err != nil {
			t.Fatalf("marshal after NaN sanitization failed: %v", err)
		}

		missingLoop := base()
		missingLoop.Loop = " "
		if r := Evaluate(missingLoop); r.Decision != Skip || r.Reason != NoDemand {
			t.Fatalf("missing loop = %s/%s, want SKIP/NO_DEMAND", r.Decision, r.Reason)
		}
	})

	t.Run("exact clock and threshold boundaries", func(t *testing.T) {
		pst := time.FixedZone("PST", -8*3600)
		in := base()
		in.ObservedAt = time.Date(2026, 8, 31, 4, 0, 0, 123000000, pst)
		in.SourceAge = 5 * time.Minute
		in.MaxSourceAge = 5 * time.Minute
		in.OfferedCapacity = 2
		in.RequiredCapacity = 2
		in.SinceLastRun = time.Hour
		in.Cooldown = time.Hour
		in.OldestAge = 4 * time.Hour
		in.ServiceWindow = 4 * time.Hour
		in.ExpectedValue = 5
		in.ValueFloor = 5

		exact := Evaluate(in)
		if exact.Decision != Run || exact.Reason != DemandReady || exact.Freshness.State != "FRESH" || exact.Timing.State != "TIMELY" || exact.Timing.LatenessSeconds != 0 {
			t.Fatalf("exact boundary = %+v", exact)
		}
		if exact.ObservedAt != "2026-08-31T12:00:00.123Z" {
			t.Fatalf("ObservedAt = %q, want UTC RFC3339Nano", exact.ObservedAt)
		}

		stale := in
		stale.SourceAge = 5*time.Minute + time.Nanosecond
		if r := Evaluate(stale); r.Decision != Defer || r.Reason != InputStale || r.Freshness.State != "STALE" {
			t.Fatalf("stale+1ns = %+v", r)
		}

		early := in
		early.SinceLastRun = time.Hour - time.Nanosecond
		if r := Evaluate(early); r.Decision != Defer || r.Reason != Cooldown || r.Timing.State != "EARLY" {
			t.Fatalf("cooldown-1ns = %+v", r)
		}

		overdue := in
		overdue.OldestAge = 4*time.Hour + 2*time.Second
		if r := Evaluate(overdue); r.Decision != Run || r.Reason != Deadline || r.Timing.State != "OVERDUE" || r.Timing.LatenessSeconds != 2 {
			t.Fatalf("overdue+2s = %+v", r)
		}
	})
}

func TestReceiptJSONCompatibilityAndConcurrentDeterminism(t *testing.T) {
	in := base()
	in.EvidenceRefs = []string{" issue:10477 ", "lease:loops"}
	first := Evaluate(in)
	rawFirst, err := json.Marshal(first)
	if err != nil {
		t.Fatal(err)
	}

	var wire map[string]any
	if err := json.Unmarshal(rawFirst, &wire); err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{"schema", "loop", "observed_at", "decision", "reason", "demand", "freshness", "ownership", "capacity", "timing", "cost", "evidence_refs"} {
		if _, ok := wire[key]; !ok {
			t.Fatalf("missing wire key %q in %s", key, rawFirst)
		}
	}

	emptyRefs := base()
	emptyRefs.EvidenceRefs = nil
	rawNoRefs, err := json.Marshal(Evaluate(emptyRefs))
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Contains(rawNoRefs, []byte("evidence_refs")) {
		t.Fatalf("expected evidence_refs omitempty on empty refs: %s", rawNoRefs)
	}

	const workers = 16
	const iterations = 25
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < iterations; i++ {
				got := Evaluate(in)
				if !reflect.DeepEqual(got, first) {
					errs <- errMismatch{}
					return
				}
				b, err := json.Marshal(got)
				if err != nil || !bytes.Equal(b, rawFirst) {
					errs <- errMismatch{}
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatalf("nondeterministic concurrent evaluation: %v", err)
		}
	}
}

type errMismatch struct{}

func (errMismatch) Error() string { return "receipt mismatch" }
