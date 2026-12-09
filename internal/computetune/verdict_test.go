package computetune

import (
	"context"
	"slices"
	"testing"
	"time"
)

func TestVerdictWithinNoise(t *testing.T) {
	v := Verdict(100, 99, 3.0, 0.005, 0, 0, 0, 0, 0, 0)
	if v.Accepted || v.Reason != RefusalWithinNoise {
		t.Fatalf("got %+v, want refused %q", v, RefusalWithinNoise)
	}
}

func TestVerdictSelectedAboveNoise(t *testing.T) {
	v := Verdict(100, 70, 1.0, 0.05, 0, 0, 0, 0, 0, 0)
	if !v.Accepted || v.Reason != "" {
		t.Fatalf("got %+v, want accepted", v)
	}
}

func TestVerdictImplausible(t *testing.T) {
	v := Verdict(100, 20, 1.0, 0.05, 0, 0, 0, 500, 100, 4.0)
	if v.Accepted || v.Reason != RefusalImplausible {
		t.Fatalf("got %+v, want refused %q", v, RefusalImplausible)
	}
}

func TestTuneKeepsFallbackWithinNoise(t *testing.T) {
	p := profile(64, 64, 64)
	ref := fakeCandidate{id: "reference", result: func(Profile) ([]float32, error) { return []float32{1}, nil }}
	fb := fakeCandidate{id: "fallback", result: ref.result}
	cand := fakeCandidate{id: "cand", result: ref.result}

	fbSamples := []time.Duration{985 * time.Microsecond, 1000 * time.Microsecond, 1015 * time.Microsecond}
	candSamples := []time.Duration{975 * time.Microsecond, 990 * time.Microsecond, 1005 * time.Microsecond}
	idx := map[string]int{}
	measure := func(_ context.Context, c Candidate, _ Profile) (time.Duration, error) {
		i := idx[c.ID()]
		idx[c.ID()] = i + 1
		if c.ID() == "fallback" {
			return fbSamples[i%len(fbSamples)], nil
		}
		return candSamples[i%len(candSamples)], nil
	}

	policy := Policy{
		Warmup:            0,
		Repeats:           3,
		Statistic:         "median",
		TimerDomain:       "host-monotonic",
		FallbackCandidate: "fallback",
		MinRelativeGain:   0.005,
	}
	manifest, report, err := Tune(context.Background(), []Profile{p}, []Candidate{fb, cand}, ref, exact, measure, policy)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := manifest.Lookup(p); got != "fallback" {
		t.Fatalf("selected %q, want fallback", got)
	}
	cr := resultByID(report.Profiles[0].Candidates, "cand")
	if cr == nil || cr.RefusalReason != RefusalWithinNoise {
		t.Fatalf("cand refusal = %+v, want %q", cr, RefusalWithinNoise)
	}
}

func TestTuneRefusesImplausible(t *testing.T) {
	p := profile(100, 100, 100)
	ref := fakeCandidate{id: "reference", result: func(Profile) ([]float32, error) { return []float32{1}, nil }}
	fb := fakeCandidate{id: "fallback", result: ref.result}
	cand := fakeCandidate{id: "cand", result: ref.result}

	measure := func(_ context.Context, c Candidate, _ Profile) (time.Duration, error) {
		if c.ID() == "fallback" {
			return 10 * time.Millisecond, nil
		}
		return 1 * time.Microsecond, nil
	}

	policy := Policy{
		Warmup:            0,
		Repeats:           3,
		Statistic:         "median",
		TimerDomain:       "host-monotonic",
		FallbackCandidate: "fallback",
		PeakFLOPsPerSec:   1e11,
		MaxPlausibleRatio: 4.0,
	}
	manifest, report, err := Tune(context.Background(), []Profile{p}, []Candidate{fb, cand}, ref, exact, measure, policy)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := manifest.Lookup(p); got != "fallback" {
		t.Fatalf("selected %q, want fallback", got)
	}
	cr := resultByID(report.Profiles[0].Candidates, "cand")
	if cr == nil || cr.RefusalReason != RefusalImplausible {
		t.Fatalf("cand refusal = %+v, want %q", cr, RefusalImplausible)
	}
}

func TestTuneABBAScheduleOrder(t *testing.T) {
	p := profile(32, 32, 32)
	ref := fakeCandidate{id: "reference", result: func(Profile) ([]float32, error) { return []float32{1}, nil }}
	fb := fakeCandidate{id: "fallback", result: ref.result}
	cand := fakeCandidate{id: "cand", result: ref.result}

	var calls []string
	measure := func(_ context.Context, c Candidate, _ Profile) (time.Duration, error) {
		calls = append(calls, c.ID())
		if c.ID() == "fallback" {
			return 100 * time.Microsecond, nil
		}
		return 70 * time.Microsecond, nil
	}

	policy := Policy{
		Warmup:            0,
		Repeats:           4,
		Statistic:         "median",
		TimerDomain:       "host-monotonic",
		FallbackCandidate: "fallback",
		Schedule:          ScheduleABBA,
		MinImprovementPct: 0.05,
	}
	manifest, report, err := Tune(context.Background(), []Profile{p}, []Candidate{fb, cand}, ref, exact, measure, policy)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := manifest.Lookup(p); got != "cand" {
		t.Fatalf("selected %q, want cand", got)
	}
	abbaCalls := calls[4:]
	wantOrder := []string{"fallback", "cand", "cand", "fallback", "fallback", "cand", "cand", "fallback"}
	if !slices.Equal(abbaCalls, wantOrder) {
		t.Fatalf("ABBA call order = %v, want %v", abbaCalls, wantOrder)
	}
	cr := resultByID(report.Profiles[0].Candidates, "cand")
	if cr == nil || len(cr.FallbackSamples) != 4 || cr.Verdict == nil || !cr.Verdict.Accepted {
		t.Fatalf("unexpected ABBA candidate result: %+v", cr)
	}
}

func TestTuneABBATieDoesNotPromote(t *testing.T) {
	p := profile(32, 32, 32)
	ref := fakeCandidate{id: "reference", result: func(Profile) ([]float32, error) { return []float32{1}, nil }}
	fb := fakeCandidate{id: "fallback", result: ref.result}
	cand := fakeCandidate{id: "cand", result: ref.result}

	measure := func(_ context.Context, _ Candidate, _ Profile) (time.Duration, error) {
		return 100 * time.Microsecond, nil
	}

	policy := Policy{
		Warmup:            0,
		Repeats:           4,
		Statistic:         "median",
		TimerDomain:       "host-monotonic",
		FallbackCandidate: "fallback",
		Schedule:          ScheduleABBA,
		MinImprovementPct: 0,
	}
	manifest, report, err := Tune(context.Background(), []Profile{p}, []Candidate{fb, cand}, ref, exact, measure, policy)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := manifest.Lookup(p); got != "fallback" {
		t.Fatalf("tie promoted %q, want fallback", got)
	}
	cr := resultByID(report.Profiles[0].Candidates, "cand")
	if cr == nil || cr.Verdict == nil || cr.Verdict.Accepted {
		t.Fatalf("expected refused tie verdict, got %+v", cr)
	}
}

func TestTuneABBADriftResistant(t *testing.T) {
	p := profile(32, 32, 32)
	ref := fakeCandidate{id: "reference", result: func(Profile) ([]float32, error) { return []float32{1}, nil }}
	fb := fakeCandidate{id: "fallback", result: ref.result}
	noop := fakeCandidate{id: "noop", result: ref.result}

	newDriftMeasure := func() Measure {
		step := 0
		return func(_ context.Context, _ Candidate, _ Profile) (time.Duration, error) {
			step++
			return time.Duration(1000-step*50) * time.Microsecond, nil
		}
	}

	seqPolicy := Policy{
		Warmup:            0,
		Repeats:           4,
		Statistic:         "median",
		TimerDomain:       "host-monotonic",
		FallbackCandidate: "fallback",
		Schedule:          ScheduleSequential,
	}
	seqManifest, _, err := Tune(context.Background(), []Profile{p}, []Candidate{fb, noop}, ref, exact, newDriftMeasure(), seqPolicy)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := seqManifest.Lookup(p); got != "noop" {
		t.Fatalf("sequential mode selected %q, want drift-fooled noop", got)
	}

	abbaPolicy := seqPolicy
	abbaPolicy.Schedule = ScheduleABBA
	abbaManifest, _, err := Tune(context.Background(), []Profile{p}, []Candidate{fb, noop}, ref, exact, newDriftMeasure(), abbaPolicy)
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := abbaManifest.Lookup(p); got != "fallback" {
		t.Fatalf("ABBA mode selected %q under monotonic drift, want fallback", got)
	}
}
