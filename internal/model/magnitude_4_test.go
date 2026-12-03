package model

import (
	"math"
	"testing"
)

func TestMagnitude4PairedSignWinsAndEarlyStop(t *testing.T) {
	cfg := DefaultPairedSignConfig()

	// 8 consecutive challenger wins: at n=7, M_7 = 128/8 = 16 < 20; at n=8, M_8 = 256/9 = 28.44 >= 20.
	wins := make([]PairedRound, 10)
	for i := range wins {
		wins[i] = PairedRound{Challenger: 9.5, Incumbent: 10.0}
	}
	res, err := EvaluatePairedSignTest(wins, cfg)
	if err != nil {
		t.Fatalf("EvaluatePairedSignTest failed: %v", err)
	}
	if res.Verdict != PairedSignChallengerWins {
		t.Fatalf("Verdict = %v, want %v", res.Verdict, PairedSignChallengerWins)
	}
	if res.Rounds != 8 || res.Wins != 8 {
		t.Fatalf("Rounds=%d Wins=%d, want 8/8", res.Rounds, res.Wins)
	}
	if res.Martingale < res.Threshold {
		t.Fatalf("Martingale=%v < Threshold=%v", res.Martingale, res.Threshold)
	}

	// Stop at first not-ahead round.
	notAhead := []PairedRound{
		{Challenger: 9.5, Incumbent: 10.0},
		{Challenger: 9.8, Incumbent: 10.0},
		{Challenger: 10.0, Incumbent: 10.0}, // not ahead
		{Challenger: 9.0, Incumbent: 10.0},
	}
	res, err = EvaluatePairedSignTest(notAhead, cfg)
	if err != nil {
		t.Fatalf("EvaluatePairedSignTest not-ahead failed: %v", err)
	}
	if res.Verdict != PairedSignStoppedNotAhead {
		t.Fatalf("Verdict = %v, want %v", res.Verdict, PairedSignStoppedNotAhead)
	}
	if res.Rounds != 3 || res.Wins != 2 {
		t.Fatalf("Rounds=%d Wins=%d, want 3/2", res.Rounds, res.Wins)
	}
}

func TestMagnitude4MartingaleAndValidation(t *testing.T) {
	if got := UniformMixtureMartingale(7, 7); math.Abs(got-16.0) > 1e-9 {
		t.Fatalf("M(7,7) = %v, want 16", got)
	}
	if got := UniformMixtureMartingale(8, 8); math.Abs(got-(256.0/9.0)) > 1e-9 {
		t.Fatalf("M(8,8) = %v, want 256/9", got)
	}

	badCfg := DefaultPairedSignConfig()
	badCfg.Alpha = 1.5
	if _, err := NewPairedSignTester(badCfg); err == nil {
		t.Fatalf("expected error for Alpha >= 1")
	}

	if _, err := EvaluatePairedSignTest([]PairedRound{{Challenger: -1, Incumbent: 1}}, DefaultPairedSignConfig()); err == nil {
		t.Fatalf("expected error for non-positive measurement")
	}
}
