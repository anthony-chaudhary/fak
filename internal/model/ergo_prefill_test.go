package model

import (
	"math"
	"testing"
)

// fak-test:runtime fast est=3s
func TestErgoWavePrefillMatchesTokenLoopAndReducesRefills(t *testing.T) {
	_, streamed, _, _, _, _ := ergoQ4KExpertModels(t)
	prompt := []int{1, 7, 3, 12, 5, 9, 2, 11, 4, 8, 6, 10}
	const slots, steps = 3, 4

	t.Setenv("FAK_ERGO_PREFILL_WAVE", "0")
	serialSess := streamed.NewSession()
	if err := serialSess.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: slots}); err != nil {
		t.Fatal(err)
	}
	want, wantIDs := ergoGreedyRun(serialSess, prompt, steps)
	serialStats, ok := serialSess.ErgoExpertLRU()
	if !ok {
		t.Fatal("serial LRU stats missing")
	}

	t.Setenv("FAK_ERGO_PREFILL_WAVE", "1")
	waveSess := streamed.NewSession()
	if err := waveSess.AttachErgoExpertLRU(ErgoExpertLRUConfig{SlotsPerLayer: slots}); err != nil {
		t.Fatal(err)
	}
	got, gotIDs := ergoGreedyRun(waveSess, prompt, steps)
	waveStats, ok := waveSess.ErgoExpertLRU()
	if !ok {
		t.Fatal("wave LRU stats missing")
	}

	for i := range wantIDs {
		if gotIDs[i] != wantIDs[i] {
			t.Fatalf("wave greedy %v != token-loop %v", gotIDs, wantIDs)
		}
	}
	for step := range want {
		scale := 0.0
		for _, v := range want[step] {
			scale = math.Max(scale, math.Abs(float64(v)))
		}
		for j := range want[step] {
			if d := math.Abs(float64(got[step][j] - want[step][j])); d > 1e-4*scale+1e-5 {
				t.Fatalf("step %d logit %d: wave %v != token-loop %v", step, j, got[step][j], want[step][j])
			}
		}
	}
	if waveStats.Tokens != serialStats.Tokens {
		t.Fatalf("tokens %d != %d", waveStats.Tokens, serialStats.Tokens)
	}
	if waveStats.Refills >= serialStats.Refills || waveStats.MissBytes >= serialStats.MissBytes {
		t.Fatalf("wave prefill did not reduce refills/miss_bytes: wave=%+v serial=%+v", waveStats, serialStats)
	}
}
