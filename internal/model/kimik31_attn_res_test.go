package model

// fak-test:runtime fast est=10ms lane=default

import (
	"math"
	"math/rand"
	"testing"
)

func naiveAttnResMix(bank [][]float64, prefix []float64, scoreProjW, scoreNormW []float64, eps float64) []float64 {
	H := len(prefix)
	rows := make([][]float64, 0, len(bank)+1)
	rows = append(rows, bank...)
	rows = append(rows, prefix)
	scores := make([]float64, len(rows))
	for r, row := range rows {
		var ss float64
		for _, v := range row {
			ss += v * v
		}
		inv := 1.0 / math.Sqrt(ss/float64(H)+eps)
		var s float64
		for h := 0; h < H; h++ {
			s += row[h] * inv * scoreNormW[h] * scoreProjW[h]
		}
		scores[r] = s
	}
	m := scores[0]
	for _, v := range scores[1:] {
		if v > m {
			m = v
		}
	}
	var sum float64
	probs := make([]float64, len(scores))
	for i, v := range scores {
		probs[i] = math.Exp(v - m)
		sum += probs[i]
	}
	for i := range probs {
		probs[i] /= sum
	}
	out := make([]float64, H)
	for r, row := range rows {
		for h := 0; h < H; h++ {
			out[h] += probs[r] * row[h]
		}
	}
	return out
}

func TestAttnResScoreMatchesReference(t *testing.T) {
	const H = 6
	rng := rand.New(rand.NewSource(5))
	pick := func() []float64 {
		out := make([]float64, H)
		for i := range out {
			out[i] = rng.Float64()*2 - 1
		}
		return out
	}
	scoreProjW := pick()
	scoreNormW := pick()
	_ = scoreNormW

	bank := NewKimiK31AttnResBank(2, H, 3)
	prefix := make([]float32, 2*H)
	for i := range prefix {
		prefix[i] = float32(rng.Float64()*2 - 1)
	}
	for w := 0; w < 2; w++ {
		snap := make([]float32, 2*H)
		for i := range snap {
			snap[i] = float32(rng.Float64()*2 - 1)
		}
		bank.Write(snap)
	}

	got := KimiK31AttnResScore(prefix, bank, f32s(scoreProjW), f32s(scoreNormW), 1e-5)

	for tok := 0; tok < 2; tok++ {
		bankRows := [][]float64{
			f64s(bank.row(tok, 0)), f64s(bank.row(tok, 1)),
		}
		want := naiveAttnResMix(bankRows, f64s(prefix[tok*H:(tok+1)*H]), scoreProjW, scoreNormW, 1e-5)
		for h := 0; h < H; h++ {
			if math.Abs(float64(got[tok*H+h])-want[h]) > 1e-5 {
				t.Errorf("token %d dim %d: got %v want %v", tok, h, got[tok*H+h], want[h])
			}
		}
	}
}

func TestAttnResZeroBankIsIdentity(t *testing.T) {
	const H = 4
	bank := NewKimiK31AttnResBank(1, H, 3)
	prefix := []float32{1, -2, 3, -4}
	got := KimiK31AttnResScore(prefix, bank, make([]float32, H), make([]float32, H), 1e-5)
	for h := range prefix {
		if got[h] != prefix[h] {
			t.Fatalf("nvb=0 dim %d: got %v want the prefix %v", h, got[h], prefix[h])
		}
	}
}

func TestAttnResWriteAdvancesCursorAndBankRow(t *testing.T) {
	const H = 3
	bank := NewKimiK31AttnResBank(1, H, 2)
	if bank.NumValidBlocksFor() != 0 {
		t.Fatalf("fresh bank cursor = %d, want 0", bank.NumValidBlocksFor())
	}
	first := []float32{1, 2, 3}
	bank.Write(first)
	if bank.NumValidBlocksFor() != 1 {
		t.Fatalf("cursor after 1 write = %d, want 1", bank.NumValidBlocksFor())
	}
	for h, v := range first {
		if got := bank.row(0, 0)[h]; got != v {
			t.Fatalf("bank row 0 dim %d = %v, want %v", h, got, v)
		}
	}
	second := []float32{4, 5, 6}
	bank.Write(second)
	for h, v := range second {
		if got := bank.row(0, 1)[h]; got != v {
			t.Fatalf("bank row 1 dim %d = %v, want %v", h, got, v)
		}
	}
}

func TestAttnResAggregateAppliesOutNorm(t *testing.T) {
	const H = 4
	bank := NewKimiK31AttnResBank(1, H, 2)
	outNormW := []float32{1, 1, 1, 1}
	scoreProjW := []float32{1, 0, 0, 0}
	scoreNormW := []float32{1, 1, 1, 1}
	prefix := []float32{3, 3, 3, 3}

	got := KimiK31AttnResAggregate(prefix, bank, scoreProjW, scoreNormW, outNormW, 1e-5)
	for h := range got {
		if math.Abs(float64(got[h])-1.0) > 1e-5 {
			t.Fatalf("nvb=0 aggregate dim %d = %v, want 1 (out_norm of the constant prefix)", h, got[h])
		}
	}
}

func TestAttnResBankFullPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected a panic when writing past the bank capacity")
		}
	}()
	bank := NewKimiK31AttnResBank(1, 2, 1)
	bank.Write([]float32{1, 2})
	bank.Write([]float32{3, 4}) // capacity is 1
}
