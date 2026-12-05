package model

import (
	"math"
	"testing"
)

func spBitExact(a, b [][]float32) (bool, float64) {
	exact := true
	mx := 0.0
	if len(a) != len(b) {
		return false, math.Inf(1)
	}
	for r := range a {
		if len(a[r]) != len(b[r]) {
			return false, math.Inf(1)
		}
		for i := range a[r] {
			if math.Float32bits(a[r][i]) != math.Float32bits(b[r][i]) {
				exact = false
			}
			if d := math.Abs(float64(a[r][i] - b[r][i])); d > mx {
				mx = d
			}
		}
	}
	return exact, mx
}

func TestSequenceParallelBandRoundTrip(t *testing.T) {
	const H, seq = 16, 7
	full := make([][]float32, seq)
	for t := range full {
		full[t] = tpRand(H, uint64(t)*13+1)
	}
	for _, p := range []int{1, 2, 3, 5, 7} {
		plan, err := NewTPPlan(seq, p)
		if err != nil {
			t.Fatalf("NewTPPlan(%d,%d): %v", seq, p, err)
		}
		bands := spSliceBands(full, plan)
		back, err := spGatherBands(bands, plan, H, LocalCollective{})
		if err != nil {
			t.Fatalf("spGatherBands(P=%d): %v", p, err)
		}
		if exact, mx := spBitExact(back, full); !exact {
			t.Fatalf("P=%d band round trip: max|Δ|=%.3e, want 0 (bit-exact)", p, mx)
		}
	}
}

func TestSequenceParallelMatchesNonSP(t *testing.T) {
	m := NewSynthetic(tpFwdBaseCfg())
	ids := []int{1, 2, 3, 4, 5, 6, 7, 8}
	ref, err := m.ForwardTP(ids, TPConfig{})
	if err != nil {
		t.Fatalf("ForwardTP(SP off): %v", err)
	}
	for _, p := range []int{1, 2, 3, 5} {
		got, err := m.ForwardTP(ids, TPConfig{SequenceRanks: p})
		if err != nil {
			t.Fatalf("ForwardTP(SequenceRanks=%d): %v", p, err)
		}
		if exact, mx := spBitExact(got.Logits, ref.Logits); !exact {
			t.Fatalf("P=%d logits: max|Δ|=%.3e, want 0 (bit-exact)", p, mx)
		}
		if exact, mx := spBitExact(got.Hidden, ref.Hidden); !exact {
			t.Fatalf("P=%d hidden snapshots: max|Δ|=%.3e, want 0 (bit-exact)", p, mx)
		}
	}
}

func TestSequenceParallelComposesWithShardedSublayers(t *testing.T) {
	m := NewSynthetic(tpFwdBaseCfg())
	ids := tpVocabIDs(m.Cfg.VocabSize)[:9] // 9 tokens (< V=40) crossing the vocab band seams
	cfg := func(sp int) TPConfig {
		return TPConfig{SequenceRanks: sp, AttnRanks: 2, FFNRanks: 2, VocabRanks: 2}
	}
	ref, err := m.ForwardTP(ids, cfg(0))
	if err != nil {
		t.Fatalf("ForwardTP(SP off, sharded sublayers): %v", err)
	}
	for _, p := range []int{2, 3} {
		got, err := m.ForwardTP(ids, cfg(p))
		if err != nil {
			t.Fatalf("ForwardTP(SequenceRanks=%d, sharded sublayers): %v", p, err)
		}
		if exact, mx := spBitExact(got.Logits, ref.Logits); !exact {
			t.Fatalf("P=%d logits: max|Δ|=%.3e, want 0 (bit-exact)", p, mx)
		}
		if exact, mx := spBitExact(got.Hidden, ref.Hidden); !exact {
			t.Fatalf("P=%d hidden snapshots: max|Δ|=%.3e, want 0 (bit-exact)", p, mx)
		}
	}
}

func TestSequenceParallelTopologyCoverage(t *testing.T) {
	ids := []int{1, 2, 3, 4, 5, 6, 7, 8}
	for _, topo := range []BlockTopology{PreNorm, PostNorm, SandwichNorm} {
		t.Run(topo.String(), func(t *testing.T) {
			cfg := tpFwdBaseCfg()
			cfg.BlockTopology = topo
			m := NewSynthetic(cfg)
			ref, err := m.ForwardTP(ids, TPConfig{})
			if err != nil {
				t.Fatalf("ForwardTP(SP off, %s): %v", topo, err)
			}
			for _, p := range []int{2, 3} {
				got, err := m.ForwardTP(ids, TPConfig{SequenceRanks: p})
				if err != nil {
					t.Fatalf("ForwardTP(SequenceRanks=%d, %s): %v", p, topo, err)
				}
				if exact, mx := spBitExact(got.Logits, ref.Logits); !exact {
					t.Fatalf("[%s] P=%d logits: max|Δ|=%.3e, want 0 (bit-exact)", topo, p, mx)
				}
				if exact, mx := spBitExact(got.Hidden, ref.Hidden); !exact {
					t.Fatalf("[%s] P=%d hidden snapshots: max|Δ|=%.3e, want 0 (bit-exact)", topo, p, mx)
				}
			}
		})
	}

	if err := spTopologySupported(ParallelResidual); err == nil {
		t.Fatal("ParallelResidual: want a named refusal from the SP gate, got nil")
	} else if !contains(err.Error(), "sequence-parallel") {
		t.Fatalf("SP gate refusal = %q, want it to name sequence-parallel", err.Error())
	}
}

func TestSequenceParallelFailClosed(t *testing.T) {
	ids := []int{1, 2, 3, 4}

	pr := tpFwdBaseCfg()
	pr.BlockTopology = ParallelResidual
	if _, err := (&Model{Cfg: pr}).ForwardTP(ids, TPConfig{SequenceRanks: 2}); err == nil {
		t.Fatal("armed SP on ParallelResidual: want a named refusal, got nil")
	} else if !contains(err.Error(), "ParallelResidual") {
		t.Fatalf("ParallelResidual refusal = %q, want it to name the topology", err.Error())
	}

	odd := tpFwdBaseCfg()
	odd.BlockTopology = BlockTopology(99)
	if _, err := NewSynthetic(odd).ForwardTP(ids, TPConfig{SequenceRanks: 2}); err == nil {
		t.Fatal("armed SP on an unknown topology: want a named refusal, got nil")
	} else if !contains(err.Error(), "sequence-parallel") {
		t.Fatalf("unknown-topology refusal = %q, want the named sequence-parallel refusal", err.Error())
	}
}
