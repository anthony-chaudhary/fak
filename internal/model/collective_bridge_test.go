package model

import (
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

func bridgeRandVec(rng *rand.Rand, n int) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = rng.Float32()*2 - 1
	}
	return v
}

func mustBackendColl(t *testing.T) *BackendCollective {
	t.Helper()
	bc, err := NewBackendCollective(compute.Default())
	if err != nil {
		t.Fatalf("NewBackendCollective(cpu-ref): %v", err)
	}
	return bc
}

func TestBackendCollectiveMatchesLocal(t *testing.T) {
	bc := mustBackendColl(t)
	var local LocalCollective
	rng := rand.New(rand.NewSource(485))

	for _, ranks := range []int{1, 2, 3, 5} {
		const n = 17
		parts := make([][]float32, ranks)
		for r := range parts {
			parts[r] = bridgeRandVec(rng, n)
		}
		wantR, err := local.AllReduceSum(parts)
		if err != nil {
			t.Fatalf("local AllReduceSum ranks=%d: %v", ranks, err)
		}
		gotR, err := bc.AllReduceSum(parts)
		if err != nil {
			t.Fatalf("bridge AllReduceSum ranks=%d: %v", ranks, err)
		}
		if len(gotR) != len(wantR) {
			t.Fatalf("AllReduceSum ranks=%d len = %d, want %d", ranks, len(gotR), len(wantR))
		}
		for i := range wantR {
			if gotR[i] != wantR[i] {
				t.Fatalf("AllReduceSum ranks=%d [%d] = %v, want %v (not bit-exact vs LocalCollective)", ranks, i, gotR[i], wantR[i])
			}
		}

		dim := 6 * ranks // > ranks so NewTPPlan is valid; uneven only when ranks ∤ dim, but covers both
		plan, err := NewTPPlan(dim, ranks)
		if err != nil {
			t.Fatalf("NewTPPlan(%d,%d): %v", dim, ranks, err)
		}
		gparts := make([][]float32, ranks)
		for r, s := range plan.Shards {
			gparts[r] = bridgeRandVec(rng, s.Width())
		}
		wantG, err := local.AllGather(gparts, plan)
		if err != nil {
			t.Fatalf("local AllGather ranks=%d: %v", ranks, err)
		}
		gotG, err := bc.AllGather(gparts, plan)
		if err != nil {
			t.Fatalf("bridge AllGather ranks=%d: %v", ranks, err)
		}
		if len(gotG) != len(wantG) {
			t.Fatalf("AllGather ranks=%d len = %d, want %d", ranks, len(gotG), len(wantG))
		}
		for i := range wantG {
			if gotG[i] != wantG[i] {
				t.Fatalf("AllGather ranks=%d [%d] = %v, want %v (not bit-exact vs LocalCollective)", ranks, i, gotG[i], wantG[i])
			}
		}
	}
}

func TestForwardTPViaBackendCollective(t *testing.T) {
	m := NewSynthetic(tpFwdBaseCfg())
	ids := []int{1, 2, 3, 4, 5, 6}
	bc := mustBackendColl(t)
	combos := []struct{ attn, ffn int }{{1, 1}, {2, 2}, {4, 4}, {2, 8}, {4, 3}}
	for _, c := range combos {
		ref, err := m.ForwardTP(ids, TPConfig{AttnRanks: c.attn, FFNRanks: c.ffn, Coll: LocalCollective{}})
		if err != nil {
			t.Fatalf("ForwardTP via Local (a=%d f=%d): %v", c.attn, c.ffn, err)
		}
		got, err := m.ForwardTP(ids, TPConfig{AttnRanks: c.attn, FFNRanks: c.ffn, Coll: bc})
		if err != nil {
			t.Fatalf("ForwardTP via bridge (a=%d f=%d): %v", c.attn, c.ffn, err)
		}
		exact, mx := bitExactRows(got.Logits, ref.Logits)
		if !exact {
			t.Fatalf("ForwardTP via BackendCollective != via LocalCollective (a=%d f=%d): max|Δ|=%.3e, want bit-exact 0", c.attn, c.ffn, mx)
		}
	}
}

func TestNewBackendCollectiveFailsClosed(t *testing.T) {
	if _, err := NewBackendCollective(nil); err == nil {
		t.Fatalf("NewBackendCollective(nil) should fail closed")
	}
	if _, err := NewBackendCollective(compute.Default()); err != nil {
		t.Fatalf("NewBackendCollective(cpu-ref) should succeed: %v", err)
	}
}

func TestBackendCollectiveFailsClosedLikeLocal(t *testing.T) {
	bc := mustBackendColl(t)
	var local LocalCollective

	if _, e := local.AllReduceSum(nil); e == nil {
		t.Fatal("local AllReduceSum(nil) should error")
	}
	if _, e := bc.AllReduceSum(nil); e == nil {
		t.Fatal("bridge AllReduceSum(nil) should error")
	}

	rag := [][]float32{{1, 2, 3}, {4, 5}}
	if _, e := local.AllReduceSum(rag); e == nil {
		t.Fatal("local AllReduceSum(ragged) should error")
	}
	if _, e := bc.AllReduceSum(rag); e == nil {
		t.Fatal("bridge AllReduceSum(ragged) should error")
	}

	plan, err := NewTPPlan(4, 2) // shards width 2,2
	if err != nil {
		t.Fatalf("NewTPPlan: %v", err)
	}
	bad := [][]float32{{1, 2}, {3}} // rank 1 width 1 != 2
	if _, e := local.AllGather(bad, plan); e == nil {
		t.Fatal("local AllGather(bad width) should error")
	}
	if _, e := bc.AllGather(bad, plan); e == nil {
		t.Fatal("bridge AllGather(bad width) should error")
	}
}
