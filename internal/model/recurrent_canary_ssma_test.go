package model

import (
	"math"
	"testing"
)

func witnessArgmax(logits []float32) int {
	best, bi := float32(math.Inf(-1)), 0
	for i, v := range logits {
		if v > best {
			best, bi = v, i
		}
	}
	return bi
}

func decodePositions(m *Model, ids []int) []int {
	out := m.Forward(ids)
	got := make([]int, len(ids))
	for p := range ids {
		got[p] = witnessArgmax(out.Logits[p])
	}
	return got
}

func witnessPrompt(n, vocab int) []int {
	ids := make([]int, n)
	x := uint32(0x9e3779b9)
	for i := range ids {
		x = x*1664525 + 1013904223
		ids[i] = int(x%uint32(vocab-2)) + 1
	}
	return ids
}

func mutateSSMAToIdentity(m *Model, cfg Config) {
	for l := 0; l < cfg.NumLayers; l++ {
		if !cfg.isLinearAttnLayer(l) {
			continue
		}
		aLog := m.tensor(layerName(l, "linear_attn.A_log"))
		for i, v := range aLog {
			aLog[i] = float32(-math.Exp(float64(v))) // stored decay = -exp(A_log); identity-mutation uses it AS A_log
		}
	}
}

func TestSSMAIdentityMutationRejectedByMediumLongBuckets(t *testing.T) {
	cfg := qwen35HybridTestCfg()
	floor := DefaultPromotionThresholds().MinArgmaxAgreement

	ref := NewSynthetic(cfg)
	corrected := NewSynthetic(cfg)
	mutated := NewSynthetic(cfg)
	mutateSSMAToIdentity(mutated, cfg)

	type bucket struct {
		kind   BucketKind
		n      int
		reject bool // must the mutation be rejected at this horizon?
	}
	buckets := []bucket{
		{BucketShort, 8, false},   // sanity floor — not required to catch the mutation
		{BucketMedium, 256, true}, // first meaningful recurrent horizon — must reject
		{BucketLong, 1300, true},  // long production horizon — must reject
	}

	for _, b := range buckets {
		ids := witnessPrompt(b.n, cfg.VocabSize)
		refIDs := decodePositions(ref, ids)
		corrIDs := decodePositions(corrected, ids)
		mutIDs := decodePositions(mutated, ids)

		if p := ArgmaxAgreement(corrIDs, refIDs); p < 1.0 {
			t.Fatalf("%s bucket: corrected inverse transform must pass (parity 1), got %.4f", b.kind, p)
		}

		pm := ArgmaxAgreement(mutIDs, refIDs)
		if b.reject {
			if pm >= floor {
				t.Fatalf("%s bucket (n=%d): identity ssm_a mutation NOT rejected — parity %.4f >= floor %.4f; the medium/long canary failed to catch the loader mutation",
					b.kind, b.n, pm, floor)
			}
		}
		t.Logf("%s bucket n=%d: corrected parity=1.0000 (pass), identity-mutation parity=%.4f (reject=%v, floor=%.4f)", b.kind, b.n, pm, b.reject, floor)
	}
}
