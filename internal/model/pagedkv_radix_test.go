package model_test

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/radixkv"
)

func radixCmpCfg() model.Config {
	return model.Config{
		HiddenSize:       32,
		NumLayers:        2,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		IntermediateSize: 64,
		VocabSize:        1024,
		RMSNormEps:       1e-5,
		RopeTheta:        10000,
		EOSTokenID:       63,
	}
}

func idSeq(base, n int) []int {
	r := make([]int, n)
	for i := range r {
		r[i] = base + i
	}
	return r
}

func pagedRow(cfg model.Config, key int) (k, v [][]float32) {
	stride := cfg.NumKVHeads * cfg.HeadDim
	k = make([][]float32, cfg.NumLayers)
	v = make([][]float32, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		k[l] = make([]float32, stride)
		v[l] = make([]float32, stride)
		for d := 0; d < stride; d++ {
			val := float32(key*1000 + l*10 + d)
			k[l][d] = val
			v[l][d] = -val
		}
	}
	return k, v
}

func appendKeys(cfg model.Config, s *model.PagedKV, keyBase, n int) {
	for j := 0; j < n; j++ {
		k, v := pagedRow(cfg, keyBase+j)
		s.Append(k, v)
	}
}

func TestPagedKVHitRateAndMemoryVsRadixAttention(t *testing.T) {
	const (
		blockTokens = 16
		S           = 128 // shared preamble, block-aligned (8 blocks)
		U           = 80  // distinct suffix per request, block-aligned (5 blocks)
		K           = 6   // requests sharing the preamble
	)
	cfg := radixCmpCfg()
	preamble := idSeq(1, S)
	suffix := func(i int) []int { return idSeq(200+i*100, U) } // distinct first token per request
	req := func(i int) []int { return append(append([]int(nil), preamble...), suffix(i)...) }

	m := model.NewSynthetic(cfg)
	tree := radixkv.New(0) // unbounded: measure the matching algorithm's pure hit rate
	radixMatched, totalTokens := 0, 0
	for i := 0; i < K; i++ {
		r := req(i)
		b, matched := tree.Lookup(r)
		var s *model.Session
		if kv := b.KV(); kv != nil {
			s = m.SessionFromPrefix(kv) // reuse the matched prefix (a clone — node cache is untouched)
		} else {
			s = m.NewSession()
		}
		s.PrefillNoLogits(r[matched:]) // prefill ONLY the unmatched suffix
		tree.Done(tree.Insert(b, r[matched:], s.Cache))
		radixMatched += matched
		totalTokens += len(r)
	}
	if want := (K - 1) * S; radixMatched != want {
		t.Fatalf("radix matched %d tokens, want %d ((K-1)*S full-preamble reuse)", radixMatched, want)
	}
	radixResident := tree.Stats().PrefixTokens
	if want := S + K*(S+U); radixResident != want {
		t.Fatalf("radix PrefixTokens=%d, want %d (preamble + K full-prefix leaves)", radixResident, want)
	}

	pool := model.NewPagedKVPool(cfg, blockTokens)
	pre := pool.NewSequence() // the shared cached preamble (radix's preamble NODE analogue)
	appendKeys(cfg, pre, 0, S)
	if got, want := pool.PhysicalBlocks(), S/blockTokens; got != want {
		t.Fatalf("preamble PhysicalBlocks=%d, want %d", got, want)
	}

	pagedReused := 0
	for i := 0; i < K; i++ {
		before := pool.PhysicalBlocks()
		f := pre.Fork() // share every preamble block by refcount — zero byte copies
		if got := pool.PhysicalBlocks(); got != before {
			t.Fatalf("req %d: Fork copied bytes (PhysicalBlocks %d -> %d, want unchanged)", i, before, got)
		}
		if i > 0 {
			pagedReused += S
		}
		appendKeys(cfg, f, 100000*(i+1), U)
		if got, want := pool.PhysicalBlocks()-before, (U+blockTokens-1)/blockTokens; got != want {
			t.Fatalf("req %d: suffix added %d blocks, want %d (demand-paged, no COW copy)", i, got, want)
		}
		for l := 0; l < cfg.NumLayers; l++ {
			pk, fk := pre.GatherK(l), f.GatherK(l)
			for x := 0; x < len(pk); x++ {
				if fk[x] != pk[x] {
					t.Fatalf("req %d layer %d: forked preamble diverged at %d (%v != %v)", i, l, x, fk[x], pk[x])
				}
			}
		}
	}

	if pagedReused != radixMatched {
		t.Fatalf("paged reuse %d != radix matched %d (hit rate must be ≥ RadixAttention)", pagedReused, radixMatched)
	}

	pagedResident := pool.PhysicalBlocks() * pool.BlockTokens()
	if want := S/blockTokens + K*((U+blockTokens-1)/blockTokens); pool.PhysicalBlocks() != want {
		t.Fatalf("paged PhysicalBlocks=%d, want %d", pool.PhysicalBlocks(), want)
	}
	if pagedResident >= radixResident {
		t.Fatalf("no memory win: paged resident %d not < radix resident %d", pagedResident, radixResident)
	}

	uniqueTokens := S + K*U
	overhead := float64(pagedResident-uniqueTokens) / float64(uniqueTokens)
	if overhead > 0.20 {
		t.Fatalf("paged memory overhead %.4f exceeds the 0.20 bar", overhead)
	}

	t.Logf("shared-preamble fan-out K=%d S=%d U=%d: hit rate %.3f (reused %d/%d) identical paged vs radix; "+
		"resident KV paged=%d radix=%d (%.2fx less); paged overhead %.4f",
		K, S, U, float64(radixMatched)/float64(totalTokens), radixMatched, totalTokens,
		pagedResident, radixResident, float64(radixResident)/float64(pagedResident), overhead)
}
