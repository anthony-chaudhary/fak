package model

import (
	"math/rand"
	"testing"
)

func perRowBaseline(rows, width int, panel []float32) kvPackedRow {
	var p kvPackedRow
	p.width = width
	for t := 0; t < rows; t++ {
		p.appendRow(panel[t*width : (t+1)*width])
	}
	return p
}

func BenchmarkDeferredPrefillQuantizationBulk(b *testing.B) {
	const rows, width = 512, 128
	rng := rand.New(rand.NewSource(12274))
	panel := make([]float32, rows*width)
	for i := range panel {
		panel[i] = float32(rng.NormFloat64())
	}
	b.Run("bulk", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			var p kvPackedRow
			p.appendRowsBulk(panel, rows, width)
		}
	})
	b.Run("per-row", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			p := perRowBaseline(rows, width, panel)
			_ = p
		}
	})
}

func TestDeferredPrefillQuantizationBulkMatchesPerRow(t *testing.T) {
	const rows, width = 6, 32 // width == KVQuantQ8_0BlockSize
	rng := rand.New(rand.NewSource(12274))
	panel := make([]float32, rows*width)
	for i := range panel {
		panel[i] = float32(rng.NormFloat64())
	}

	baseline := perRowBaseline(rows, width, panel)

	var bulk kvPackedRow
	bulk.appendRowsBulk(panel, rows, width)

	if bulk.len() != baseline.len() || bulk.len() != rows {
		t.Fatalf("bulk rows = %d, baseline rows = %d, want %d", bulk.len(), baseline.len(), rows)
	}
	if len(bulk.codes) != len(baseline.codes) {
		t.Fatalf("bulk codes = %d, baseline codes = %d", len(bulk.codes), len(baseline.codes))
	}
	for i := range baseline.codes {
		if bulk.codes[i] != baseline.codes[i] {
			t.Fatalf("code[%d] = %d, baseline = %d (deferred bulk drifted from per-row)", i, bulk.codes[i], baseline.codes[i])
		}
	}
	if len(bulk.scales) != len(baseline.scales) {
		t.Fatalf("bulk scales = %d, baseline scales = %d", len(bulk.scales), len(baseline.scales))
	}
	for i := range baseline.scales {
		if bulk.scales[i] != baseline.scales[i] {
			t.Fatalf("scale[%d] = %v, baseline = %v (deferred bulk drifted from per-row)", i, bulk.scales[i], baseline.scales[i])
		}
	}
}

func TestDeferredPrefillQuantizationMultiRowWidths(t *testing.T) {
	for _, width := range []int{32, 64, 128, 256} {
		const rows = 5
		rng := rand.New(rand.NewSource(int64(width)))
		panel := make([]float32, rows*width)
		for i := range panel {
			panel[i] = float32(rng.NormFloat64())
		}
		baseline := perRowBaseline(rows, width, panel)
		var bulk kvPackedRow
		bulk.appendRowsBulk(panel, rows, width)
		if bulk.len() != rows {
			t.Fatalf("width %d: bulk rows = %d, want %d", width, bulk.len(), rows)
		}
		if len(bulk.codes) != len(baseline.codes) || len(bulk.scales) != len(baseline.scales) {
			t.Fatalf("width %d: bulk (%d codes, %d scales) != baseline (%d codes, %d scales)",
				width, len(bulk.codes), len(bulk.scales), len(baseline.codes), len(baseline.scales))
		}
		for i := range baseline.codes {
			if bulk.codes[i] != baseline.codes[i] {
				t.Fatalf("width %d: deferred bulk code differs from per-row at element %d", width, i)
			}
		}
		for i := range baseline.scales {
			if bulk.scales[i] != baseline.scales[i] {
				t.Fatalf("width %d: deferred bulk scale differs from per-row at element %d", width, i)
			}
		}
	}
}

func TestDeferredPrefillQuantizationPrefillIsStable(t *testing.T) {
	cfg := q8TestConfig()
	cfg.VocabSize = 64
	cfg.RMSNormEps = 1e-5
	cfg.EOSTokenID = -1
	cfg.TieWordEmbeddings = true

	const B, P = 2, 4
	V := cfg.VocabSize
	prompts := make([][]int, B)
	for b := 0; b < B; b++ {
		p := make([]int, P)
		for i := range p {
			p[i] = (b*17 + i*5 + 3) % V
		}
		prompts[b] = p
	}

	run := func() [][]float32 {
		m := NewSynthetic(cfg)
		m.Quantize()
		bs := m.NewBatchSession(B)
		bs.SetQuant(true)
		for b := 0; b < B; b++ {
			bs.Seqs[b].Cache = NewKVCacheWithPrecision(cfg, KVPrecisionQ8_0)
		}
		logits := bs.PrefillEach(prompts)
		for b := 0; b < B; b++ {
			c := bs.Seqs[b].Cache
			if !c.quantized() {
				t.Fatalf("lane %d: cache must stay quantized through deferred prefill", b)
			}
			for l := 0; l < cfg.NumLayers; l++ {
				if got := c.kvLen(l); got != P {
					t.Fatalf("lane %d layer %d: q8 kvLen = %d, want %d", b, l, got, P)
				}
			}
			if c.K[layerProbe(cfg)] != nil || c.V[layerProbe(cfg)] != nil {
				t.Fatalf("lane %d: deferred q8 path must leave f32 K/V nil", b)
			}
		}
		return logits
	}

	first := run()
	second := run()
	if len(first) != B || len(second) != B {
		t.Fatalf("PrefillEach returned %d/%d rows, want %d", len(first), len(second), B)
	}
	for b := 0; b < B; b++ {
		if len(first[b]) != V {
			t.Fatalf("row %d width = %d, want vocab %d", b, len(first[b]), V)
		}
		for i := range first[b] {
			if first[b][i] != second[b][i] {
				t.Fatalf("row %d logit %d: run1 %v != run2 %v (deferred prefill not deterministic)", b, i, first[b][i], second[b][i])
			}
		}
	}
}
