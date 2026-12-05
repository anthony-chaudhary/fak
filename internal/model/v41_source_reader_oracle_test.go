package model

import (
	"testing"
)

func v41SRBuildModel(t *testing.T, f v41SRFixture) *Model {
	t.Helper()
	m := v41ReducedModel(t)
	cfg := m.Cfg
	if cfg.HiddenSize != f.Hidden || cfg.HeadDim != f.Width {
		t.Fatalf("reduced geometry H=%d hd=%d, fixture H=%d width=%d",
			cfg.HiddenSize, cfg.HeadDim, f.Hidden, f.Width)
	}
	cfg.DeepSeekV41.CompressRatios = []int{f.Ratio}
	cfg.DeepSeekV41.IndexSourceLayerIDs = []int{0}
	cfg.IndexNHeads = 1
	cfg.IndexHeadDim = f.Width
	cfg.IndexTopK = f.SrcTopK
	m.Cfg = cfg

	type ts = synthTensor
	extra := []ts{
		{layerName(0, "attn.compressor.wkv.weight"), []int{f.Width, f.Hidden}},
		{layerName(0, "attn.compressor.wgate.weight"), []int{f.Width, f.Hidden}},
		{layerName(0, "attn.compressor.norm.weight"), []int{f.Width}},
		{layerName(0, "indexer.wq_b.weight"), []int{cfg.IndexNHeads * cfg.IndexHeadDim, cfg.QLoraRank}},
		{layerName(0, "indexer.wk.weight"), []int{cfg.IndexHeadDim, f.Width}},
		{layerName(0, "indexer.k_norm.weight"), []int{cfg.IndexHeadDim}},
		{layerName(0, "indexer.weights_proj.weight"), []int{cfg.IndexNHeads, f.Hidden}},
	}
	man, raw := synthBuildRaw(extra, func(name string, next func() float32) float32 {
		return 1.0
	})
	for k, v := range man {
		m.manifest[k] = v
	}
	for k, v := range raw {
		m.raw[k] = v
	}

	v41SRPut(t, m, layerName(0, "attn.compressor.wkv.weight"), f.WKV)
	v41SRPut(t, m, layerName(0, "attn.compressor.wgate.weight"), f.WGate)
	v41SRPut(t, m, layerName(0, "attn.compressor.norm.weight"), f.NormWeight)
	return m
}

func v41SRPut(t *testing.T, m *Model, name string, vals []float32) {
	t.Helper()
	dst := m.tensor(name)
	if len(dst) != len(vals) {
		t.Fatalf("tensor %q has %d elements, want %d", name, len(dst), len(vals))
	}
	copy(dst, vals)
}

func TestV41SourceReaderNumericOracle(t *testing.T) {
	f := v41SRFixtureValues()
	m := v41SRBuildModel(t, f)

	if f.Ratio != 2 {
		t.Fatalf("fixture ratio %d, want 2 for a single compression boundary", f.Ratio)
	}

	for _, seq := range []int{1, 2, 3} {
		seq := seq
		t.Run(v41SRSeqLabel(seq), func(t *testing.T) {
			v41SRCheckLength(t, m, f, seq)
		})
	}

	t.Run("negative control: a stale publication is detected", func(t *testing.T) {
		v41SRNegativeControlStalePublication(t, f)
	})
	t.Run("negative control: a wrong source layer is detected", func(t *testing.T) {
		v41SRNegativeControlWrongSourceLayer(t, f)
	})
}

func v41SRSeqLabel(seq int) string {
	switch seq {
	case 1:
		return "length 1 below one compression boundary"
	case 2:
		return "length 2 at the compression boundary"
	default:
		return "length 3 above the compression boundary"
	}
}

func v41SRCheckLength(t *testing.T, m *Model, f v41SRFixture, seq int) {
	t.Helper()

	inputs := f.Inputs[:seq]

	gotRows, err := m.v41CompressedRows(0, f.Ratio, inputs, inputs)
	if err != nil {
		t.Fatalf("production v41CompressedRows: %v", err)
	}
	wantRows := v41SRRefCompressedRows(f, seq)

	wantGroups := seq / f.Ratio
	if len(gotRows) != wantGroups {
		t.Fatalf("compressed-row count = %d, want %d for length %d (ratio %d)",
			len(gotRows), wantGroups, seq, f.Ratio)
	}
	if len(gotRows) != len(wantRows) {
		t.Fatalf("compressed-row count = %d, independent reference %d", len(gotRows), len(wantRows))
	}
	for g := range gotRows {
		if len(gotRows[g]) != f.Width {
			t.Fatalf("compressed row %d width %d, want %d", g, len(gotRows[g]), f.Width)
		}
		for d := range gotRows[g] {
			if !v41SRCloseF32(gotRows[g][d], wantRows[g][d], 1e-5) {
				t.Fatalf("compressed[%d][%d] = %v, independent reference %v (len %d)",
					g, d, gotRows[g][d], wantRows[g][d], seq)
			}
		}
	}

	if len(gotRows) == 0 {
		pub, err := NewV41IndexerPublication(0, f.SrcQ, nil, f.SrcWeights, 1, f.Width, 0, 0, 0, f.SrcTopK, f.SrcOffset)
		if err != nil {
			t.Fatalf("empty-stream source publication: %v", err)
		}
		if rows := pub.Rows(); len(rows) != 0 {
			t.Fatalf("empty-stream rows %v, want zero rows (length min(topK, 0))", rows)
		}
		return
	}

	flatKeys := v41SRFlattenRows(gotRows)

	srcPub, err := NewV41IndexerPublication(
		0, f.SrcQ, flatKeys, f.SrcWeights,
		1, f.Width, len(gotRows),
		0, 0, f.SrcTopK, f.SrcOffset)
	if err != nil {
		t.Fatalf("production source publication: %v", err)
	}
	refSrcScores := v41SRRefScores(f.SrcQ, flatKeys, f.SrcWeights, 1, f.Width, len(gotRows))
	wantSrcRows := v41SRRefSelectRows(refSrcScores, len(gotRows), f.SrcTopK, f.SrcOffset, nil)
	v41SRMustParity(t, "source selection", srcPub.Rows(), wantSrcRows)

	gotReader, err := srcPub.Reuse(
		f.ReaderQ, flatKeys, f.ReaderWeights,
		1, f.Width, len(gotRows), f.ReaderTopK, f.SrcOffset)
	if err != nil {
		t.Fatalf("production reader reuse: %v", err)
	}
	refReaderScores := v41SRRefScores(f.ReaderQ, flatKeys, f.ReaderWeights, 1, f.Width, len(gotRows))
	wantReader := v41SRRefSelectRows(refReaderScores, len(gotRows), f.ReaderTopK, f.SrcOffset, srcPub.Candidates())
	v41SRMustParity(t, "reader selection", gotReader, wantReader)

	if !v41SRSameInt32(wantSrcRows, wantReader) {
		if v41SRSameInt32(gotReader, srcPub.Rows()) {
			t.Fatalf("reader rows %v equal the source rows %v although the independent references differ; the reader step is not distinct",
				gotReader, srcPub.Rows())
		}
	}

	for _, id := range gotReader {
		if id == -1 {
			continue
		}
		if int(id) >= len(gotRows) {
			t.Fatalf("reader row %d is outside the compressed stream of length %d", id, len(gotRows))
		}
	}
}

func v41SRNegativeControlStalePublication(t *testing.T, f v41SRFixture) {
	t.Helper()
	seq := 4
	if len(f.Inputs) < seq {
		t.Fatalf("fixture carries %d inputs, need %d for the stale-publication control", len(f.Inputs), seq)
	}
	m := v41SRBuildModel(t, f)
	rows, err := m.v41CompressedRows(0, f.Ratio, f.Inputs[:seq], f.Inputs[:seq])
	if err != nil {
		t.Fatalf("production rows: %v", err)
	}
	flat := v41SRFlattenRows(rows)
	if len(rows) < 2 {
		t.Fatalf("stale-publication control needs >=2 compressed rows, got %d", len(rows))
	}

	stale, err := NewV41IndexerPublication(0, f.SrcQ, flat, f.SrcWeights, 1, f.Width, len(rows), 1, 1, f.SrcTopK, 0)
	if err != nil {
		t.Fatalf("source publication with candidate blocks: %v", err)
	}
	mask := stale.Candidates()
	if mask == nil {
		t.Fatal("source publication declared candidate blocks but published no mask")
	}

	moved := make([]float32, len(flat))
	copy(moved, flat)
	for i := range moved {
		moved[i] = moved[i]*0.5 + 0.125
	}
	gotStale, err := stale.Reuse(f.ReaderQ, moved, f.ReaderWeights, 1, f.Width, len(rows), f.ReaderTopK, f.SrcOffset)
	if err != nil {
		t.Fatalf("stale publication reuse: %v", err)
	}
	refScores := v41SRRefScores(f.ReaderQ, moved, f.ReaderWeights, 1, f.Width, len(rows))
	wantMasked := v41SRRefSelectRows(refScores, len(rows), f.ReaderTopK, f.SrcOffset, mask)
	v41SRMustParity(t, "stale-publication reader selection", gotStale, wantMasked)

	wantFree := v41SRRefSelectRows(refScores, len(rows), f.ReaderTopK, f.SrcOffset, nil)
	if v41SRSameInt32(wantMasked, wantFree) {
		t.Fatalf("stale publication mask %v did not constrain the reader; control is vacuous", mask)
	}
}

func v41SRNegativeControlWrongSourceLayer(t *testing.T, f v41SRFixture) {
	t.Helper()
	cfg := v41AttentionCompressedConfig(t)
	cfg.NumLayers = 2
	roles := v41AttentionRoles(cfg)
	srcPlan, err := v41AttentionPlanFor(cfg, 0, roles)
	if err != nil {
		t.Fatalf("source plan: %v", err)
	}
	if srcPlan.Role != V41AttentionRoleKVSource {
		t.Fatalf("layer 0 role = %v, want KV source", srcPlan.Role)
	}
	m := &Model{Cfg: cfg}
	const hd = 4
	pooled := [][]float32{{1, 2, 3, 4}, {5, 6, 7, 8}}
	latents := [][]float32{{0.1, 0.2, 0.3, 0.4}, {0.5, 0.6, 0.7, 0.8}}
	updates := m.v41AttentionSourceUpdates(srcPlan, pooled, latents)
	if len(updates) != len(pooled) {
		t.Fatalf("source published %d updates, want %d", len(updates), len(pooled))
	}
	st, err := NewV41AttentionState(hd, 8)
	if err != nil {
		t.Fatal(err)
	}
	if err := st.Prefill(pooled, updates); err != nil {
		t.Fatalf("source Prefill: %v", err)
	}
	if rows, ok := st.KVSourceRows(srcPlan.Layer); !ok || len(rows) != len(pooled) {
		t.Fatalf("KVSourceRows(%d) = (%v,%v), want %d rows", srcPlan.Layer, rows, ok, len(pooled))
	}
	if _, ok := st.KVSourceRows(srcPlan.Layer + 7); ok {
		t.Fatal("KVSourceRows(+7) reported a source never published; the layer identity is not load-bearing")
	}
}
