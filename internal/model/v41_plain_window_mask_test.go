package model

import (
	"math"
	"testing"
)

func TestV41PlainWindowMask(t *testing.T) {
	oracle := func(q, w int) []int32 {
		if q < 0 {
			return nil
		}
		lo := 0
		if w > 0 {
			lo = q - w + 1
			if lo < 0 {
				lo = 0
			}
		}
		var out []int32
		for i := lo; i <= q; i++ {
			out = append(out, int32(i))
		}
		return out
	}

	for _, tc := range []struct {
		name string
		w    int
	}{
		{"global_-1", -1},
		{"wider_than_prefix", 4096},
		{"window_128", 128},
		{"window_1", 1},
		{"zero_treated_global", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, q := range []int{0, 1, 127, 128, 129} {
				want := oracle(q, tc.w)
				got := v41PlainWindowKeys(q, tc.w)
				if len(got) != len(want) {
					t.Fatalf("q=%d w=%d: row count %d, want %d (got %v want %v)",
						q, tc.w, len(got), len(want), got, want)
				}
				for i := range want {
					if got[i] != want[i] {
						t.Fatalf("q=%d w=%d: row[%d]=%d, want %d (got %v want %v)",
							q, tc.w, i, got[i], want[i], got, want)
					}
				}
				idx := v41PlainWindowIndexList(got)
				if len(idx) != len(want)+1 {
					t.Fatalf("q=%d w=%d: idx len %d, want %d", q, tc.w, len(idx), len(want)+1)
				}
				for i := range want {
					if idx[i] != int32(i) {
						t.Fatalf("q=%d w=%d: idx[%d]=%d, want %d", q, tc.w, i, idx[i], i)
					}
				}
				if idx[len(want)] != -1 {
					t.Fatalf("q=%d w=%d: trailing slot = %d, want -1", q, tc.w, idx[len(want)])
				}
			}
		})
	}
}

func TestV41PlainWindowMaskSinkOutput(t *testing.T) {
	const (
		nH   = 2
		hd   = 4
		rows = 6
	)
	q := make([]float32, nH*hd)
	for i := range q {
		q[i] = float32((i*7)%11) - 5
	}
	kv := make([]float32, rows*hd)
	for i := range kv {
		kv[i] = float32((i*13)%17) - 8
	}
	scale := float32(1.0 / math.Sqrt(float64(hd)))

	oracle := func(visible []int32) []float32 {
		out := make([]float32, nH*hd)
		for h := 0; h < nH; h++ {
			qv := q[h*hd : (h+1)*hd]
			scores := make([]float32, len(visible))
			maxS := float32(math.Inf(-1))
			for i, r := range visible {
				row := kv[int(r)*hd : int(r+1)*hd]
				var s float32
				for d := 0; d < hd; d++ {
					s += qv[d] * row[d]
				}
				s *= scale
				scores[i] = s
				if s > maxS {
					maxS = s
				}
			}
			var denom float32
			for _, s := range scores {
				denom += float32(math.Exp(float64(s - maxS)))
			}
			if denom == 0 {
				continue
			}
			for i, r := range visible {
				w := float32(math.Exp(float64(scores[i]-maxS))) / denom
				row := kv[int(r)*hd : int(r+1)*hd]
				for d := 0; d < hd; d++ {
					out[h*hd+d] += w * row[d]
				}
			}
		}
		return out
	}

	full := make([]int32, rows)
	for i := range full {
		full[i] = int32(i)
	}
	fullOracle := oracle(full)

	gotKeys := v41PlainWindowKeys(rows-1, -1)
	if len(gotKeys) != rows {
		t.Fatalf("global window selected %d rows, want %d", len(gotKeys), rows)
	}
	flatKV := make([]float32, 0, rows*hd)
	for _, k := range gotKeys {
		flatKV = append(flatKV, kv[k*hd:(k+1)*hd]...)
	}
	idx := v41PlainWindowIndexList(gotKeys)
	got, err := V41SparseAttentionSink(q, flatKV, nil, idx, V41SparseAttentionSinkOptions{
		B: 1, M: 1, Heads: nH, HeadDim: hd, TopK: len(gotKeys) + 1, N: len(gotKeys), Softmax: scale,
	})
	if err != nil {
		t.Fatalf("global sink: %v", err)
	}
	for i := range fullOracle {
		if math.Abs(float64(got[i]-fullOracle[i])) > 1e-5 {
			t.Fatalf("global row %d: sink=%v oracle=%v (window global changed the arithmetic)",
				i, got[i], fullOracle[i])
		}
	}

	const w = 3
	qpos := rows - 1
	vis := v41PlainWindowKeys(qpos, w)
	wantVis := []int32{3, 4, 5}
	if len(vis) != len(wantVis) {
		t.Fatalf("w=%d q=%d: selected %v, want %v", w, qpos, vis, wantVis)
	}
	for i := range wantVis {
		if vis[i] != wantVis[i] {
			t.Fatalf("w=%d q=%d: row[%d]=%d, want %d", w, qpos, i, vis[i], wantVis[i])
		}
	}
	flatKV2 := make([]float32, 0, len(vis)*hd)
	for _, k := range vis {
		flatKV2 = append(flatKV2, kv[k*hd:(k+1)*hd]...)
	}
	idx2 := v41PlainWindowIndexList(vis)
	got2, err := V41SparseAttentionSink(q, flatKV2, nil, idx2, V41SparseAttentionSinkOptions{
		B: 1, M: 1, Heads: nH, HeadDim: hd, TopK: len(vis) + 1, N: len(vis), Softmax: scale,
	})
	if err != nil {
		t.Fatalf("window sink: %v", err)
	}
	want2 := oracle(wantVis)
	for i := range want2 {
		if math.Abs(float64(got2[i]-want2[i])) > 1e-5 {
			t.Fatalf("w=%d row %d: sink=%v oracle=%v", w, i, got2[i], want2[i])
		}
	}
}

func TestV41PlainWindowMaskEmptyAndRefused(t *testing.T) {
	if got := v41PlainWindowKeys(-1, 128); got != nil {
		t.Fatalf("q=-1: rows=%v, want nil", got)
	}
	idx := v41PlainWindowIndexList(nil)
	if len(idx) != 1 || idx[0] != -1 {
		t.Fatalf("empty key list -> idx %v, want [-1]", idx)
	}
}

func TestV41PlainWindowMaskProductionPath(t *testing.T) {
	ids := []int{1, 3, 5, 7}

	global := v41ReducedModel(t)
	global.Cfg.Window = []int{-1}
	globalAct := global.Forward(ids)
	if globalAct == nil || len(globalAct.Logits) != len(ids) {
		t.Fatalf("global Forward returned %d positions, want %d", len(globalAct.Logits), len(ids))
	}

	narrow := v41ReducedModel(t)
	narrow.Cfg.Window = []int{1}
	narrowAct := narrow.Forward(ids)
	if narrowAct == nil || len(narrowAct.Logits) != len(ids) {
		t.Fatalf("narrow-window Forward returned %d positions, want %d", len(narrowAct.Logits), len(ids))
	}
	changed := false
	for p := range ids {
		for i := range narrowAct.Logits[p] {
			v := narrowAct.Logits[p][i]
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("pos %d dim %d: narrow-window logit non-finite %v", p, i, v)
			}
			if math.Float32bits(v) != math.Float32bits(globalAct.Logits[p][i]) {
				changed = true
			}
		}
	}
	if !changed {
		t.Fatal("window=1 produced identical logits to full causal: the configured window is not reaching the production attention path")
	}
}
