package model

import (
	"errors"
	"math"
	"strings"
	"testing"
)

func v41NonFiniteTestScale(headDim int) float32 {
	return float32(1.0 / math.Sqrt(float64(headDim)))
}

func TestV41Layer36RealScheduleBranch(t *testing.T) {
	_, cfg := readDeepSeekV41Config(t)
	roles := v41AttentionRoles(cfg)

	plan, err := v41AttentionPlanFor(cfg, 36, roles)
	if err != nil {
		t.Fatalf("layer 36 plan: %v", err)
	}
	if plan.Ratio != 1 {
		t.Fatalf("layer 36 ratio = %d, want 1", plan.Ratio)
	}
	if plan.Role != V41AttentionRoleReader {
		t.Fatalf("layer 36 role = %v, want reader", plan.Role)
	}
	if plan.KVSourceLayer != 20 {
		t.Fatalf("layer 36 KV source = %d, want 20", plan.KVSourceLayer)
	}
	if !indexSourceAt(cfg.DeepSeekV41, 36) {
		t.Fatal("layer 36 must itself be an index source")
	}
	if srcRatio := v41CompressRatioAt(cfg, plan.KVSourceLayer); srcRatio != 1 {
		t.Fatalf("layer %d ratio = %d, want the published ratio-one source",
			plan.KVSourceLayer, srcRatio)
	}
	t.Log("layer 36 resolves ratio-one source/reader topology")
}

func TestV41AttentionCompressedNonFiniteGuard(t *testing.T) {
	const (
		heads   = 64
		headDim = 512
		ratio   = 1
		groups  = 8
		seq     = 1
	)
	scale := v41NonFiniteTestScale(headDim)
	overflowMag := float32(1e20)

	q := make([]float32, seq*heads*headDim)
	for i := range q {
		q[i] = overflowMag
	}
	values := make([][]float32, groups)
	for g := range values {
		values[g] = make([]float32, headDim)
		for d := range values[g] {
			values[g][d] = overflowMag
		}
	}
	sink := make([]float32, heads)
	for h := range sink {
		sink[h] = 0.1 * float32(h+1)
	}

	out, err := V41AttentionCompressedForward(q, values, V41AttentionSharedKVOptions{
		Layer: 36, Ratio: ratio, Groups: groups, HeadDim: headDim,
		Heads: heads, Softmax: scale, Sink: sink,
	})
	if err == nil {
		t.Fatalf("compressed forward returned %d outputs from overflowing finite inputs; want a typed refusal (RED-on-parent)", len(out))
	}
	if !errors.Is(err, ErrV41ForwardStage) {
		t.Fatalf("compressed forward error = %v, want errors.Is(err, ErrV41ForwardStage)", err)
	}
	msg := err.Error()
	for _, want := range []string{"compressed attention", "produced a non-finite value", "t=0", "h=", "layer=36", "value="} {
		if !strings.Contains(msg, want) {
			t.Fatalf("compressed refusal message %q does not name %q", msg, want)
		}
	}
	t.Logf("GREEN compressed refusal: %v", err)
}

func TestV41AttentionCompressedFiniteMatchesOracle(t *testing.T) {
	const (
		ratio  = 2
		groups = 3
		hd     = 4
		heads  = 2
		seq    = 6
	)
	rows := [][]float32{
		{0.5, -0.25, 0.75, 0.1},
		{-0.3, 0.4, -0.6, 0.2},
		{0.15, -0.5, 0.25, -0.35},
	}
	q := make([][]float32, seq)
	for pos := 0; pos < seq; pos++ {
		row := make([]float32, heads*hd)
		for i := range row {
			row[i] = float32(math.Sin(float64(pos*7+i))) * 0.5
		}
		q[pos] = row
	}
	sink := []float32{0.25, -0.1}
	scale := float32(0.125)

	got, err := V41AttentionCompressedForward(flatten(q), rows, V41AttentionSharedKVOptions{
		Layer: 0, Ratio: ratio, Groups: groups, HeadDim: hd, Heads: heads,
		TopK: 0, Softmax: scale, Sink: sink,
	})
	if err != nil {
		t.Fatalf("V41AttentionCompressedForward (finite): %v", err)
	}
	want := flatten(v41OracleCompressedForward(t, ratio, q, rows, sink, scale))
	if len(got) != len(want) {
		t.Fatalf("output length = %d, want %d", len(got), len(want))
	}
	for i := range got {
		if d := math.Abs(float64(got[i] - want[i])); d > 1e-5 {
			t.Fatalf("compressed out[%d] = %g, want %g (|delta| = %.3e)", i, got[i], want[i], d)
		}
	}
}
