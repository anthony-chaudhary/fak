package train

import (
	"math"
	"path/filepath"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1s
func TestLoRABackwardFiniteDifferenceParity(t *testing.T) {
	l := NewLoRALayer("layers.0.q_proj", 3, 4, 2, 4.0, 11)
	for i := range l.B {
		l.B[i] = float32(i+1) * 0.1
	}
	x := []float32{0.5, -0.3, 0.2, -0.1, 0.4, 0.6}
	dy := []float32{0.2, -0.4, 0.1, 0.3, -0.2, 0.5, 0.1, -0.3}

	l.ZeroGrad()
	_ = l.Backward(x, dy, 2)

	const eps = 1e-3
	dotLoss := func() float64 {
		y := l.Forward(x, 2)
		var s float64
		for i := range y {
			s += float64(y[i] * dy[i])
		}
		return s
	}

	for i := range l.A {
		orig := l.A[i]
		l.A[i] = orig + eps
		plus := dotLoss()
		l.A[i] = orig - eps
		minus := dotLoss()
		l.A[i] = orig
		num := (plus - minus) / (2 * eps)
		if math.Abs(num-float64(l.GradA[i])) > 1e-2 {
			t.Fatalf("GradA[%d] = %v, finite-diff = %v", i, l.GradA[i], num)
		}
	}
	for i := range l.B {
		orig := l.B[i]
		l.B[i] = orig + eps
		plus := dotLoss()
		l.B[i] = orig - eps
		minus := dotLoss()
		l.B[i] = orig
		num := (plus - minus) / (2 * eps)
		if math.Abs(num-float64(l.GradB[i])) > 1e-2 {
			t.Fatalf("GradB[%d] = %v, finite-diff = %v", i, l.GradB[i], num)
		}
	}
}

// fak-test:runtime fast est=1s
func TestSaveLoRAAdapterSafetensorsRoundTrip(t *testing.T) {
	dir := t.TempDir()
	l := NewLoRALayer("model.layers.0.self_attn.v_proj", 4, 6, 2, 4.0, 3)
	if err := SaveLoRAAdapter(dir, AdapterConfig{Rank: 2, Alpha: 4, TargetModules: []string{"v_proj"}}, l.Tensors()); err != nil {
		t.Fatal(err)
	}
	entries, err := ReadSafetensorsHeader(filepath.Join(dir, "adapter_model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 2 {
		t.Fatalf("got %d tensors, want 2", len(entries))
	}
	if got := entries["model.layers.0.self_attn.v_proj.lora_A.weight"].Shape; len(got) != 2 || got[0] != 2 || got[1] != 4 {
		t.Fatalf("unexpected lora_A shape: %v", got)
	}
}

// fak-test:runtime fast est=1s
func TestPackJSONLAndSelfTest(t *testing.T) {
	raw := "{\"prompt\":\"hi\",\"response\":\"ok\"}\n{\"steps\":[{\"role\":\"user\",\"content\":\"a\"},{\"role\":\"agent\",\"content\":\"b\"}]}\n"
	const seqLen = 8
	packed, err := PackJSONL(strings.NewReader(raw), seqLen, ByteTokenize)
	if err != nil {
		t.Fatal(err)
	}
	if len(packed) != 1 || len(packed[0].InputIDs) != seqLen || packed[0].Labels[0] != -100 {
		t.Fatalf("unexpected packed output: %+v", packed)
	}
	res, err := SelfTest()
	if err != nil {
		t.Fatalf("SelfTest failed: %v", err)
	}
	if !res.OK || res.FinalLoss >= res.InitialLoss {
		t.Fatalf("expected loss reduction, got %+v", res)
	}
}
