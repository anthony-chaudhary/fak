package metalgemm

import (
	"math"
	"testing"
)

func refBlockFWHT(x []float32, blockSize int) []float32 {
	out := append([]float32(nil), x...)
	scale := float32(1.0 / math.Sqrt(float64(blockSize)))
	for b := 0; b < len(out)/blockSize; b++ {
		chunk := out[b*blockSize : (b+1)*blockSize]
		for span := 1; span < blockSize; span *= 2 {
			for pos := 0; pos < blockSize; pos += span * 2 {
				for j := pos; j < pos+span; j++ {
					u := chunk[j]
					v := chunk[j+span]
					chunk[j] = u + v
					chunk[j+span] = u - v
				}
			}
		}
		for i := range chunk {
			chunk[i] *= scale
		}
	}
	return out
}

func TestB22ProducerFusedSwiGLUAndSigmoidGateParity(t *testing.T) {
	rows, width, blockSize := 2, 8, 4
	primary := []float32{
		0.5, -1.0, 1.5, 0.25, -0.5, 0.75, 1.25, -0.25,
		-1.2, 0.4, 0.8, -0.6, 1.1, -0.3, 0.9, 0.2,
	}
	secondary := []float32{
		1.0, 2.0, -0.5, 0.5, 1.5, -1.0, 0.25, 0.75,
		0.3, -0.7, 1.2, 0.4, -0.8, 1.1, 0.6, -0.9,
	}
	signs := []float32{1, -1, 1, 1, -1, 1, -1, 1}

	for _, kind := range []ProducerPrologueKind{ProducerPrologueSwiGLU, ProducerPrologueSigmoidGate} {
		out, receipt, err := ProducerFusedFWHT(ProducerFusedFWHTConfig{
			Rows:       rows,
			Width:      width,
			BlockSize:  blockSize,
			Prologue:   kind,
			StoreDtype: BoundaryStoreF32,
		}, primary, secondary, nil, signs)
		if err != nil {
			t.Fatalf("%s failed: %v", kind, err)
		}
		if receipt.SavedLaunches != 1 || receipt.NumBlocks != 2 {
			t.Fatalf("%s unexpected receipt: %+v", kind, receipt)
		}

		for r := 0; r < rows; r++ {
			base := r * width
			pre := make([]float32, width)
			for i := 0; i < width; i++ {
				p := primary[base+i]
				s := secondary[base+i]
				if kind == ProducerPrologueSwiGLU {
					pre[i] = p * sigmoidF32(p) * s * signs[i]
				} else {
					pre[i] = p * sigmoidF32(s) * signs[i]
				}
			}
			want := refBlockFWHT(pre, blockSize)
			for i := 0; i < width; i++ {
				if diff := math.Abs(float64(out.F32[base+i] - want[i])); diff > 1e-6 {
					t.Fatalf("%s row %d idx %d: got %v want %v", kind, r, i, out.F32[base+i], want[i])
				}
			}
		}
	}
}

func TestB22ProducerFusedGDNGatedNormParityAndF16Store(t *testing.T) {
	rows, width, blockSize := 1, 8, 4
	eps := float32(1e-6)
	x := []float32{1.0, -0.5, 0.25, 1.5, -1.0, 0.75, 0.5, -0.25}
	gate := []float32{0.5, 1.0, -0.5, 0.25, -1.0, 1.5, 0.0, 0.75}
	weight := []float32{1.1, 0.9, 1.2, 0.8, 1.0, 1.3, 0.7, 1.05}
	signs := []float32{1, -1, 1, -1, 1, 1, -1, -1}

	out, receipt, err := ProducerFusedFWHT(ProducerFusedFWHTConfig{
		Rows:       rows,
		Width:      width,
		BlockSize:  blockSize,
		Eps:        eps,
		Prologue:   ProducerPrologueGDNGated,
		StoreDtype: BoundaryStoreF16,
	}, x, gate, weight, signs)
	if err != nil {
		t.Fatalf("GDN gated norm failed: %v", err)
	}
	if len(out.F16) != width || receipt.StoreDtype != BoundaryStoreF16 {
		t.Fatalf("expected F16 output of len %d, got len=%d dtype=%q", width, len(out.F16), receipt.StoreDtype)
	}

	var sumSq float64
	for _, v := range x {
		sumSq += float64(v) * float64(v)
	}
	invRMS := float32(1.0 / math.Sqrt(sumSq/float64(width)+float64(eps)))
	pre := make([]float32, width)
	for i := 0; i < width; i++ {
		pre[i] = (x[i] * invRMS * weight[i]) * (gate[i] * sigmoidF32(gate[i])) * signs[i]
	}
	want := refBlockFWHT(pre, blockSize)
	for i := 0; i < width; i++ {
		got := f16BitsToFloat32(out.F16[i])
		if diff := math.Abs(float64(got - want[i])); diff > 2e-3 {
			t.Fatalf("idx %d: got %v want %v (diff=%v)", i, got, want[i], diff)
		}
	}
}

func TestB22ProducerFusedFWHTRejectsInvalidConfig(t *testing.T) {
	_, _, err := ProducerFusedFWHT(ProducerFusedFWHTConfig{
		Rows:       1,
		Width:      6,
		BlockSize:  4,
		Prologue:   ProducerPrologueSwiGLU,
		StoreDtype: BoundaryStoreF32,
	}, make([]float32, 6), make([]float32, 6), nil, make([]float32, 6))
	if err == nil {
		t.Fatal("expected error for width not divisible by blockSize")
	}

	_, _, err = ProducerFusedFWHT(ProducerFusedFWHTConfig{
		Rows:       1,
		Width:      4,
		BlockSize:  4,
		Eps:        0,
		Prologue:   ProducerPrologueGDNGated,
		StoreDtype: BoundaryStoreF32,
	}, make([]float32, 4), make([]float32, 4), make([]float32, 4), make([]float32, 4))
	if err == nil {
		t.Fatal("expected error for zero eps in GDN gated norm")
	}
}
