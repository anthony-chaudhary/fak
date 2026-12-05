package weightedit

import (
	"math"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/quantprov"
)

// fak-test:runtime fast est=50ms lane=default
func TestWeightEditContrastiveAndOrthogonalize(t *testing.T) {
	pos := [][]float32{{3, 1, 0}, {5, 1, 0}}
	neg := [][]float32{{1, 1, 0}, {1, 1, 0}}
	dir, err := ComputeContrastiveDirection(pos, neg)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(dir[0])-1) > 1e-6 || math.Abs(float64(dir[1])) > 1e-6 || math.Abs(float64(dir[2])) > 1e-6 {
		t.Fatalf("unexpected direction: %v", dir)
	}

	if _, err := ComputeContrastiveDirection(nil, neg); err == nil {
		t.Fatal("expected error for empty pos")
	}
	if _, err := ComputeContrastiveDirection([][]float32{{1, 2}}, [][]float32{{1, 2, 3}}); err == nil {
		t.Fatal("expected error for dim mismatch")
	}
	if _, err := ComputeContrastiveDirection([][]float32{{1, 1}}, [][]float32{{1, 1}}); err == nil {
		t.Fatal("expected error for zero difference")
	}

	t.Run("unnormalized", func(t *testing.T) {
		w := []float32{3, 4, 0, 5, 0, 12}
		if err := OrthogonalizeRows(w, 2, 3, dir, 1.0, false); err != nil {
			t.Fatal(err)
		}
		if math.Abs(float64(w[0])) > 1e-5 || math.Abs(float64(w[3])) > 1e-5 {
			t.Fatalf("direction component not removed: %v", w)
		}
		if math.Abs(float64(w[1])-4) > 1e-5 || math.Abs(float64(w[5])-12) > 1e-5 {
			t.Fatalf("orthogonal components mutated: %v", w)
		}
	})

	t.Run("preserve-norm", func(t *testing.T) {
		w := []float32{3, 4, 0, 5, 12, 0}
		orig0 := math.Hypot(3, 4)
		orig1 := math.Hypot(5, 12)
		if err := OrthogonalizeRows(w, 2, 3, dir, 1.0, true); err != nil {
			t.Fatal(err)
		}
		if math.Abs(float64(w[0])) > 1e-5 || math.Abs(float64(w[3])) > 1e-5 {
			t.Fatalf("direction component not removed: %v", w)
		}
		if math.Abs(math.Hypot(float64(w[1]), float64(w[2]))-orig0) > 1e-5 {
			t.Fatalf("row 0 norm not preserved: %v", w[:3])
		}
		if math.Abs(math.Hypot(float64(w[4]), float64(w[5]))-orig1) > 1e-5 {
			t.Fatalf("row 1 norm not preserved: %v", w[3:])
		}
	})
}

// fak-test:runtime fast est=50ms lane=default
func TestWeightEditSteeringCAAAndCAST(t *testing.T) {
	h := []float32{1, 0, 0}
	applied, err := ApplySteering(h, SteeringVector{
		Layer:  0,
		Vector: []float32{0, 2, -1},
		Alpha:  0.5,
	})
	if err != nil || !applied {
		t.Fatalf("CAA steering failed: applied=%v err=%v", applied, err)
	}
	if h[1] != 1 || h[2] != -0.5 {
		t.Fatalf("unexpected CAA hidden state: %v", h)
	}

	hLow := []float32{0, 1, 0}
	applied, err = ApplySteering(hLow, SteeringVector{
		Vector:    []float32{1, 0, 0},
		Alpha:     1.0,
		Condition: []float32{1, 0, 0},
		Threshold: 0.5,
	})
	if err != nil || applied {
		t.Fatalf("expected CAST skip below threshold: applied=%v err=%v", applied, err)
	}

	hHigh := []float32{1, 0, 0}
	applied, err = ApplySteering(hHigh, SteeringVector{
		Vector:    []float32{0, 3, 0},
		Alpha:     1.0,
		Condition: []float32{1, 0, 0},
		Threshold: 0.5,
	})
	if err != nil || !applied || hHigh[1] != 3 {
		t.Fatalf("expected CAST apply above threshold: applied=%v h=%v err=%v", applied, hHigh, err)
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestWeightEditMergingAndLineage(t *testing.T) {
	lin, err := MergeLinear([][]float32{{2, 4}, {6, 8}}, []float32{0.25, 0.75})
	if err != nil {
		t.Fatal(err)
	}
	if lin[0] != 5 || lin[1] != 7 {
		t.Fatalf("MergeLinear = %v", lin)
	}

	slerpOrth, err := MergeSLERP([]float32{1, 0}, []float32{0, 1}, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	wantS := float32(math.Sqrt2 / 2)
	if math.Abs(float64(slerpOrth[0]-wantS)) > 1e-5 || math.Abs(float64(slerpOrth[1]-wantS)) > 1e-5 {
		t.Fatalf("MergeSLERP orthogonal = %v", slerpOrth)
	}
	slerpCol, err := MergeSLERP([]float32{1, 0}, []float32{1, 0}, 0.5)
	if err != nil || slerpCol[0] != 1 || slerpCol[1] != 0 {
		t.Fatalf("MergeSLERP collinear = %v err=%v", slerpCol, err)
	}

	base := []float32{1, 2, 3}
	ta, err := MergeTaskArithmetic(base, [][]float32{{3, 2, 1}, {1, 4, 3}}, []float32{0.5, 0.5})
	if err != nil {
		t.Fatal(err)
	}
	if ta[0] != 2 || ta[1] != 3 || ta[2] != 2 {
		t.Fatalf("MergeTaskArithmetic = %v", ta)
	}

	ties, err := MergeTIES(
		[]float32{0, 0, 0},
		[][]float32{{10, -1, 0.1}, {6, 2, -0.2}, {-1, -4, 0.3}},
		[]float32{1, 1, 1},
		0.5,
	)
	if err != nil {
		t.Fatal(err)
	}
	if ties[0] != 8 || ties[1] != -2.5 || ties[2] != 0 {
		t.Fatalf("MergeTIES = %v", ties)
	}

	dare1, err := MergeDARE(base, [][]float32{{3, 6, 9}}, []float32{1.0}, 0.5, 42)
	if err != nil {
		t.Fatal(err)
	}
	dare2, err := MergeDARE(base, [][]float32{{3, 6, 9}}, []float32{1.0}, 0.5, 42)
	if err != nil {
		t.Fatal(err)
	}
	for i := range dare1 {
		if dare1[i] != dare2[i] {
			t.Fatalf("MergeDARE not deterministic: %v vs %v", dare1, dare2)
		}
	}

	encoded, err := quantprov.EncodeRecord(quantprov.Record{
		SourceModel:         "base",
		SourceRevision:      "main",
		SourceDigest:        "sha256:0000",
		ArtifactDigest:      "sha256:1111",
		Quantizer:           "fak-weightedit",
		QuantizerVersion:    "v1",
		CalibrationIdentity: "none",
		Format:              "safetensors",
		Parameters:          map[string]string{"op": "task_arithmetic"},
		License:             "Apache-2.0",
		ConversionChain: []quantprov.ConversionStep{
			{
				Tool:         "fak-weightedit",
				ToolVersion:  "v1",
				InputDigest:  "sha256:0000",
				OutputDigest: "sha256:1111",
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	res, err := quantprov.ParseAndVerify([]byte(encoded), quantprov.Support{
		Quantizers: map[string][]string{"fak-weightedit": {"v1"}},
		Formats:    []string{"safetensors"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Confidence != quantprov.ConfidenceConfirmed {
		t.Fatalf("confidence = %q (%s: %s)", res.Confidence, res.Reason, res.Detail)
	}
}
