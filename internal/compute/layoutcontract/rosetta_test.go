package layoutcontract

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func makeValidTestSpec(refBytes []byte) RosettaSpec {
	shape := []int{2, 4, 8}
	strides := ContiguousStrides(shape)
	return RosettaSpec{
		SchemaVersion: RosettaSchemaV1,
		Frozen:        true,
		OpName:        "silu_f32",
		Inputs: []TensorBinding{
			{
				Name:    "x",
				Shape:   shape,
				Strides: strides,
				DType:   DTypeF32,
			},
		},
		Output: TensorBinding{
			Name:    "y",
			Shape:   shape,
			Strides: strides,
			DType:   DTypeF32,
		},
		Tolerances: ToleranceSpec{
			MaxULP: 4,
			MaxAbs: 1e-6,
			MaxRel: 1e-5,
		},
		RefBinSHA256: SHA256Hex(refBytes),
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestRosettaSpecValidateAndFixture(t *testing.T) {
	vals := DeterministicMicroInputs(DefaultMicroOracleShape)
	rawBytes := EncodeF32LE(vals)
	spec := makeValidTestSpec(rawBytes)

	if err := spec.Validate(); err != nil {
		t.Fatalf("valid RosettaSpec rejected: %v", err)
	}

	dir := t.TempDir()
	binPath := filepath.Join(dir, "silu_ref.bin")
	if err := os.WriteFile(binPath, rawBytes, 0o600); err != nil {
		t.Fatalf("write fixture: %v", err)
	}
	spec.RefBinPath = binPath

	specJSON, err := json.Marshal(spec)
	if err != nil {
		t.Fatalf("marshal spec: %v", err)
	}
	specPath := filepath.Join(dir, "silu_spec.json")
	if err := os.WriteFile(specPath, specJSON, 0o600); err != nil {
		t.Fatalf("write spec: %v", err)
	}

	loadedSpec, err := LoadRosettaSpec(specPath)
	if err != nil {
		t.Fatalf("LoadRosettaSpec failed: %v", err)
	}
	gotBytes, err := LoadAndVerifyFixture(loadedSpec, "")
	if err != nil {
		t.Fatalf("LoadAndVerifyFixture failed: %v", err)
	}
	decoded, err := DecodeF32LE(gotBytes)
	if err != nil {
		t.Fatalf("DecodeF32LE failed: %v", err)
	}
	if len(decoded) != len(vals) {
		t.Fatalf("decoded len %d != %d", len(decoded), len(vals))
	}
	for i := range vals {
		if decoded[i] != vals[i] {
			t.Fatalf("decoded[%d]=%v != %v", i, decoded[i], vals[i])
		}
	}

	// Tampered byte must fail SHA256 verification.
	tampered := append([]byte(nil), rawBytes...)
	tampered[0] ^= 0xff
	tamperedPath := filepath.Join(dir, "tampered.bin")
	if err := os.WriteFile(tamperedPath, tampered, 0o600); err != nil {
		t.Fatalf("write tampered: %v", err)
	}
	if _, err := LoadAndVerifyFixture(loadedSpec, tamperedPath); err == nil {
		t.Fatal("expected SHA256 mismatch error for tampered fixture, got nil")
	}

	// Truncated fixture must fail byte-length verification.
	if err := VerifyFixtureBytes(loadedSpec, rawBytes[:len(rawBytes)-4]); err == nil {
		t.Fatal("expected byte length mismatch error, got nil")
	}
}

// fak-test:runtime fast est=30ms lane=default
func TestRosettaSpecRejectsInvalid(t *testing.T) {
	rawBytes := EncodeF32LE(DeterministicMicroInputs(DefaultMicroOracleShape))
	base := makeValidTestSpec(rawBytes)

	cases := []struct {
		name   string
		mutate func(*RosettaSpec)
	}{
		{"bad_schema", func(s *RosettaSpec) { s.SchemaVersion = "rosetta-spec/v99" }},
		{"empty_op", func(s *RosettaSpec) { s.OpName = "" }},
		{"no_inputs", func(s *RosettaSpec) { s.Inputs = nil }},
		{"bad_strides_len", func(s *RosettaSpec) { s.Inputs[0].Strides = []int{32, 8} }},
		{"zero_dim", func(s *RosettaSpec) { s.Output.Shape = []int{2, 0, 8} }},
		{"unknown_dtype", func(s *RosettaSpec) { s.Output.DType = "fp99" }},
		{"unknown_family", func(s *RosettaSpec) { s.Inputs[0].Family = "Q9_Z" }},
		{"mismatched_storage_order", func(s *RosettaSpec) {
			s.Inputs[0].Family = "Q4_K"
			s.Inputs[0].StorageOrder = TileSwizzled
		}},
		{"bad_sha256", func(s *RosettaSpec) { s.RefBinSHA256 = "not-a-sha" }},
		{"negative_tol", func(s *RosettaSpec) { s.Tolerances.MaxAbs = -0.1 }},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := base
			s.Inputs = append([]TensorBinding(nil), base.Inputs...)
			tc.mutate(&s)
			if err := s.Validate(); err == nil {
				t.Fatalf("case %s: expected validation error, got nil", tc.name)
			}
		})
	}

	// Valid layoutcontract family + matching storage order must pass.
	goodFamily := base
	goodFamily.Inputs = append([]TensorBinding(nil), base.Inputs...)
	goodFamily.Inputs[0].Family = "Q4_K"
	goodFamily.Inputs[0].StorageOrder = RowMajor
	if err := goodFamily.Validate(); err != nil {
		t.Fatalf("valid family binding rejected: %v", err)
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestRunMicroOracle(t *testing.T) {
	siluScalar := func(shape []int, inputs ...[]float32) ([]float32, error) {
		x := inputs[0]
		out := make([]float32, len(x))
		for i, v := range x {
			out[i] = float32(float64(v) / (1.0 + math.Exp(-float64(v))))
		}
		return out, nil
	}

	// 1. Exact match on default [2,4,8] shape.
	rep := RunMicroOracle(MicroOracleConfig{
		OpName: "silu_exact",
	}, siluScalar, siluScalar)
	if !rep.Passed || rep.FirstMismatchIdx != -1 || rep.NumElements != 64 {
		t.Fatalf("exact match failed: %+v", rep)
	}
	if rep.Elapsed >= DefaultMicroOracleTimeout {
		t.Fatalf("micro-oracle exceeded <2s budget: %v", rep.Elapsed)
	}

	// 2. Within tolerance (1 ULP perturbation).
	oneULP := func(shape []int, inputs ...[]float32) ([]float32, error) {
		out, err := siluScalar(shape, inputs...)
		if err != nil {
			return nil, err
		}
		out[5] = math.Nextafter32(out[5], float32(math.Inf(1)))
		return out, nil
	}
	rep = RunMicroOracle(MicroOracleConfig{
		OpName:     "silu_1ulp",
		Tolerances: ToleranceSpec{MaxULP: 2, MaxAbs: 1e-5, MaxRel: 1e-5},
	}, siluScalar, oneULP)
	if !rep.Passed || rep.FirstMismatchIdx != -1 || rep.MaxULPErr != 1 {
		t.Fatalf("1-ULP within-tolerance run unexpected: %+v", rep)
	}

	// 3. Exceeding tolerance reports exact first_mismatch_idx and max error.
	badCand := func(shape []int, inputs ...[]float32) ([]float32, error) {
		out, err := siluScalar(shape, inputs...)
		if err != nil {
			return nil, err
		}
		out[17] += 0.05
		out[42] += 0.25
		return out, nil
	}
	rep = RunMicroOracle(MicroOracleConfig{
		OpName:     "silu_mismatch",
		Tolerances: ToleranceSpec{MaxULP: 4, MaxAbs: 1e-5, MaxRel: 1e-4},
	}, siluScalar, badCand)
	if rep.Passed {
		t.Fatalf("expected mismatch failure, got pass: %+v", rep)
	}
	if rep.FirstMismatchIdx != 17 {
		t.Fatalf("FirstMismatchIdx = %d, want 17", rep.FirstMismatchIdx)
	}
	if rep.MaxAbsErr < 0.24 {
		t.Fatalf("MaxAbsErr = %g, want >= 0.24", rep.MaxAbsErr)
	}

	// 4. NaN in candidate fails at index 3.
	nanCand := func(shape []int, inputs ...[]float32) ([]float32, error) {
		out, err := siluScalar(shape, inputs...)
		if err != nil {
			return nil, err
		}
		out[3] = float32(math.NaN())
		return out, nil
	}
	rep = RunMicroOracle(MicroOracleConfig{
		OpName:     "silu_nan",
		Tolerances: ToleranceSpec{MaxULP: 4, MaxAbs: 1e-5},
	}, siluScalar, nanCand)
	if rep.Passed || rep.FirstMismatchIdx != 3 {
		t.Fatalf("expected NaN failure at idx 3, got: %+v", rep)
	}

	// 5. Timeout budget enforcement.
	slowCand := func(shape []int, inputs ...[]float32) ([]float32, error) {
		time.Sleep(15 * time.Millisecond)
		return siluScalar(shape, inputs...)
	}
	rep = RunMicroOracle(MicroOracleConfig{
		OpName:  "silu_timeout",
		Timeout: 1 * time.Millisecond,
	}, siluScalar, slowCand)
	if rep.Passed {
		t.Fatalf("expected timeout failure, got pass: %+v", rep)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestFloat32ULPDiff(t *testing.T) {
	posZero := float32(0.0)
	negZero := float32(math.Copysign(0.0, -1.0))
	if d := Float32ULPDiff(posZero, negZero); d != 0 {
		t.Fatalf("ULP(+0, -0) = %d, want 0", d)
	}
	one := float32(1.0)
	nextOne := math.Nextafter32(one, 2.0)
	if d := Float32ULPDiff(one, nextOne); d != 1 {
		t.Fatalf("ULP(1.0, nextafter(1.0)) = %d, want 1", d)
	}
	negOne := float32(-1.0)
	nextNegOne := math.Nextafter32(negOne, -2.0)
	if d := Float32ULPDiff(negOne, nextNegOne); d != 1 {
		t.Fatalf("ULP(-1.0, nextafter(-1.0)) = %d, want 1", d)
	}
}
