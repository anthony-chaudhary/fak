package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/layoutcontract"
)

func writeTestRosettaSpec(t *testing.T, opName string, withFixture bool, mutateFixture func([]byte)) (string, string) {
	t.Helper()
	dir := t.TempDir()
	shape := layoutcontract.DefaultMicroOracleShape
	strides := layoutcontract.ContiguousStrides(shape)

	inputs := layoutcontract.DeterministicMicroInputs(shape)
	fn, err := resolveMicroOracleKernel(opName)
	if err != nil {
		t.Fatalf("resolveMicroOracleKernel(%q): %v", opName, err)
	}
	refOut, err := fn(shape, inputs)
	if err != nil {
		t.Fatalf("scalar kernel(%q): %v", opName, err)
	}
	refBytes := layoutcontract.EncodeF32LE(refOut)
	if mutateFixture != nil {
		mutateFixture(refBytes)
	}

	spec := layoutcontract.RosettaSpec{
		SchemaVersion: layoutcontract.RosettaSchemaV1,
		Frozen:        true,
		OpName:        opName,
		Inputs: []layoutcontract.TensorBinding{
			{
				Name:    "x",
				Shape:   shape,
				Strides: strides,
				DType:   layoutcontract.DTypeF32,
			},
		},
		Output: layoutcontract.TensorBinding{
			Name:    "y",
			Shape:   shape,
			Strides: strides,
			DType:   layoutcontract.DTypeF32,
		},
		Tolerances: layoutcontract.ToleranceSpec{
			MaxULP: 2,
			MaxAbs: 1e-6,
			MaxRel: 1e-5,
		},
		RefBinSHA256: layoutcontract.SHA256Hex(refBytes),
	}

	binPath := ""
	if withFixture {
		binPath = filepath.Join(dir, opName+"_ref.bin")
		if err := os.WriteFile(binPath, refBytes, 0o600); err != nil {
			t.Fatalf("write fixture: %v", err)
		}
		spec.RefBinPath = filepath.Base(binPath)
	}

	specJSON, err := json.Marshal(spec)
	if err != nil {
		t.Fatalf("marshal spec: %v", err)
	}
	specPath := filepath.Join(dir, "rosetta.json")
	if err := os.WriteFile(specPath, specJSON, 0o600); err != nil {
		t.Fatalf("write spec: %v", err)
	}
	return specPath, binPath
}

// fak-test:runtime fast est=50ms lane=default
func TestComputeMicroOraclePassAndJSON(t *testing.T) {
	specPath, _ := writeTestRosettaSpec(t, "silu_f32", true, nil)

	var stdout, stderr bytes.Buffer
	code := runCompute(&stdout, &stderr, []string{
		"micro-oracle", "--spec", specPath, "--op", "silu_f32", "--json",
	})
	if code != 0 {
		t.Fatalf("runCompute(micro-oracle) exit=%d, stderr=%s", code, stderr.String())
	}

	var rep layoutcontract.MicroOracleReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal MicroOracleReport: %v\nraw=%s", err, stdout.String())
	}
	if !rep.Passed || rep.OpName != "silu_f32" || rep.NumElements != 64 || rep.FirstMismatchIdx != -1 {
		t.Fatalf("unexpected report: %+v", rep)
	}
	if rep.Elapsed >= layoutcontract.DefaultMicroOracleTimeout {
		t.Fatalf("elapsed %v exceeded 2s budget", rep.Elapsed)
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestComputeMicroOracleRejectsInvalidArgsAndMismatches(t *testing.T) {
	specPath, _ := writeTestRosettaSpec(t, "rmsnorm_f32", false, nil)

	var stdout, stderr bytes.Buffer
	if code := runCompute(&stdout, &stderr, []string{"micro-oracle"}); code != 2 {
		t.Fatalf("missing --spec exit=%d, want 2", code)
	}

	stdout.Reset()
	stderr.Reset()
	if code := runCompute(&stdout, &stderr, []string{"micro-oracle", "--spec", specPath, "--op", "silu_f32"}); code != 2 {
		t.Fatalf("mismatched --op exit=%d, want 2", code)
	}

	stdout.Reset()
	stderr.Reset()
	if code := runCompute(&stdout, &stderr, []string{"micro-oracle", "--spec", specPath, "--timeout", "3s"}); code != 2 {
		t.Fatalf("over-budget --timeout exit=%d, want 2", code)
	}

	// Corrupted fixture (valid SHA256 for wrong values) must fail the oracle comparison.
	badSpecPath, _ := writeTestRosettaSpec(t, "relu_f32", true, func(b []byte) {
		b[0] ^= 0x7f
		b[1] ^= 0x3f
	})
	stdout.Reset()
	stderr.Reset()
	code := runCompute(&stdout, &stderr, []string{"micro-oracle", "--spec", badSpecPath, "--op", "relu_f32"})
	if code != 1 {
		t.Fatalf("corrupted reference output exit=%d, want 1 (stdout=%s stderr=%s)", code, stdout.String(), stderr.String())
	}
	if !strings.Contains(stdout.String(), "FAIL") {
		t.Fatalf("expected FAIL summary, got: %s", stdout.String())
	}
}
