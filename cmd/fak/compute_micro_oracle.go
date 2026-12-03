package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/layoutcontract"
)

// runComputeMicroOracle implements 'fak compute micro-oracle --spec <rosetta.json> --op <name>'.
func runComputeMicroOracle(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("compute micro-oracle", flag.ContinueOnError)
	fs.SetOutput(stderr)
	specPath := fs.String("spec", "", "path to RosettaSpec JSON manifest (required)")
	opName := fs.String("op", "", "operator name to verify (defaults to spec op_name)")
	fixturePath := fs.String("fixture", "", "optional override path to reference binary fixture")
	timeout := fs.Duration("timeout", layoutcontract.DefaultMicroOracleTimeout, "execution budget (must be <= 2s)")
	jsonOut := fs.Bool("json", false, "emit MicroOracleReport as JSON")

	if err := fs.Parse(args); err != nil {
		return 2
	}
	if strings.TrimSpace(*specPath) == "" {
		fmt.Fprintln(stderr, "usage: fak compute micro-oracle --spec <rosetta.json> --op <name> [--fixture <path>] [--timeout <=2s] [--json]")
		return 2
	}
	if *timeout <= 0 || *timeout > layoutcontract.DefaultMicroOracleTimeout {
		fmt.Fprintf(stderr, "fak compute micro-oracle: timeout %v must be in (0, %v]\n", *timeout, layoutcontract.DefaultMicroOracleTimeout)
		return 2
	}

	spec, err := layoutcontract.LoadRosettaSpec(*specPath)
	if err != nil {
		fmt.Fprintf(stderr, "fak compute micro-oracle: %v\n", err)
		return 1
	}

	op := strings.TrimSpace(*opName)
	if op == "" {
		op = spec.OpName
	} else if op != spec.OpName {
		fmt.Fprintf(stderr, "fak compute micro-oracle: --op %q does not match spec op_name %q\n", op, spec.OpName)
		return 2
	}

	candKernel, err := resolveMicroOracleKernel(op)
	if err != nil {
		fmt.Fprintf(stderr, "fak compute micro-oracle: %v\n", err)
		return 2
	}

	scalarRef := candKernel
	resolvedFixture := resolveFixturePath(*specPath, spec.RefBinPath, *fixturePath)
	if resolvedFixture != "" {
		raw, err := layoutcontract.LoadAndVerifyFixture(spec, resolvedFixture)
		if err != nil {
			fmt.Fprintf(stderr, "fak compute micro-oracle: %v\n", err)
			return 1
		}
		refVals, err := layoutcontract.DecodeF32LE(raw)
		if err != nil {
			fmt.Fprintf(stderr, "fak compute micro-oracle: %v\n", err)
			return 1
		}
		scalarRef = func(shape []int, _ ...[]float32) ([]float32, error) {
			out := make([]float32, len(refVals))
			copy(out, refVals)
			return out, nil
		}
	}

	shape := spec.Output.Shape
	if len(shape) == 0 {
		shape = append([]int(nil), layoutcontract.DefaultMicroOracleShape...)
	}

	report := layoutcontract.RunMicroOracle(layoutcontract.MicroOracleConfig{
		OpName:     op,
		Shape:      shape,
		Tolerances: spec.Tolerances,
		Timeout:    *timeout,
	}, scalarRef, candKernel)

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			fmt.Fprintf(stderr, "fak compute micro-oracle: encode report: %v\n", err)
			return 1
		}
	} else {
		status := "PASS"
		if !report.Passed {
			status = "FAIL"
		}
		fmt.Fprintf(stdout, "%s op=%s shape=%v elements=%d max_abs=%g max_rel=%g max_ulp=%d elapsed=%v\n",
			status, report.OpName, report.Shape, report.NumElements,
			report.MaxAbsErr, report.MaxRelErr, report.MaxULPErr, report.Elapsed)
		if !report.Passed && report.FailureReason != "" {
			fmt.Fprintf(stderr, "fak compute micro-oracle: %s\n", report.FailureReason)
		}
	}

	if !report.Passed {
		return 1
	}
	return 0
}

func resolveFixturePath(specPath, specFixture, overrideFixture string) string {
	cand := strings.TrimSpace(overrideFixture)
	if cand == "" {
		cand = strings.TrimSpace(specFixture)
	}
	if cand == "" || filepath.IsAbs(cand) {
		return cand
	}
	if _, err := os.Stat(cand); err == nil {
		return cand
	}
	relToSpec := filepath.Join(filepath.Dir(specPath), cand)
	if _, err := os.Stat(relToSpec); err == nil {
		return relToSpec
	}
	return cand
}

func resolveMicroOracleKernel(op string) (layoutcontract.TensorKernelFn, error) {
	switch strings.ToLower(strings.TrimSpace(op)) {
	case "silu_f32", "silu":
		return microOracleSiLU, nil
	case "relu_f32", "relu":
		return microOracleReLU, nil
	case "gelu_f32", "gelu":
		return microOracleGELU, nil
	case "rmsnorm_f32", "rmsnorm":
		return microOracleRMSNorm, nil
	case "softmax_f32", "softmax":
		return microOracleSoftmax, nil
	case "identity_f32", "identity", "copy_f32":
		return microOracleIdentity, nil
	default:
		return nil, fmt.Errorf("unsupported op %q (supported: silu_f32, relu_f32, gelu_f32, rmsnorm_f32, softmax_f32, identity_f32)", op)
	}
}

func microOracleIdentity(_ []int, inputs ...[]float32) ([]float32, error) {
	x := inputs[0]
	out := make([]float32, len(x))
	copy(out, x)
	return out, nil
}

func microOracleSiLU(_ []int, inputs ...[]float32) ([]float32, error) {
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		out[i] = float32(float64(v) / (1.0 + math.Exp(-float64(v))))
	}
	return out, nil
}

func microOracleReLU(_ []int, inputs ...[]float32) ([]float32, error) {
	x := inputs[0]
	out := make([]float32, len(x))
	for i, v := range x {
		if v > 0 {
			out[i] = v
		}
	}
	return out, nil
}

func microOracleGELU(_ []int, inputs ...[]float32) ([]float32, error) {
	x := inputs[0]
	out := make([]float32, len(x))
	invSqrt2 := 1.0 / math.Sqrt2
	for i, v := range x {
		f := float64(v)
		out[i] = float32(0.5 * f * (1.0 + math.Erf(f*invSqrt2)))
	}
	return out, nil
}

func microOracleRMSNorm(shape []int, inputs ...[]float32) ([]float32, error) {
	x := inputs[0]
	rowLen := shape[len(shape)-1]
	if rowLen <= 0 || len(x)%rowLen != 0 {
		return nil, fmt.Errorf("rmsnorm: invalid row length %d for %d elements", rowLen, len(x))
	}
	const eps = 1e-5
	out := make([]float32, len(x))
	for base := 0; base < len(x); base += rowLen {
		var sumSq float64
		for j := 0; j < rowLen; j++ {
			v := float64(x[base+j])
			sumSq += v * v
		}
		invRMS := 1.0 / math.Sqrt(sumSq/float64(rowLen)+eps)
		for j := 0; j < rowLen; j++ {
			out[base+j] = float32(float64(x[base+j]) * invRMS)
		}
	}
	return out, nil
}

func microOracleSoftmax(shape []int, inputs ...[]float32) ([]float32, error) {
	x := inputs[0]
	rowLen := shape[len(shape)-1]
	if rowLen <= 0 || len(x)%rowLen != 0 {
		return nil, fmt.Errorf("softmax: invalid row length %d for %d elements", rowLen, len(x))
	}
	out := make([]float32, len(x))
	for base := 0; base < len(x); base += rowLen {
		maxVal := float64(x[base])
		for j := 1; j < rowLen; j++ {
			if float64(x[base+j]) > maxVal {
				maxVal = float64(x[base+j])
			}
		}
		var sum float64
		for j := 0; j < rowLen; j++ {
			e := math.Exp(float64(x[base+j]) - maxVal)
			out[base+j] = float32(e)
			sum += e
		}
		invSum := 1.0 / sum
		for j := 0; j < rowLen; j++ {
			out[base+j] = float32(float64(out[base+j]) * invSum)
		}
	}
	return out, nil
}
