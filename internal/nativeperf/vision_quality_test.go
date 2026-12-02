package nativeperf

import (
	"context"
	"errors"
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model/visionpin"
)

// fak-test:runtime fast est=100ms lane=default
func TestQualifyVisionQuantizationSyntheticConforming(t *testing.T) {
	// The pinned checker fixture proves contract flow only. It carries no real
	// model, hardware, quantization-quality, or production-parity claim.
	for _, test := range []struct {
		precision string
		threshold float64
	}{
		{VisionPrecisionFP16, visionFP16MinimumCosine},
		{VisionPrecisionINT4, visionINTMinimumCosine},
		{VisionPrecisionINT8, visionINTMinimumCosine},
	} {
		t.Run(test.precision, func(t *testing.T) {
			called := 0
			request := syntheticVisionRequest(test.precision, map[string][]float64{
				"synthetic-checker-2x2": {math.MaxFloat64, 0, -math.MaxFloat64, math.MaxFloat64 / 2},
			})
			receipt, err := QualifyVisionQuantization(context.Background(), request, func(context.Context) (VisionL2Metrics, error) {
				called++
				return VisionL2Metrics{Name: "synthetic_contract_score", Value: 1, Samples: 1}, nil
			})
			if err != nil {
				t.Fatalf("qualify: %v", err)
			}
			if called != 1 || !receipt.Accepted || !receipt.L1Passed || receipt.Refusal != nil || receipt.L2 == nil {
				t.Fatalf("receipt=%+v called=%d", receipt, called)
			}
			if receipt.Schema != VisionQualityReceiptSchema || receipt.PinSHA256 != request.ExpectedPinSHA256 || receipt.Precision != test.precision || receipt.Threshold != test.threshold || receipt.Reference == nil || receipt.Reference.Precision != "fp32" || receipt.Reference.Engine != "cpu" || receipt.Reference.Provenance != "synthetic" {
				t.Fatalf("identity = %+v", receipt)
			}
			if receipt.MinimumCosine == nil || math.Abs(*receipt.MinimumCosine-1) > 1e-15 {
				t.Fatalf("minimum cosine = %v", receipt.MinimumCosine)
			}
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestQualifyVisionQuantizationSyntheticRegressionStopsBeforeL2(t *testing.T) {
	called := 0
	receipt, err := QualifyVisionQuantization(context.Background(), syntheticVisionRequest(VisionPrecisionINT4, map[string][]float64{
		"synthetic-checker-2x2": {-1, 0, 1, -0.5},
	}), func(context.Context) (VisionL2Metrics, error) {
		called++
		return VisionL2Metrics{Name: "must_not_run", Value: 1, Samples: 1}, nil
	})
	assertVisionRefusal(t, receipt, err, "l1_below_threshold", called)
	if receipt.MinimumCosine == nil || *receipt.MinimumCosine != -1 || receipt.L1Passed {
		t.Fatalf("L1 receipt = %+v", receipt)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestQualifyVisionQuantizationRejectsInvalidL1InputsBeforeL2(t *testing.T) {
	tests := []struct {
		name      string
		request   VisionQualityRequest
		wantCode  string
		cancelCtx bool
	}{
		{name: "generic pin lacks fp32 CPU reference", request: syntheticVisionRequestForManifest("manifest.json", VisionPrecisionFP16, exactSyntheticCandidate()), wantCode: "unverified_fp32_reference"},
		{name: "unknown precision", request: syntheticVisionRequest("fp8", exactSyntheticCandidate()), wantCode: "unsupported_precision"},
		{name: "wrong pin", request: syntheticVisionRequest(VisionPrecisionFP16, exactSyntheticCandidate()), wantCode: "vision_pin_mismatch"},
		{name: "missing ID", request: syntheticVisionRequest(VisionPrecisionFP16, map[string][]float64{}), wantCode: "embedding_id_mismatch"},
		{name: "extra ID", request: syntheticVisionRequest(VisionPrecisionFP16, map[string][]float64{"synthetic-checker-2x2": {1, 0, -1, .5}, "extra": {1, 2, 3, 4}}), wantCode: "embedding_id_mismatch"},
		{name: "wrong length", request: syntheticVisionRequest(VisionPrecisionFP16, map[string][]float64{"synthetic-checker-2x2": {1, 0, -1}}), wantCode: "embedding_length_mismatch"},
		{name: "nan", request: syntheticVisionRequest(VisionPrecisionFP16, map[string][]float64{"synthetic-checker-2x2": {1, math.NaN(), -1, .5}}), wantCode: "non_finite_embedding"},
		{name: "infinity", request: syntheticVisionRequest(VisionPrecisionFP16, map[string][]float64{"synthetic-checker-2x2": {1, math.Inf(1), -1, .5}}), wantCode: "non_finite_embedding"},
		{name: "zero norm", request: syntheticVisionRequest(VisionPrecisionFP16, map[string][]float64{"synthetic-checker-2x2": {0, 0, 0, 0}}), wantCode: "zero_norm_embedding"},
		{name: "canceled", request: syntheticVisionRequest(VisionPrecisionFP16, exactSyntheticCandidate()), wantCode: "qualification_interrupted", cancelCtx: true},
	}
	tests[2].request.ExpectedPinSHA256 = "0000000000000000000000000000000000000000000000000000000000000000"
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			ctx := context.Background()
			if test.cancelCtx {
				canceled, cancel := context.WithCancel(ctx)
				cancel()
				ctx = canceled
			}
			called := 0
			receipt, err := QualifyVisionQuantization(ctx, test.request, func(context.Context) (VisionL2Metrics, error) {
				called++
				return VisionL2Metrics{Name: "must_not_run", Value: 1, Samples: 1}, nil
			})
			assertVisionRefusal(t, receipt, err, test.wantCode, called)
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestQualifyVisionQuantizationValidatesL2AfterL1(t *testing.T) {
	tests := []struct {
		name     string
		result   VisionL2Metrics
		err      error
		wantCode string
	}{
		{name: "error", err: errors.New("synthetic L2 failure"), wantCode: "l2_failed"},
		{name: "missing name", result: VisionL2Metrics{Value: 1, Samples: 1}, wantCode: "invalid_l2_metrics"},
		{name: "nonfinite value", result: VisionL2Metrics{Name: "score", Value: math.NaN(), Samples: 1}, wantCode: "invalid_l2_metrics"},
		{name: "zero samples", result: VisionL2Metrics{Name: "score", Value: 1}, wantCode: "invalid_l2_metrics"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			called := 0
			receipt, err := QualifyVisionQuantization(context.Background(), syntheticVisionRequest(VisionPrecisionFP16, exactSyntheticCandidate()), func(context.Context) (VisionL2Metrics, error) {
				called++
				return test.result, test.err
			})
			if called != 1 || !receipt.L1Passed {
				t.Fatalf("L2 ordering receipt=%+v called=%d", receipt, called)
			}
			assertVisionRefusal(t, receipt, err, test.wantCode, 1)
		})
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestQualifyVisionQuantizationRefusesInterruptedL2(t *testing.T) {
	request := syntheticVisionRequest(VisionPrecisionFP16, exactSyntheticCandidate())
	t.Run("evaluator deadline", func(t *testing.T) {
		receipt, err := QualifyVisionQuantization(context.Background(), request, func(ctx context.Context) (VisionL2Metrics, error) {
			deadline, cancel := context.WithDeadline(ctx, time.Time{})
			defer cancel()
			return VisionL2Metrics{}, deadline.Err()
		})
		assertVisionRefusal(t, receipt, err, "qualification_interrupted", 1)
	})
	t.Run("request interrupted during evaluator", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		receipt, err := QualifyVisionQuantization(ctx, request, func(context.Context) (VisionL2Metrics, error) {
			cancel()
			return VisionL2Metrics{Name: "score", Value: 1, Samples: 1}, nil
		})
		assertVisionRefusal(t, receipt, err, "qualification_interrupted", 1)
	})
}

func syntheticVisionRequest(precision string, embeddings map[string][]float64) VisionQualityRequest {
	return syntheticVisionRequestForManifest("fp32-cpu-manifest.json", precision, embeddings)
}

func syntheticVisionRequestForManifest(manifestName, precision string, embeddings map[string][]float64) VisionQualityRequest {
	manifestPath := filepath.Join("..", "model", "visionpin", "testdata", "vision-pin-v1", manifestName)
	bundle, err := visionpin.VerifyBundle(manifestPath)
	if err != nil {
		panic(err)
	}
	return VisionQualityRequest{
		ManifestPath:        manifestPath,
		ExpectedPinSHA256:   bundle.Receipt.PinSHA256,
		Precision:           precision,
		QuantizedEmbeddings: embeddings,
	}
}

func exactSyntheticCandidate() map[string][]float64 {
	return map[string][]float64{"synthetic-checker-2x2": {1, 0, -1, .5}}
}

func assertVisionRefusal(t *testing.T, receipt VisionQualityReceipt, err error, code string, l2Calls int) {
	t.Helper()
	if err == nil {
		t.Fatalf("missing %s error", code)
	}
	var typed *VisionQualityError
	if !errors.As(err, &typed) || typed.Refusal.Code != code {
		t.Fatalf("error=%T %v, want VisionQualityError(%s)", err, err, code)
	}
	if receipt.Accepted || receipt.Refusal == nil || receipt.Refusal.Code != code || receipt.L2 != nil {
		t.Fatalf("refusal receipt = %+v", receipt)
	}
	if l2Calls != 0 && !receipt.L1Passed {
		t.Fatalf("L2 called %d times before L1 passed", l2Calls)
	}
}
