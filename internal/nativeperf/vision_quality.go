package nativeperf

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/model/visionpin"
)

const (
	VisionQualityReceiptSchema = "fak-native-performance-vision-quality-receipt/v1"
	VisionPrecisionFP16        = "fp16"
	VisionPrecisionINT4        = "int4"
	VisionPrecisionINT8        = "int8"

	visionFP16MinimumCosine = 0.9999
	visionINTMinimumCosine  = 0.995
)

type VisionQualityRequest struct {
	ManifestPath        string               `json:"manifest_path"`
	ExpectedPinSHA256   string               `json:"expected_pin_sha256"`
	Precision           string               `json:"precision"`
	QuantizedEmbeddings map[string][]float64 `json:"quantized_embeddings"`
}

type VisionL2Metrics struct {
	Name    string  `json:"name"`
	Value   float64 `json:"value"`
	Samples int     `json:"samples"`
}

type VisionQualityRefusal struct {
	Code   string `json:"code"`
	Detail string `json:"detail"`
}

type VisionQualityReceipt struct {
	Schema        string                     `json:"schema"`
	PinSHA256     string                     `json:"pin_sha256"`
	Precision     string                     `json:"precision"`
	Threshold     float64                    `json:"threshold"`
	MinimumCosine *float64                   `json:"minimum_cosine,omitempty"`
	L1Passed      bool                       `json:"l1_passed"`
	Reference     *visionpin.ReferenceConfig `json:"reference,omitempty"`
	L2            *VisionL2Metrics           `json:"l2,omitempty"`
	Accepted      bool                       `json:"accepted"`
	Refusal       *VisionQualityRefusal      `json:"refusal,omitempty"`
}

type VisionQualityError struct {
	Refusal VisionQualityRefusal
}

func (e *VisionQualityError) Error() string {
	return fmt.Sprintf("nativeperf vision quality: %s: %s", e.Refusal.Code, e.Refusal.Detail)
}

func QualifyVisionQuantization(ctx context.Context, req VisionQualityRequest, evaluateL2 func(context.Context) (VisionL2Metrics, error)) (VisionQualityReceipt, error) {
	receipt := VisionQualityReceipt{Schema: VisionQualityReceiptSchema, Precision: req.Precision}
	threshold, ok := visionQualityThreshold(req.Precision)
	if !ok {
		return refuseVisionQuality(receipt, "unsupported_precision", "precision must be fp16, int4, or int8")
	}
	receipt.Threshold = threshold
	if ctx == nil {
		return refuseVisionQuality(receipt, "invalid_context", "context must not be nil")
	}
	if err := ctx.Err(); err != nil {
		return refuseVisionQuality(receipt, "qualification_interrupted", err.Error())
	}
	if strings.TrimSpace(req.ManifestPath) == "" {
		return refuseVisionQuality(receipt, "missing_manifest", "manifest_path is required")
	}
	if !canonicalVisionSHA256(req.ExpectedPinSHA256) {
		return refuseVisionQuality(receipt, "invalid_expected_pin", "expected_pin_sha256 must be 64 lowercase hexadecimal characters")
	}

	bundle, err := visionpin.VerifyBundle(req.ManifestPath)
	if err != nil {
		return refuseVisionQuality(receipt, "vision_pin_invalid", err.Error())
	}
	receipt.PinSHA256 = bundle.Receipt.PinSHA256
	if !bundle.Receipt.Match || bundle.Receipt.PinSHA256 != req.ExpectedPinSHA256 {
		return refuseVisionQuality(receipt, "vision_pin_mismatch", fmt.Sprintf("verified pin %q does not match expected pin", bundle.Receipt.PinSHA256))
	}
	scorer := bundle.Receipt.ScorerConfig
	if scorer.Reference != nil {
		reference := *scorer.Reference
		receipt.Reference = &reference
	}
	if receipt.Reference == nil || receipt.Reference.Precision != "fp32" || receipt.Reference.Engine != "cpu" || (receipt.Reference.Provenance != "synthetic" && receipt.Reference.Provenance != "captured") {
		return refuseVisionQuality(receipt, "unverified_fp32_reference", "verified scorer must pin an fp32 CPU reference with synthetic or captured provenance")
	}
	if scorer.Basis != visionpin.ScorerBasisExpectedEmbeddings || scorer.Metric != visionpin.ScorerMetricCosineSimilarity || scorer.EmbeddingDimensions == 0 || scorer.AbsoluteTolerance != 0 {
		return refuseVisionQuality(receipt, "unsupported_scorer_config", "verified scorer must use exact expected embeddings, cosine similarity, positive dimensions, and zero tolerance")
	}
	if len(bundle.Embeddings) == 0 {
		return refuseVisionQuality(receipt, "missing_expected_embeddings", "verified bundle contains no expected embeddings")
	}
	if len(req.QuantizedEmbeddings) != len(bundle.Embeddings) {
		return refuseVisionQuality(receipt, "embedding_id_mismatch", fmt.Sprintf("candidate has %d image IDs; expected %d", len(req.QuantizedEmbeddings), len(bundle.Embeddings)))
	}

	ids := make([]string, 0, len(bundle.Embeddings))
	for id := range bundle.Embeddings {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	minimum := 1.0
	for _, id := range ids {
		if err := ctx.Err(); err != nil {
			return refuseVisionQuality(receipt, "qualification_interrupted", err.Error())
		}
		expected := bundle.Embeddings[id]
		quantized, present := req.QuantizedEmbeddings[id]
		if !present {
			return refuseVisionQuality(receipt, "embedding_id_mismatch", fmt.Sprintf("candidate is missing image ID %q", id))
		}
		if uint64(len(expected)) != scorer.EmbeddingDimensions || len(quantized) != len(expected) {
			return refuseVisionQuality(receipt, "embedding_length_mismatch", fmt.Sprintf("image ID %q has candidate dimensions %d; expected %d", id, len(quantized), len(expected)))
		}
		cosine, code, detail := robustVisionCosine(expected, quantized)
		if code != "" {
			return refuseVisionQuality(receipt, code, fmt.Sprintf("image ID %q: %s", id, detail))
		}
		if cosine < minimum {
			minimum = cosine
		}
	}
	receipt.MinimumCosine = &minimum
	if minimum < threshold {
		return refuseVisionQuality(receipt, "l1_below_threshold", fmt.Sprintf("minimum cosine %.9f is below %.9f", minimum, threshold))
	}
	receipt.L1Passed = true
	if evaluateL2 == nil {
		return refuseVisionQuality(receipt, "missing_l2_evaluator", "L2 evaluator is required after L1 passes")
	}
	if err := ctx.Err(); err != nil {
		return refuseVisionQuality(receipt, "qualification_interrupted", err.Error())
	}
	l2, err := evaluateL2(ctx)
	if ctxErr := ctx.Err(); ctxErr != nil {
		return refuseVisionQuality(receipt, "qualification_interrupted", ctxErr.Error())
	}
	if err != nil {
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			return refuseVisionQuality(receipt, "qualification_interrupted", err.Error())
		}
		return refuseVisionQuality(receipt, "l2_failed", err.Error())
	}
	if strings.TrimSpace(l2.Name) == "" || !finiteVisionFloat(l2.Value) || l2.Samples <= 0 {
		return refuseVisionQuality(receipt, "invalid_l2_metrics", "L2 metrics require a name, finite value, and positive sample count")
	}
	receipt.L2 = &l2
	receipt.Accepted = true
	return receipt, nil
}

func visionQualityThreshold(precision string) (float64, bool) {
	switch precision {
	case VisionPrecisionFP16:
		return visionFP16MinimumCosine, true
	case VisionPrecisionINT4, VisionPrecisionINT8:
		return visionINTMinimumCosine, true
	default:
		return 0, false
	}
}

func refuseVisionQuality(receipt VisionQualityReceipt, code, detail string) (VisionQualityReceipt, error) {
	refusal := VisionQualityRefusal{Code: code, Detail: detail}
	receipt.Accepted = false
	receipt.Refusal = &refusal
	return receipt, &VisionQualityError{Refusal: refusal}
}

func robustVisionCosine(expected, quantized []float64) (float64, string, string) {
	if len(expected) == 0 || len(expected) != len(quantized) {
		return 0, "embedding_length_mismatch", "vectors must have the same positive length"
	}
	expectedScale, quantizedScale := 0.0, 0.0
	for i := range expected {
		if !finiteVisionFloat(expected[i]) || !finiteVisionFloat(quantized[i]) {
			return 0, "non_finite_embedding", fmt.Sprintf("component %d is not finite", i)
		}
		expectedScale = math.Max(expectedScale, math.Abs(expected[i]))
		quantizedScale = math.Max(quantizedScale, math.Abs(quantized[i]))
	}
	if expectedScale == 0 || quantizedScale == 0 {
		return 0, "zero_norm_embedding", "vectors must have nonzero norm"
	}
	expectedSquares, quantizedSquares := 0.0, 0.0
	for i := range expected {
		x := expected[i] / expectedScale
		y := quantized[i] / quantizedScale
		expectedSquares += x * x
		quantizedSquares += y * y
	}
	expectedNorm := math.Sqrt(expectedSquares)
	quantizedNorm := math.Sqrt(quantizedSquares)
	dot, compensation := 0.0, 0.0
	for i := range expected {
		product := (expected[i] / expectedScale / expectedNorm) * (quantized[i] / quantizedScale / quantizedNorm)
		adjusted := product - compensation
		next := dot + adjusted
		compensation = (next - dot) - adjusted
		dot = next
	}
	if dot > 1 {
		dot = 1
	} else if dot < -1 {
		dot = -1
	}
	return dot, "", ""
}

func finiteVisionFloat(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(value, 0)
}

func canonicalVisionSHA256(value string) bool {
	if len(value) != 64 {
		return false
	}
	for _, char := range value {
		if (char < '0' || char > '9') && (char < 'a' || char > 'f') {
			return false
		}
	}
	return true
}
