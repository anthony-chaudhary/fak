//go:build vulkan

package compute

import (
	"errors"

	"math"

	"testing"
)

// DeltaNetTiledTransposeOracleEvent represents the typed oracle JSON receipt
// schema "fak.strix.deltanet-tiled-transpose/v1" witnessing 2D tiled memory channel
// transpose, 16 pseudo-channel memory distribution, Pad-1 LDS bank conflict
// elimination, and numerical parity on AMD RDNA 3.5 (gfx1151 / Strix Halo).
type DeltaNetTiledTransposeOracleEvent struct {
	Schema         string                               `json:"schema"`
	Selector       string                               `json:"selector"`
	TestName       string                               `json:"test_name"`
	Engine         string                               `json:"engine"`
	DeviceObserved bool                                 `json:"device_observed"`
	CaseCount      int                                  `json:"case_count"`
	Passed         bool                                 `json:"passed"`
	Observed       DeltaNetTiledTransposeOracleObserved `json:"observed"`
	Bounds         DeltaNetTiledTransposeOracleBounds   `json:"bounds"`
}

type DeltaNetTiledTransposeOracleObserved struct {
	MaxAbsDelta       float64 `json:"max_abs_delta"`
	CosineSimilarity  float64 `json:"cosine_similarity"`
	ActiveChannels    int     `json:"active_channels"`
	Entropy           float64 `json:"entropy"`
	EstimatedBW_GBps  float64 `json:"estimated_bw_gbps"`
	ThroughputLift    float64 `json:"throughput_lift"`
	BusAlignmentValid bool    `json:"bus_alignment_valid"`
	LDSBankStride     int     `json:"lds_bank_stride"`
	LDSBankConflicts  int64   `json:"lds_bank_conflicts"`
}

type DeltaNetTiledTransposeOracleBounds struct {
	MaxAbsDelta         float64 `json:"max_abs_delta"`
	CosineSimilarityMin float64 `json:"cosine_similarity_min"`
	MinBandwidthGBps    float64 `json:"min_bandwidth_gbps"`
	MinThroughputLift   float64 `json:"min_throughput_lift"`
	MinActiveChannels   int     `json:"min_active_channels"`
	MinEntropy          float64 `json:"min_entropy"`
	MaxLDSBankConflicts int64   `json:"max_lds_bank_conflicts"`
}

func cpuGoldenGDNConv(mixed, convW, convState []float32, tokens, convDim, convKernel int) ([]float32, []float32) {
	hist := convKernel - 1
	out := make([]float32, tokens*convDim)
	nextState := make([]float32, hist*convDim)
	copy(nextState, convState)

	for t := 0; t < tokens; t++ {
		for c := 0; c < convDim; c++ {
			sum := mixed[t*convDim+c] * convW[c*convKernel+hist]
			for k := 0; k < hist; k++ {
				sum += nextState[k*convDim+c] * convW[c*convKernel+k]
			}
			for k := 0; k+1 < hist; k++ {
				nextState[k*convDim+c] = nextState[(k+1)*convDim+c]
			}
			if hist > 0 {
				nextState[(hist-1)*convDim+c] = mixed[t*convDim+c]
			}
			out[t*convDim+c] = sum / (1.0 + float32(math.Exp(-float64(sum))))
		}
	}
	return out, nextState
}

func computeCosineSimilarity(a, b []float32) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		va := float64(a[i])
		vb := float64(b[i])
		dot += va * vb
		normA += va * va
		normB += vb * vb
	}
	if normA == 0 || normB == 0 {
		return 1.0
	}
	return dot / (math.Sqrt(normA) * math.Sqrt(normB))
}

func computeMaxAbsDelta(a, b []float32) float64 {
	var maxDelta float64
	for i := range a {
		d := math.Abs(float64(a[i] - b[i]))
		if d > maxDelta {
			maxDelta = d
		}
	}
	return maxDelta
}

// TestVulkanQwen35GDNConvTiledChannelTransposeFailClosed explicitly verifies fail-closed
// behavior with typed errors for:
// 1. Unaligned strides (strideBytes % 32 != 0) fail closed with *Qwen35GDNGeometryError and ErrVulkanInvalidGeometry.
// 2. Zero or negative tokens/convDim/kernel fail closed before execution with *Qwen35GDNGeometryError and ErrVulkanInvalidGeometry.
// 3. Nil tensors, nil buffer pointers, and host-resident tensors fail closed with *Qwen35GDNResidencyError and ErrVulkanInvalidGeometry.
func TestVulkanQwen35GDNConvTiledChannelTransposeFailClosed(t *testing.T) {
	// 1. Verify unaligned strides fail closed with typed errors
	t.Run("UnalignedStridesFailClosedTypedError", func(t *testing.T) {
		const validStride = 40960
		if !ValidateDeltaNet256BitBusAlignment(validStride) {
			t.Errorf("ValidateDeltaNet256BitBusAlignment(%d) = false, want true", validStride)
		}
		if ValidateDeltaNet256BitBusAlignment(validStride + 4) {
			t.Errorf("ValidateDeltaNet256BitBusAlignment(%d) = true, want false", validStride+4)
		}

		tokens := 4
		convDim := 65 // 65 * 4 = 260 bytes (not divisible by 32)
		kernel := 4

		_, _, _, concatErr := Tiled16ChannelTransposeConcat(make([]float32, tokens*convDim), make([]float32, convDim*kernel), tokens, convDim, kernel, nil)
		if concatErr == nil {
			t.Fatalf("expected error for unaligned stride, got nil")
		}
		var geomErr *Qwen35GDNGeometryError
		if !errors.As(concatErr, &geomErr) {
			t.Fatalf("expected *Qwen35GDNGeometryError, got %T: %v", concatErr, concatErr)
		}
		if !errors.Is(concatErr, ErrVulkanInvalidGeometry) {
			t.Fatalf("expected errors.Is(concatErr, ErrVulkanInvalidGeometry), got %v", concatErr)
		}
		if geomErr.Operand != "convDim" {
			t.Errorf("geomErr.Operand = %q, want %q", geomErr.Operand, "convDim")
		}

		if be, ok := Lookup("vulkan"); ok {
			if transposer, ok := be.(VulkanQwen35GDNConvTiledChannelTransposer); ok {
				dummy := Tensor{Dtype: F32}
				_, _, err := transposer.Qwen35GDNConvTiledChannelTranspose(dummy, dummy, dummy, tokens, convDim, kernel)
				if err == nil {
					t.Fatalf("transposer expected error for unaligned stride, got nil")
				}
				if !errors.As(err, &geomErr) || !errors.Is(err, ErrVulkanInvalidGeometry) {
					t.Fatalf("transposer expected typed *Qwen35GDNGeometryError, got %T: %v", err, err)
				}
			}
		}
	})

	// 2. Verify zero or negative dimensions fail closed before execution
	t.Run("ZeroOrNegativeDimensionsFailClosedBeforeExecution", func(t *testing.T) {
		dimCases := []struct {
			name    string
			tokens  int
			convDim int
			kernel  int
		}{
			{"ZeroTokens", 0, 64, 4},
			{"NegativeTokens", -1, 64, 4},
			{"ZeroConvDim", 4, 0, 4},
			{"NegativeConvDim", 4, -64, 4},
			{"ZeroKernel", 4, 64, 0},
			{"NegativeKernel", 4, 64, -1},
		}

		for _, tc := range dimCases {
			t.Run(tc.name, func(t *testing.T) {
				_, _, _, concatErr := Tiled16ChannelTransposeConcat(make([]float32, 256), make([]float32, 256), tc.tokens, tc.convDim, tc.kernel, nil)
				if concatErr == nil {
					t.Fatalf("expected error for %s, got nil", tc.name)
				}
				var geomErr *Qwen35GDNGeometryError
				if !errors.As(concatErr, &geomErr) {
					t.Fatalf("expected *Qwen35GDNGeometryError, got %T: %v", concatErr, concatErr)
				}
				if !errors.Is(concatErr, ErrVulkanInvalidGeometry) {
					t.Fatalf("expected errors.Is(concatErr, ErrVulkanInvalidGeometry), got %v", concatErr)
				}

				if be, ok := Lookup("vulkan"); ok {
					if transposer, ok := be.(VulkanQwen35GDNConvTiledChannelTransposer); ok {
						dummy := Tensor{Dtype: F32}
						out, nextState, err := transposer.Qwen35GDNConvTiledChannelTranspose(dummy, dummy, dummy, tc.tokens, tc.convDim, tc.kernel)
						if err == nil {
							t.Fatalf("transposer expected error for %s, got nil", tc.name)
						}
						if !errors.As(err, &geomErr) || !errors.Is(err, ErrVulkanInvalidGeometry) {
							t.Fatalf("transposer expected typed *Qwen35GDNGeometryError, got %T: %v", err, err)
						}
						if out.buf != nil || nextState.buf != nil {
							t.Errorf("fail-closed must return zero tensors")
						}
					}
				}
			})
		}
	})

	// 3. Verify nil tensors and non-resident tensors fail closed with typed errors
	t.Run("NilAndNonResidentTensorsFailClosedTypedError", func(t *testing.T) {
		if be, ok := Lookup("vulkan"); ok {
			if transposer, ok := be.(VulkanQwen35GDNConvTiledChannelTransposer); ok {
				tokens := 4
				convDim := 64
				kernel := 4
				hist := kernel - 1

				c := cpu()
				hostMixed := NewF32(c, []int{tokens, convDim}, make([]float32, tokens*convDim))
				hostConv := NewF32(c, []int{convDim, kernel}, make([]float32, convDim*kernel))
				hostState := NewF32(c, []int{hist, convDim}, make([]float32, hist*convDim))
				nilTensor := Tensor{}

				resCases := []struct {
					name   string
					mixed  Tensor
					conv1D Tensor
					state  Tensor
				}{
					{"NilMixed", nilTensor, hostConv, hostState},
					{"HostMixed", hostMixed, hostConv, hostState},
					{"NilConv1D", hostMixed, nilTensor, hostState},
					{"NilState", hostMixed, hostConv, nilTensor},
				}

				for _, rc := range resCases {
					t.Run(rc.name, func(t *testing.T) {
						out, nextState, err := transposer.Qwen35GDNConvTiledChannelTranspose(rc.mixed, rc.conv1D, rc.state, tokens, convDim, kernel)
						if err == nil {
							t.Fatalf("expected error for %s, got nil", rc.name)
						}
						var resErr *Qwen35GDNResidencyError
						var geomErr *Qwen35GDNGeometryError
						if !errors.As(err, &resErr) && !errors.As(err, &geomErr) {
							t.Fatalf("expected *Qwen35GDNResidencyError or *Qwen35GDNGeometryError, got %T: %v", err, err)
						}
						if !errors.Is(err, ErrVulkanInvalidGeometry) {
							t.Fatalf("expected errors.Is(err, ErrVulkanInvalidGeometry), got %v", err)
						}
						if out.buf != nil || nextState.buf != nil {
							t.Errorf("fail-closed must return zero tensors")
						}
					})
				}
			}
		}
	})
}
