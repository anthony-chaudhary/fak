package nativeperf

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
)

// fak-test:runtime fast est=10ms lane=default
func TestRooflineExplicitPolicy(t *testing.T) {
	// These are synthetic arithmetic fixtures, not hardware bandwidth claims.
	halo := LegacyStrixHaloRooflinePolicy()
	measured := halo
	measured.DenominatorKind = RooflineMeasuredCeiling
	other := measured
	other.TargetDevice, other.DeviceAliases = "synthetic-nvidia-device", nil
	other.MinimumAttainmentRatio, other.MinimumLogitCosineSimilarity = 0.75, 0.99
	fixture := func(p RooflinePolicy) *BenchmarkReceipt {
		return &BenchmarkReceipt{
			Device: p.TargetDevice, ModelArchitecture: "qwen38",
			BandwidthMetric: p.Metric, BandwidthUnits: p.Units, BandwidthScope: p.Scope,
			RooflineDenominator: &RooflineDenominator{
				Value: 100, Kind: p.DenominatorKind, TargetDevice: p.TargetDevice,
				Metric: p.Metric, Units: p.Units, Scope: p.Scope,
			},
			AchievedBandwidthGBps: 80, LogitCosineSimilarity: 0.999948,
			ExecutionTimeMs: 10,
			Simulated:       false, ProofToken: "fak-proof:physical:sha256:0123456789abcdef",
		}
	}
	type testCase struct {
		name      string
		policy    RooflinePolicy
		edit      func(*BenchmarkReceipt)
		legacy    bool
		json      string
		wantErr   error
		decodeErr bool
		wantRatio float64
	}
	cases := []testCase{
		{name: "full theoretical ceiling", policy: halo, wantRatio: 0.8},
		{name: "full measured ceiling", policy: measured, wantRatio: 0.8},
		{name: "second explicit device and thresholds", policy: other, edit: func(r *BenchmarkReceipt) {
			r.AchievedBandwidthGBps, r.LogitCosineSimilarity = 75, 0.995
		}, wantRatio: 0.75},
		{name: "64 percent cannot pass full ceiling", policy: halo, edit: func(r *BenchmarkReceipt) {
			r.AchievedBandwidthGBps, r.Target80PctBandwidthGBps = 64, 80
		}, wantErr: ErrSubRooflineAttainment},
		{name: "threshold is not full ceiling", policy: halo, edit: func(r *BenchmarkReceipt) {
			r.RooflineDenominator = nil
			r.AchievedBandwidthGBps, r.Target80PctBandwidthGBps = 64, 80
		}, wantErr: ErrMissingDenominator},
		{name: "legacy threshold is not full ceiling", policy: halo, legacy: true, edit: func(r *BenchmarkReceipt) {
			r.RooflineDenominator = nil
			r.AchievedBandwidthGBps, r.Target80PctBandwidthGBps = 64, 80
		}, wantErr: ErrMissingDenominator},
		{name: "legacy full ceiling retains exact floor", policy: halo, legacy: true, edit: func(r *BenchmarkReceipt) {
			r.RooflineDenominator, r.TheoreticalPeakBandwidthGBps = nil, 100
			r.BandwidthMetric, r.BandwidthUnits, r.BandwidthScope = "", "", ""
		}, wantRatio: 0.8},
		{name: "legacy measured cannot enter theoretical packet", policy: measured, legacy: true, wantErr: ErrIncompatibleDenominator},
		{name: "legacy device substrings refused", policy: halo, legacy: true, edit: func(r *BenchmarkReceipt) { r.Device = "not-gfx1151" }, wantErr: ErrMismatchedTargetDevice},
		{name: "conflicting target device", policy: halo, edit: func(r *BenchmarkReceipt) { r.TargetDevice = other.TargetDevice }, wantErr: ErrMismatchedTargetDevice},
		{name: "other device needs its own policy", policy: halo, edit: func(r *BenchmarkReceipt) { r.Device = other.TargetDevice }, wantErr: ErrMismatchedTargetDevice},
		{name: "denominator device mismatch", policy: halo, edit: func(r *BenchmarkReceipt) { r.RooflineDenominator.TargetDevice = other.TargetDevice }, wantErr: ErrIncompatibleDenominator},
		{name: "denominator metric mismatch", policy: halo, edit: func(r *BenchmarkReceipt) { r.RooflineDenominator.Metric = "tokens_per_second" }, wantErr: ErrIncompatibleDenominator},
		{name: "denominator units mismatch", policy: halo, edit: func(r *BenchmarkReceipt) { r.RooflineDenominator.Units = "Gb/s" }, wantErr: ErrIncompatibleDenominator},
		{name: "denominator scope mismatch", policy: halo, edit: func(r *BenchmarkReceipt) { r.RooflineDenominator.Scope = "device-cache" }, wantErr: ErrIncompatibleDenominator},
		{name: "achieved metric mismatch", policy: halo, edit: func(r *BenchmarkReceipt) { r.BandwidthMetric = "tokens_per_second" }, wantErr: ErrIncompatibleDenominator},
		{name: "achieved units mismatch", policy: halo, edit: func(r *BenchmarkReceipt) { r.BandwidthUnits = "GiB/s" }, wantErr: ErrIncompatibleDenominator},
		{name: "achieved scope mismatch", policy: halo, edit: func(r *BenchmarkReceipt) { r.BandwidthScope = "host-dram" }, wantErr: ErrIncompatibleDenominator},
		{name: "missing dimensions are not inferred", policy: halo, edit: func(r *BenchmarkReceipt) { r.BandwidthScope = "" }, wantErr: ErrIncompatibleDenominator},
		{name: "threshold kind refused", policy: halo, edit: func(r *BenchmarkReceipt) { r.RooflineDenominator.Kind = "target" }, wantErr: ErrIncompatibleDenominator},
		{name: "measured is not theoretical", policy: halo, edit: func(r *BenchmarkReceipt) { r.RooflineDenominator.Kind = RooflineMeasuredCeiling }, wantErr: ErrIncompatibleDenominator},
		{name: "explicit plus legacy denominator ambiguous", policy: halo, edit: func(r *BenchmarkReceipt) { r.TheoreticalPeakBandwidthGBps = 100 }, wantErr: ErrIncompatibleDenominator},
		{name: "two flat denominators ambiguous", policy: halo, edit: func(r *BenchmarkReceipt) {
			r.RooflineDenominator = nil
			r.TheoreticalPeakBandwidthGBps, r.MeasuredPeakBandwidthGBps = 100, 100
		}, wantErr: ErrIncompatibleDenominator},
		{name: "finite inputs cannot produce infinite ratio", policy: halo, edit: func(r *BenchmarkReceipt) { r.RooflineDenominator.Value = math.SmallestNonzeroFloat64 }, wantErr: ErrInvalidMetrics},
		{name: "numerical floor retained", policy: halo, edit: func(r *BenchmarkReceipt) { r.LogitCosineSimilarity = 0.99985 }, wantErr: ErrLogitDivergence},
		{name: "nested measured preserves provenance", policy: measured, json: `{"device":"gfx1151","model_architecture":"qwen38","bandwidth_metric":"memory_bandwidth","bandwidth_units":"GB/s","bandwidth_scope":"device-dram","roofline_attainment":{"measured_roofline":100,"useful_throughput":80},"logit_cosine_similarity":0.999948,"execution_time_ms":10,"proof_token":"fak-proof:physical:sha256:0123456789abcdef"}`, wantRatio: 0.8},
		{name: "nested measured fails legacy packet", policy: halo, legacy: true, json: `{"device":"gfx1151","model_architecture":"qwen38","roofline_attainment":{"measured_roofline":100,"useful_throughput":80},"logit_cosine_similarity":0.999948,"execution_time_ms":10,"proof_token":"fak-proof:physical:sha256:0123456789abcdef"}`, wantErr: ErrIncompatibleDenominator},
		{name: "nested full theoretical remains supported", policy: halo, legacy: true, json: `{"hardware":{"target_isa":"gfx1151","peak_dram_bandwidth_gbps":100},"workload":{"model":"qwen38"},"roofline_attainment":{"useful_throughput":80},"logit_cosine_similarity":0.999948,"execution_time_ms":10,"proof_token":"fak-proof:physical:sha256:0123456789abcdef"}`, wantRatio: 0.8},
		{name: "nested negative ceiling retained for refusal", policy: halo, legacy: true, json: `{"device":"gfx1151","model_architecture":"qwen38","hardware":{"peak_dram_bandwidth_gbps":-1},"achieved_bandwidth_gbps":80,"logit_cosine_similarity":0.999948,"execution_time_ms":10,"proof_token":"fak-proof:physical:sha256:0123456789abcdef"}`, wantErr: ErrMissingDenominator},
		{name: "nested zero flat ceiling cannot be replaced", policy: halo, json: `{"theoretical_peak_bandwidth_gbps":0,"hardware":{"peak_dram_bandwidth_gbps":100}}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "nested device mismatch refused", policy: halo, json: `{"device":"gfx1151","hardware":{"target_isa":"synthetic-nvidia-device","peak_dram_bandwidth_gbps":100}}`, wantErr: ErrMismatchedTargetDevice, decodeErr: true},
		{name: "nested measured and theoretical ambiguous", policy: halo, legacy: true, json: `{"device":"gfx1151","model_architecture":"qwen38","hardware":{"peak_dram_bandwidth_gbps":100},"roofline_attainment":{"measured_roofline":80,"useful_throughput":80},"logit_cosine_similarity":0.999948,"execution_time_ms":10,"proof_token":"fak-proof:physical:sha256:0123456789abcdef"}`, wantErr: ErrIncompatibleDenominator},
		{name: "duplicate ceiling cannot discount denominator", policy: halo, json: `{"device":"gfx1151","model_architecture":"qwen38","theoretical_peak_bandwidth_gbps":100,"theoretical_peak_bandwidth_gbps":80,"achieved_bandwidth_gbps":64,"logit_cosine_similarity":0.999948}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "case variant ceiling duplicate", policy: halo, json: `{"theoretical_peak_bandwidth_gbps":100,"THEORETICAL_PEAK_BANDWIDTH_GBPS":80}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "escaped ceiling duplicate", policy: halo, json: `{"theoretical_peak_bandwidth_gbps":100,"theoretical_peak_bandwidth_\u0067bps":80}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "typed denominator duplicate value", policy: halo, json: `{"roofline_denominator":{"value":100,"value":80}}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "typed denominator duplicate kind", policy: halo, json: `{"roofline_denominator":{"kind":"measured","KIND":"theoretical"}}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "nested hardware duplicate ceiling", policy: halo, json: `{"hardware":{"peak_dram_bandwidth_gbps":100,"PEAK_DRAM_BANDWIDTH_GBPS":80}}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "nested measured duplicate ceiling", policy: measured, json: `{"roofline_attainment":{"measured_roofline":100,"MEASURED_ROOFLINE":80}}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "conflicting achieved bandwidth refused", policy: halo, json: `{"theoretical_peak_bandwidth_gbps":100,"achieved_bandwidth_gbps":80,"roofline_attainment":{"useful_throughput":64}}`, wantErr: ErrInvalidMetrics, decodeErr: true},
		{name: "conflicting logit similarity refused", policy: halo, json: `{"logit_cosine_similarity":0.999948,"numerical_parity":{"logit_cosine_similarity":0.9}}`, wantErr: ErrInvalidMetrics, decodeErr: true},
		{name: "opaque metadata contents unchanged", policy: halo, legacy: true, json: `{"device":"gfx1151","model_architecture":"qwen38","theoretical_peak_bandwidth_gbps":100,"achieved_bandwidth_gbps":80,"logit_cosine_similarity":0.999948,"execution_time_ms":10,"proof_token":"fak-proof:physical:sha256:0123456789abcdef","metadata":{"value":100,"value":80}}`, wantRatio: 0.8},

		{name: "nested conflicting theoretical ceiling", policy: halo, json: `{"theoretical_peak_bandwidth_gbps":100,"hardware":{"peak_dram_bandwidth_gbps":80}}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
		{name: "nested conflicting measured ceiling", policy: measured, json: `{"measured_peak_bandwidth_gbps":100,"roofline_attainment":{"measured_roofline":80}}`, wantErr: ErrIncompatibleDenominator, decodeErr: true},
	}
	for _, value := range []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		cases = append(cases,
			testCase{name: "invalid ceiling " + fmt.Sprint(value), policy: halo, edit: func(r *BenchmarkReceipt) { r.RooflineDenominator.Value = value }, wantErr: ErrMissingDenominator},
			testCase{name: "invalid achieved " + fmt.Sprint(value), policy: halo, edit: func(r *BenchmarkReceipt) { r.AchievedBandwidthGBps = value }, wantErr: ErrMissingDenominator})
	}
	for _, value := range []float64{0, -1, 1.01, math.NaN(), math.Inf(1)} {
		invalidRatio, invalidSimilarity := halo, halo
		invalidRatio.MinimumAttainmentRatio = value
		invalidSimilarity.MinimumLogitCosineSimilarity = value
		cases = append(cases,
			testCase{name: "invalid policy attainment " + fmt.Sprint(value), policy: invalidRatio, wantErr: ErrInvalidRooflinePolicy},
			testCase{name: "invalid policy similarity " + fmt.Sprint(value), policy: invalidSimilarity, wantErr: ErrInvalidRooflinePolicy})
	}
	for name, edit := range map[string]func(*RooflinePolicy){
		"device": func(p *RooflinePolicy) { p.TargetDevice = "" },
		"scope":  func(p *RooflinePolicy) { p.Scope = "" },
		"metric": func(p *RooflinePolicy) { p.Metric = "tokens_per_second" },
		"units":  func(p *RooflinePolicy) { p.Units = "Gb/s" },
		"kind":   func(p *RooflinePolicy) { p.DenominatorKind = "target" },
	} {
		invalid := halo
		edit(&invalid)
		cases = append(cases, testCase{name: "invalid policy " + name, policy: invalid, wantErr: ErrInvalidRooflinePolicy})
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			r := fixture(tc.policy)
			if tc.json != "" {
				// Reusing a receipt must not retain stale full ceilings from prior JSON.
				err := json.Unmarshal([]byte(tc.json), r)
				if tc.decodeErr {
					if !errors.Is(err, tc.wantErr) {
						t.Fatalf("decode error = %v, want %v", err, tc.wantErr)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
			}
			if tc.edit != nil {
				tc.edit(r)
			}
			var res *VerificationResult
			var err error
			if tc.legacy {
				res, err = ValidateRooflineAttainment(r)
			} else {
				res, err = ValidateRooflineAttainmentWithPolicy(r, tc.policy)
			}
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("error = %v, want %v", err, tc.wantErr)
			}
			if tc.wantErr != nil {
				if res != nil && res.Clean() {
					t.Fatal("invalid receipt passed")
				}
				if tc.legacy {
					if _, err := GenerateReproducibilityPacket(r); err == nil {
						t.Fatal("legacy packet accepted rejected receipt")
					}
				}
				return
			}
			if !res.Clean() || res.AttainmentRatio != tc.wantRatio {
				t.Fatalf("unexpected result: %+v", res)
			}
			if res.RooflineDenominator == nil || res.RooflineDenominator.Kind != tc.policy.DenominatorKind || res.RooflineDenominator.Value != 100 {
				t.Fatalf("lost denominator provenance: %+v", res)
			}
			if tc.policy.DenominatorKind == RooflineMeasuredCeiling {
				if res.TheoreticalPeakBandwidthGBps != 0 || res.MeasuredPeakBandwidthGBps != 100 {
					t.Fatal("measured ceiling relabeled theoretical")
				}
			} else if res.TheoreticalPeakBandwidthGBps != 100 || res.MeasuredPeakBandwidthGBps != 0 {
				t.Fatal("theoretical ceiling relabeled measured")
			}
			if tc.legacy {
				packet, err := GenerateReproducibilityPacket(r)
				if err != nil {
					t.Fatal(err)
				}
				if packet.Attainment.TheoreticalPeakBandwidthGBps != 100 || packet.Attainment.FloorThresholdRatio != 0.8 {
					t.Fatalf("legacy packet changed its full ceiling or threshold: %+v", packet.Attainment)
				}
			}
		})
	}
}

// validTestReceipt returns a pristine valid benchmark receipt for testing.
func validTestReceipt() *BenchmarkReceipt {
	return &BenchmarkReceipt{
		ReceiptID:                    "rcpt-strix-valid-001",
		Device:                       "gfx1151",
		ModelArchitecture:            "qwen38",
		TheoreticalPeakBandwidthGBps: 273.056,
		AchievedBandwidthGBps:        225.0, // 225.0 / 273.056 = 0.8240 (82.40% >= 80%)
		LogitCosineSimilarity:        0.999948,
		Simulated:                    false,
		ExecutionTimeMs:              12.45,
		TokensPerSecond:              184.10,
		ProofToken:                   "fak-proof:physical:sha256:0123456789abcdef",
		PromptTokens:                 512,
		DecodeTokens:                 128,
		TotalTokens:                  640,
		PeakMemoryBytes:              8 * 1024 * 1024 * 1024,
		Timestamp:                    "2026-09-05T08:00:00Z",
		GitRevision:                  "c5a3b411f",
		Environment: map[string]string{
			"OS":       "linux",
			"ROCM_REV": "7.14.0",
		},
		Metadata: map[string]any{
			"cu_count": 40,
			"backend":  "vulkan",
		},
	}
}

// TestValidateRooflineAttainment_ValidPassesWithCleanStatus verifies valid receipt passes with exit status clean.
func TestValidateRooflineAttainment_ValidPassesWithCleanStatus(t *testing.T) {
	receipt := validTestReceipt()

	res, err := ValidateRooflineAttainment(receipt)
	if err != nil {
		t.Fatalf("expected ValidateRooflineAttainment to pass, got error: %v", err)
	}
	if res == nil {
		t.Fatalf("expected non-nil VerificationResult")
	}
	if !res.Passed {
		t.Fatalf("expected res.Passed to be true, got false with violations: %v", res.Violations)
	}
	if !res.Clean() {
		t.Fatalf("expected res.Clean() to be true")
	}
	if len(res.Violations) != 0 {
		t.Errorf("expected 0 violations, got %d: %v", len(res.Violations), res.Violations)
	}
	if res.AttainmentRatio < MinimumRooflineAttainmentRatio {
		t.Errorf("attainment ratio %.4f < 0.80", res.AttainmentRatio)
	}
	if res.LogitCosineSimilarity < MinimumLogitCosineSimilarity {
		t.Errorf("logit cosine similarity %.6f < 0.999900", res.LogitCosineSimilarity)
	}

	// Simulated run must be barred from passing physical attainment validation even with a proof token
	simReceipt := validTestReceipt()
	simReceipt.Simulated = true
	simReceipt.ProofToken = "fak-proof:simulated:sha256:7e78da5d7e3ae28d"
	simRes, simErr := ValidateRooflineAttainment(simReceipt)
	if !errors.Is(simErr, ErrSimulatedNotPhysical) || simRes == nil || simRes.Passed {
		t.Fatalf("expected simulated receipt to be barred from Passed physical evidence: res=%+v err=%v", simRes, simErr)
	}
}

// TestValidateRooflineAttainment_FourNegativeFixtures verifies the 4 mandatory negative rejection fixtures.
func TestValidateRooflineAttainment_FourNegativeFixtures(t *testing.T) {
	// Negative Fixture 1: sub-80% attainment fails
	t.Run("sub-80% attainment fails", func(t *testing.T) {
		r := validTestReceipt()
		// 180.0 / 273.056 = ~0.6592 (< 0.80)
		r.AchievedBandwidthGBps = 180.0

		res, err := ValidateRooflineAttainment(r)
		if err == nil {
			t.Fatalf("expected error for sub-80%% attainment, got nil")
		}
		if res == nil || res.Passed {
			t.Fatalf("expected res.Passed to be false")
		}
		if !errors.Is(err, ErrSub80PercentAttainment) {
			t.Errorf("expected ErrSub80PercentAttainment, got %v", err)
		}
		if !strings.Contains(err.Error(), "below strict 80% acceptance gate") {
			t.Errorf("expected error message to mention 80%% acceptance gate, got: %s", err.Error())
		}
	})

	// Negative Fixture 2: logit divergence fails
	t.Run("logit divergence fails", func(t *testing.T) {
		r := validTestReceipt()
		r.LogitCosineSimilarity = 0.999850 // < 0.999900

		res, err := ValidateRooflineAttainment(r)
		if err == nil {
			t.Fatalf("expected error for logit divergence, got nil")
		}
		if res == nil || res.Passed {
			t.Fatalf("expected res.Passed to be false")
		}
		if !errors.Is(err, ErrLogitDivergence) {
			t.Errorf("expected ErrLogitDivergence, got %v", err)
		}
		if !strings.Contains(err.Error(), "below numerical accuracy gate") {
			t.Errorf("expected error message to mention numerical accuracy gate, got: %s", err.Error())
		}
	})

	// Negative Fixture 3: simulated run without proof fails
	t.Run("simulated run without proof fails", func(t *testing.T) {
		r := validTestReceipt()
		r.Simulated = true
		r.ProofToken = ""
		r.Signature = ""

		res, err := ValidateRooflineAttainment(r)
		if err == nil {
			t.Fatalf("expected error for simulated run without proof, got nil")
		}
		if res == nil || res.Passed {
			t.Fatalf("expected res.Passed to be false")
		}
		if !errors.Is(err, ErrSimulatedWithoutProof) {
			t.Errorf("expected ErrSimulatedWithoutProof, got %v", err)
		}
		if !strings.Contains(err.Error(), "simulated-only run without proof token or signature") {
			t.Errorf("expected error message to mention proof token, got: %s", err.Error())
		}
	})

	// Negative Fixture 4: missing denominator fails
	t.Run("missing denominator fails", func(t *testing.T) {
		r := validTestReceipt()
		r.TheoreticalPeakBandwidthGBps = 0.0 // Missing denominator

		res, err := ValidateRooflineAttainment(r)
		if err == nil {
			t.Fatalf("expected error for missing denominator, got nil")
		}
		if res == nil || res.Passed {
			t.Fatalf("expected res.Passed to be false")
		}
		if !errors.Is(err, ErrMissingDenominator) {
			t.Errorf("expected ErrMissingDenominator, got %v", err)
		}
		if !strings.Contains(err.Error(), "missing denominator") {
			t.Errorf("expected error message to mention missing denominator, got: %s", err.Error())
		}
	})
}

// TestValidateRooflineAttainment_AdditionalRejectionCriteria verifies supplementary safety invariants.
func TestValidateRooflineAttainment_AdditionalRejectionCriteria(t *testing.T) {
	t.Run("zero achieved bandwidth fails", func(t *testing.T) {
		r := validTestReceipt()
		r.AchievedBandwidthGBps = 0.0
		res, err := ValidateRooflineAttainment(r)
		if err == nil {
			t.Fatal("expected error for zero achieved bandwidth")
		}
		if res.Passed {
			t.Fatal("expected res.Passed to be false")
		}
	})

	t.Run("mismatched target device fails", func(t *testing.T) {
		r := validTestReceipt()
		r.Device = "nvidia-h100-sxm5"
		res, err := ValidateRooflineAttainment(r)
		if err == nil {
			t.Fatal("expected error for mismatched target device")
		}
		if res.Passed {
			t.Fatal("expected res.Passed to be false")
		}
		if !errors.Is(err, ErrMismatchedTargetDevice) {
			t.Errorf("expected ErrMismatchedTargetDevice, got %v", err)
		}
	})

	t.Run("missing or invalid model architecture fails", func(t *testing.T) {
		r := validTestReceipt()
		r.ModelArchitecture = ""
		res, err := ValidateRooflineAttainment(r)
		if err == nil {
			t.Fatal("expected error for empty model architecture")
		}
		if res.Passed {
			t.Fatal("expected res.Passed to be false")
		}
		if !errors.Is(err, ErrMismatchedModelArch) {
			t.Errorf("expected ErrMismatchedModelArch, got %v", err)
		}

		r.ModelArchitecture = "unknown"
		_, err2 := ValidateRooflineAttainment(r)
		if err2 == nil || !errors.Is(err2, ErrMismatchedModelArch) {
			t.Errorf("expected ErrMismatchedModelArch for unknown model, got %v", err2)
		}
	})

	t.Run("negative timing or counter metrics fails", func(t *testing.T) {
		r := validTestReceipt()
		r.ExecutionTimeMs = -10.0
		res, err := ValidateRooflineAttainment(r)
		if err == nil {
			t.Fatal("expected error for negative execution time")
		}
		if res.Passed {
			t.Fatal("expected res.Passed to be false")
		}
		if !errors.Is(err, ErrInvalidMetrics) {
			t.Errorf("expected ErrInvalidMetrics, got %v", err)
		}

		r2 := validTestReceipt()
		r2.TokensPerSecond = -5.0
		_, errTokens := ValidateRooflineAttainment(r2)
		if errTokens == nil || !errors.Is(errTokens, ErrInvalidMetrics) {
			t.Errorf("expected ErrInvalidMetrics for negative tokens per second, got %v", errTokens)
		}

		r3 := validTestReceipt()
		r3.PromptTokens = -1
		_, errCount := ValidateRooflineAttainment(r3)
		if errCount == nil || !errors.Is(errCount, ErrInvalidMetrics) {
			t.Errorf("expected ErrInvalidMetrics for negative token count, got %v", errCount)
		}
	})

	t.Run("zero execution time or unstructured proof token fails", func(t *testing.T) {
		rZeroExec := validTestReceipt()
		rZeroExec.ExecutionTimeMs = 0
		if res, err := ValidateRooflineAttainment(rZeroExec); !errors.Is(err, ErrInvalidMetrics) || res == nil || res.Passed {
			t.Fatalf("expected ErrInvalidMetrics for ExecutionTimeMs=0 with positive throughput, got res=%+v err=%v", res, err)
		}

		for _, badToken := range []string{"", "synthetic", "fak-proof:incomplete"} {
			rBadProof := validTestReceipt()
			rBadProof.ProofToken = badToken
			if res, err := ValidateRooflineAttainment(rBadProof); !errors.Is(err, ErrMissingProofToken) || res == nil || res.Passed {
				t.Fatalf("expected ErrMissingProofToken for ProofToken=%q, got res=%+v err=%v", badToken, res, err)
			}
		}
	})

	t.Run("nil receipt returns ErrNilReceipt", func(t *testing.T) {
		res, err := ValidateRooflineAttainment(nil)
		if !errors.Is(err, ErrNilReceipt) {
			t.Fatalf("expected ErrNilReceipt, got %v", err)
		}
		if res != nil {
			t.Fatalf("expected nil result for nil receipt")
		}
	})
}

// TestReproducibilityPacket_GenerationAndChecksumDeterminism verifies packet generation,
// schema compliance, deterministic checksums, and tamper detection.
func TestReproducibilityPacket_GenerationAndChecksumDeterminism(t *testing.T) {
	receipt := validTestReceipt()

	// 1. Generation from valid receipt
	p1, err := GenerateReproducibilityPacket(receipt)
	if err != nil {
		t.Fatalf("GenerateReproducibilityPacket failed: %v", err)
	}
	if p1 == nil {
		t.Fatalf("expected non-nil ReproducibilityPacket")
	}
	if p1.Schema != ReproducibilityPacketSchema {
		t.Errorf("schema = %q, want %q", p1.Schema, ReproducibilityPacketSchema)
	}
	if p1.AttainmentRatio < MinimumRooflineAttainmentRatio {
		t.Errorf("attainment ratio = %.4f, want >= 0.80", p1.AttainmentRatio)
	}
	if !p1.Attainment.GatePassed {
		t.Errorf("expected attainment gate to pass")
	}
	if !p1.NumericalAccuracy.GatePassed {
		t.Errorf("expected numerical accuracy gate to pass")
	}
	if p1.Checksum == "" {
		t.Fatalf("expected non-empty packet Checksum")
	}

	// Verify checksum integrity
	if err := p1.VerifyChecksum(); err != nil {
		t.Fatalf("p1.VerifyChecksum() failed: %v", err)
	}

	// 2. Determinism: generating from identical receipt produces identical packet and checksum
	p2, err := GenerateReproducibilityPacket(receipt)
	if err != nil {
		t.Fatalf("second GenerateReproducibilityPacket failed: %v", err)
	}
	if p1.Checksum != p2.Checksum {
		t.Fatalf("checksum indeterminism detected: p1=%s, p2=%s", p1.Checksum, p2.Checksum)
	}

	json1, err := p1.JSON()
	if err != nil {
		t.Fatalf("failed to serialize p1 JSON: %v", err)
	}
	json2, err := p2.JSON()
	if err != nil {
		t.Fatalf("failed to serialize p2 JSON: %v", err)
	}
	if string(json1) != string(json2) {
		t.Fatalf("JSON serialization indeterminism detected:\np1:\n%s\np2:\n%s", string(json1), string(json2))
	}

	// 3. Tamper detection: mutating any field in the packet causes checksum verification to fail
	tampered := *p1
	tampered.AttainmentRatio = 0.50
	if err := tampered.VerifyChecksum(); err == nil {
		t.Fatalf("expected VerifyChecksum to fail on tampered packet, got nil")
	}

	// 4. Scrubbing audit: verify private credentials, paths, and host details are scrubbed
	dirtyReceipt := validTestReceipt()
	dirtyReceipt.Environment["SECRET_KEY"] = "sk-ant-api03-abcdef1234567890abcdef1234567890"
	dirtyReceipt.Environment["USER_PROFILE_PATH"] = `C:\Users\devuser\secret\keys`
	dirtyReceipt.Environment["SAFE_FLAG"] = "enabled"
	dirtyReceipt.Metadata["run_path"] = `/home/` + "operator-x/private/bench"
	dirtyReceipt.GitRevision = `c5a3b411f-C:\Users\devuser\repo`

	scrubbedPacket, err := GenerateReproducibilityPacket(dirtyReceipt)
	if err != nil {
		t.Fatalf("failed to generate packet with dirty receipt: %v", err)
	}

	rawScrubbed, err := scrubbedPacket.JSON()
	if err != nil {
		t.Fatalf("failed to serialize scrubbed packet: %v", err)
	}
	scrubbedStr := string(rawScrubbed)

	// Check that secrets and user paths are absent
	if strings.Contains(scrubbedStr, `C:\Users\`) || strings.Contains(scrubbedStr, `C:/Users/`) {
		t.Errorf("scrubbed packet leaked Windows user path:\n%s", scrubbedStr)
	}
	if strings.Contains(scrubbedStr, `/home/operator-x`) {
		t.Errorf("scrubbed packet leaked Unix user path:\n%s", scrubbedStr)
	}
	if strings.Contains(scrubbedStr, "sk-ant-") {
		t.Errorf("scrubbed packet leaked secret key:\n%s", scrubbedStr)
	}
	if !scrubbedPacket.Provenance.Scrubbed {
		t.Errorf("expected Provenance.Scrubbed to be true")
	}

	// 5. Witness writing to directory
	tmpDir := t.TempDir()
	outPath, err := scrubbedPacket.WriteWitness(tmpDir)
	if err != nil {
		t.Fatalf("WriteWitness failed: %v", err)
	}
	if _, err := os.Stat(outPath); err != nil {
		t.Fatalf("witness file was not written: %v", err)
	}

	// Verify the written file round-trips cleanly
	writtenBytes, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatalf("failed to read witness file: %v", err)
	}
	var roundTrip ReproducibilityPacket
	if err := json.Unmarshal(writtenBytes, &roundTrip); err != nil {
		t.Fatalf("failed to unmarshal written witness: %v", err)
	}
	if err := roundTrip.VerifyChecksum(); err != nil {
		t.Fatalf("written witness failed checksum verification: %v", err)
	}
}

// TestGenerateReproducibilityPacket_RejectsInvalidReceipt verifies generator refuses invalid inputs.
func TestGenerateReproducibilityPacket_RejectsInvalidReceipt(t *testing.T) {
	// Sub-80% receipt rejected by packet generator
	badReceipt := validTestReceipt()
	badReceipt.AchievedBandwidthGBps = 150.0 // sub-80%

	_, err := GenerateReproducibilityPacket(badReceipt)
	if err == nil {
		t.Fatal("expected GenerateReproducibilityPacket to reject sub-80% receipt")
	}

	// Nil receipt rejected
	_, errNil := GenerateReproducibilityPacket(nil)
	if !errors.Is(errNil, ErrNilReceipt) {
		t.Fatalf("expected ErrNilReceipt, got %v", errNil)
	}
}
