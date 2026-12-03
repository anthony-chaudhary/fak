package ggufload

import (
	"errors"
	"io"
	"math"
	"reflect"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func mustEqualPreflight(t *testing.T, label string, got, want ModelPreflight) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%s: ModelPreflight mismatch:\n got: %+v\nwant: %+v", label, got, want)
	}
}

func mustEqualEstimate(t *testing.T, label string, got, want preflightEstimate) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("%s: preflightEstimate mismatch:\n got: %+v\nwant: %+v", label, got, want)
	}
}

// fak-test:runtime fast est=500ms lane=default
func TestPreflightStoragePlanMatchesLegacyVulkanEquivalenceAndRefusals(t *testing.T) {
	t.Setenv("FAK_GGUF_LOAD_WORKERS", "2")

	denseWS := mixedVulkanWeightSource(t)
	qwen35WS := mixedVulkanQwen35WeightSource(t)
	streamedWS, streamedReader := streamedPreflightFixture(t)

	const (
		ring  = int64(1 << 20)
		dense = int64(1 << 20)
	)
	vkDiscrete := dualCapacityBackend{
		capBackend: capBackend{total: 64 << 20, free: 64 << 20, known: true},
		hostTotal:  64 << 20, hostFree: 64 << 20, hostKnown: true,
		name: "vulkan", tier: "discrete:test",
	}
	vkIntegratedBig := dualCapacityBackend{
		capBackend: capBackend{total: 8 << 30, free: 8 << 30, known: true},
		hostTotal:  8 << 30, hostFree: 8 << 30, hostKnown: true,
		name: "vulkan", tier: "integrated:test-apu",
	}

	// Probe dense and streamed demands to construct tight below-budget refusal boundaries.
	denseProbe := BuildModelPreflight(PreflightInput{Source: denseWS, Backend: vkDiscrete, VulkanMixedQ4K: true})
	if denseProbe.Verdict != PreflightReady {
		t.Fatalf("dense probe failed: %+v", denseProbe)
	}
	denseHost := denseProbe.EstHostResidentBytes + denseProbe.EstLoadStagingBytes
	denseDevice := denseProbe.EstDeviceResidentBytes
	denseShared := max(denseHost, denseDevice) + (denseProbe.EstLoadBytes-max(denseHost, denseDevice))/2

	streamedProbe := BuildModelPreflight(streamedPreflightInput(streamedWS, ring, dense))
	if streamedProbe.Verdict != PreflightReady {
		t.Fatalf("streamed probe failed: %+v", streamedProbe)
	}
	streamedHost := streamedProbe.EstHostResidentBytes + streamedProbe.EstLoadStagingBytes
	streamedDevice := streamedProbe.EstDeviceResidentBytes
	streamedShared := max(streamedHost, streamedDevice) + min(streamedHost, streamedDevice)/2

	cases := []struct {
		name        string
		legacy      PreflightInput
		plan        PreflightStoragePlan
		wantVerdict string
		wantScope   string
	}{
		{
			name: "dense_mixed_resident_ready",
			legacy: PreflightInput{
				Source: denseWS, Backend: vkDiscrete, Headroom: 0.15, VulkanMixedQ4K: true,
			},
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
			wantVerdict: PreflightReady,
		},
		{
			name: "dense_mixed_streamed_dense_q4k",
			legacy: PreflightInput{
				Source: denseWS, Backend: vkDiscrete, VulkanMixedQ4K: true, StreamedDenseQ4K: true,
			},
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
				StreamedDenseQ4K:   true,
			},
			wantVerdict: PreflightReady,
		},
		{
			name: "dense_mixed_single_residency_q4k",
			legacy: PreflightInput{
				Source: denseWS, Backend: vkIntegratedBig, VulkanMixedQ4K: true, SingleResidencyQ4K: true,
			},
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
				SingleResidencyQ4K: true,
			},
			wantVerdict: PreflightReady,
		},
		{
			name: "dense_mixed_streamed_and_single_residency",
			legacy: PreflightInput{
				Source: denseWS, Backend: vkIntegratedBig, VulkanMixedQ4K: true, StreamedDenseQ4K: true, SingleResidencyQ4K: true,
			},
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
				StreamedDenseQ4K:   true,
				SingleResidencyQ4K: true,
			},
			wantVerdict: PreflightReady,
		},
		{
			name: "dense_mixed_resident_q2k_embedding",
			legacy: PreflightInput{
				Source: qwen35WS, Backend: vkIntegratedBig, VulkanMixedQ4K: true, ResidentQ2KEmbedding: true,
			},
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageResidentQ2KHost,
			},
			wantVerdict: PreflightReady,
		},
		{
			name: "dense_mixed_below_host_budget_refusal",
			legacy: PreflightInput{
				Source: denseWS,
				Backend: dualCapacityBackend{
					capBackend: capBackend{total: 8 << 20, free: 8 << 20, known: true},
					hostTotal:  denseHost - 1, hostFree: denseHost - 1, hostKnown: true,
					name: "vulkan", tier: "discrete:test",
				},
				VulkanMixedQ4K: true,
			},
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
			wantVerdict: PreflightRefuseTooBig,
			wantScope:   string(compute.MemoryScopeHost),
		},
		{
			name: "dense_mixed_below_device_budget_refusal",
			legacy: PreflightInput{
				Source: denseWS,
				Backend: dualCapacityBackend{
					capBackend: capBackend{total: denseDevice - 1, free: denseDevice - 1, known: true},
					hostTotal:  8 << 20, hostFree: 8 << 20, hostKnown: true,
					name: "vulkan", tier: "discrete:test",
				},
				VulkanMixedQ4K: true,
			},
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
			wantVerdict: PreflightRefuseTooBig,
			wantScope:   string(compute.MemoryScopeDevice),
		},
		{
			name: "dense_mixed_integrated_uma_refusal",
			legacy: PreflightInput{
				Source: denseWS,
				Backend: dualCapacityBackend{
					capBackend: capBackend{total: denseShared, free: denseShared, known: true},
					hostTotal:  denseShared, hostFree: denseShared, hostKnown: true,
					name: "vulkan", tier: "integrated:test-apu",
				},
				VulkanMixedQ4K: true,
			},
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
			wantVerdict: PreflightRefuseTooBig,
			wantScope:   string(compute.MemoryScopeHost),
		},
		{
			name:   "streamed_experts_ready",
			legacy: streamedPreflightInput(streamedWS, ring, dense),
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: ring,
				StreamedDenseWorkingSetBytes:  dense,
			},
			wantVerdict: PreflightReady,
		},
		{
			name: "streamed_experts_below_device_budget_refusal",
			legacy: func() PreflightInput {
				in := streamedPreflightInput(streamedWS, ring, dense)
				be := in.Backend.(dualCapacityBackend)
				be.free = streamedDevice - 1
				in.Backend = be
				return in
			}(),
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: ring,
				StreamedDenseWorkingSetBytes:  dense,
			},
			wantVerdict: PreflightRefuseTooBig,
			wantScope:   string(compute.MemoryScopeDevice),
		},
		{
			name: "streamed_experts_below_host_budget_refusal",
			legacy: func() PreflightInput {
				in := streamedPreflightInput(streamedWS, ring, dense)
				be := in.Backend.(dualCapacityBackend)
				be.hostFree = streamedHost - 1
				in.Backend = be
				return in
			}(),
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: ring,
				StreamedDenseWorkingSetBytes:  dense,
			},
			wantVerdict: PreflightRefuseTooBig,
			wantScope:   string(compute.MemoryScopeHost),
		},
		{
			name: "streamed_experts_integrated_uma_refusal",
			legacy: func() PreflightInput {
				in := streamedPreflightInput(streamedWS, ring, dense)
				be := in.Backend.(dualCapacityBackend)
				be.total, be.free = streamedShared, streamedShared
				be.hostTotal, be.hostFree = streamedShared, streamedShared
				be.tier = "integrated:test-apu"
				in.Backend = be
				return in
			}(),
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: ring,
				StreamedDenseWorkingSetBytes:  dense,
			},
			wantVerdict: PreflightRefuseTooBig,
			wantScope:   string(compute.MemoryScopeHost),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			planCopy := tc.plan
			explicitIn := PreflightInput{
				Path:             tc.legacy.Path,
				Source:           tc.legacy.Source,
				Backend:          tc.legacy.Backend,
				Headroom:         tc.legacy.Headroom,
				AssumedGiBPerSec: tc.legacy.AssumedGiBPerSec,
				StoragePlan:      &planCopy,
			}

			gotLegacy := BuildModelPreflight(tc.legacy)
			gotExplicit := BuildModelPreflight(explicitIn)
			mustEqualPreflight(t, tc.name, gotExplicit, gotLegacy)
			if gotExplicit.Verdict != tc.wantVerdict {
				t.Fatalf("verdict=%s, want %s (reason=%s)", gotExplicit.Verdict, tc.wantVerdict, gotExplicit.Reason)
			}
			if tc.wantScope != "" && gotExplicit.FitScope != tc.wantScope {
				t.Fatalf("fit_scope=%s, want %s", gotExplicit.FitScope, tc.wantScope)
			}

			estLegacy, err := estimateLoadFor(tc.legacy)
			if err != nil {
				t.Fatalf("estimateLoadFor(legacy): %v", err)
			}
			estExplicit, err := estimateLoadForStoragePlan(tc.legacy.Source, tc.plan)
			if err != nil {
				t.Fatalf("estimateLoadForStoragePlan: %v", err)
			}
			mustEqualEstimate(t, tc.name+" pure estimate", estExplicit, estLegacy)
		})
	}

	if streamedReader.reads.Load() != 0 {
		t.Fatalf("preflight storage-plan equivalence performed payload IO (%d reads)", streamedReader.reads.Load())
	}
}

// fak-test:runtime fast est=300ms lane=default
func TestPreflightStoragePlanPureEstimateIsBrandIndependentWhileRuntimeGuardsStay(t *testing.T) {
	t.Setenv("FAK_GGUF_LOAD_WORKERS", "2")
	denseWS := mixedVulkanWeightSource(t)
	streamedWS, reader := streamedPreflightFixture(t)

	densePlan := PreflightStoragePlan{
		RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
		FallbackConversion: StorageFallbackQ8OrF32,
		EmbeddingStorage:   EmbeddingStorageConvert,
	}
	streamedPlan := PreflightStoragePlan{
		RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
		FallbackConversion:            StorageFallbackQ8OrF32,
		EmbeddingStorage:              EmbeddingStorageConvert,
		StreamedExperts:               true,
		StreamedExpertDeviceRingBytes: 1 << 20,
		StreamedDenseWorkingSetBytes:  1 << 20,
	}

	// Pure estimator seam does not take or inspect a backend brand.
	denseRef, err := estimateLoadForStoragePlan(denseWS, densePlan)
	if err != nil {
		t.Fatalf("dense pure estimate: %v", err)
	}
	streamedRef, err := estimateLoadForStoragePlan(streamedWS, streamedPlan)
	if err != nil {
		t.Fatalf("streamed pure estimate: %v", err)
	}

	// Differently named fake backends at the pure estimate seam produce identical
	// dense estimates, while streamed-experts runtime admission remains Vulkan-gated.
	for _, name := range []string{"vulkan", "fake-accel-a", "fake-accel-b", "cuda", "metal"} {
		be := dualCapacityBackend{
			capBackend: capBackend{total: 64 << 20, free: 64 << 20, known: true},
			hostTotal:  64 << 20, hostFree: 64 << 20, hostKnown: true,
			name: name, tier: "discrete:test",
		}

		// Dense plan: estimateLoadFor produces identical estimate across backend names.
		denseCopy := densePlan
		gotDense, err := estimateLoadFor(PreflightInput{Source: denseWS, Backend: be, StoragePlan: &denseCopy})
		if err != nil {
			t.Fatalf("dense estimate for fake backend %q: %v", name, err)
		}
		mustEqualEstimate(t, "dense/"+name, gotDense, denseRef)

		// Streamed plan: pure seam is identical regardless of backend name, but
		// BuildModelPreflight keeps the runtime-facing Vulkan-only guard intact.
		gotStreamedPure, err := estimateLoadForStoragePlan(streamedWS, streamedPlan)
		if err != nil {
			t.Fatalf("streamed pure estimate (%q): %v", name, err)
		}
		mustEqualEstimate(t, "streamed-pure/"+name, gotStreamedPure, streamedRef)

		streamedCopy := streamedPlan
		pf := BuildModelPreflight(PreflightInput{Source: streamedWS, Backend: be, StoragePlan: &streamedCopy})
		if name == "vulkan" {
			if pf.Verdict != PreflightReady || pf.FitState != FitOK {
				t.Fatalf("qualified vulkan streamed plan refused: %+v", pf)
			}
		} else if pf.Verdict != PreflightRefuseHeader || !pf.Refused() {
			t.Fatalf("unqualified fake backend %q was admitted for streamed experts: %+v", name, pf)
		}
	}

	// Nil backend at BuildModelPreflight is also refused for streamed experts.
	streamedCopy := streamedPlan
	if pf := BuildModelPreflight(PreflightInput{Source: streamedWS, StoragePlan: &streamedCopy}); !pf.Refused() {
		t.Fatalf("nil backend admitted for streamed experts: %+v", pf)
	}
	if reader.reads.Load() != 0 {
		t.Fatal("brand-independence check performed payload IO")
	}
}

// fak-test:runtime fast est=300ms lane=default
func TestPreflightStoragePlanDifferentPlansProduceDistinctEstimates(t *testing.T) {
	t.Setenv("FAK_GGUF_LOAD_WORKERS", "2")
	denseWS := mixedVulkanWeightSource(t)

	q4AndQ2 := PreflightStoragePlan{
		RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
		FallbackConversion: StorageFallbackQ8OrF32,
		EmbeddingStorage:   EmbeddingStorageConvert,
	}
	q4Only := PreflightStoragePlan{
		RetainedDTypes:     []TensorType{TensorQ4_K},
		FallbackConversion: StorageFallbackQ8OrF32,
		EmbeddingStorage:   EmbeddingStorageConvert,
	}
	f32Fallback := PreflightStoragePlan{
		RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
		FallbackConversion: StorageFallbackF32,
		EmbeddingStorage:   EmbeddingStorageConvert,
	}

	estBoth, err := estimateLoadForStoragePlan(denseWS, q4AndQ2)
	if err != nil {
		t.Fatalf("q4+q2 estimate: %v", err)
	}
	estQ4Only, err := estimateLoadForStoragePlan(denseWS, q4Only)
	if err != nil {
		t.Fatalf("q4-only estimate: %v", err)
	}
	estF32, err := estimateLoadForStoragePlan(denseWS, f32Fallback)
	if err != nil {
		t.Fatalf("f32-fallback estimate: %v", err)
	}

	// Dropping Q2_K retention converts output.weight (Q2_K) into Q8, increasing device and host residency.
	if estQ4Only.deviceResidentBytes <= estBoth.deviceResidentBytes || estQ4Only.hostResidentBytes <= estBoth.hostResidentBytes {
		t.Fatalf("dropping Q2_K retention did not increase residency: both=%+v q4Only=%+v", estBoth, estQ4Only)
	}
	if estQ4Only.readBytes != estBoth.readBytes {
		t.Fatalf("readBytes changed across storage plans: both=%d q4Only=%d", estBoth.readBytes, estQ4Only.readBytes)
	}

	// Using F32 fallback instead of Q8 keeps blk.0.attn_v.weight (Q3_K) in F32 (4 B/elem vs ~1.125 B/elem Q8).
	if estF32.deviceResidentBytes <= estBoth.deviceResidentBytes {
		t.Fatalf("F32 fallback did not increase device bytes over Q8: both=%+v f32=%+v", estBoth, estF32)
	}

	// Streamed experts: dropping Q2_K retention switches WithDenseQ2KResident(false),
	// converting dense Q2_K output.weight to Q8 instead of retaining it packed.
	streamedWS, _ := streamedPreflightFixture(t)
	streamBoth := PreflightStoragePlan{
		RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
		FallbackConversion:            StorageFallbackQ8OrF32,
		EmbeddingStorage:              EmbeddingStorageConvert,
		StreamedExperts:               true,
		StreamedExpertDeviceRingBytes: 1 << 20,
		StreamedDenseWorkingSetBytes:  1 << 20,
	}
	streamQ4Only := streamBoth
	streamQ4Only.RetainedDTypes = []TensorType{TensorQ4_K}

	estStreamBoth, err := estimateLoadForStoragePlan(streamedWS, streamBoth)
	if err != nil {
		t.Fatalf("streamed q4+q2: %v", err)
	}
	estStreamQ4Only, err := estimateLoadForStoragePlan(streamedWS, streamQ4Only)
	if err != nil {
		t.Fatalf("streamed q4-only: %v", err)
	}
	if estStreamQ4Only.deviceResidentBytes <= estStreamBoth.deviceResidentBytes {
		t.Fatalf("streamed q4-only did not increase device bytes over q4+q2: both=%+v q4Only=%+v", estStreamBoth, estStreamQ4Only)
	}
}

// fak-test:runtime fast est=200ms lane=default
func TestPreflightStoragePlanRejectsInvalidPolicySplitBoundsAndOverflow(t *testing.T) {
	denseWS := mixedVulkanWeightSource(t)
	streamedWS, reader := streamedPreflightFixture(t)

	invalidPlans := []struct {
		name string
		ws   *WeightSource
		plan PreflightStoragePlan
	}{
		{
			name: "zero_value_plan",
			ws:   denseWS,
			plan: PreflightStoragePlan{},
		},
		{
			name: "empty_retained_dtypes",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
		},
		{
			name: "unsupported_retained_dtype_q3k",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ3_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
		},
		{
			name: "unsupported_retained_dtype_unknown",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorType(999)},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
		},
		{
			name: "duplicate_retained_dtype",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ4_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
		},
		{
			name: "invalid_fallback_policy",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K},
				FallbackConversion: StorageFallbackPolicy("fp8_magic"),
				EmbeddingStorage:   EmbeddingStorageConvert,
			},
		},
		{
			name: "invalid_embedding_policy",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ4_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStoragePolicy("device_q2k"),
			},
		},
		{
			name: "streamed_dense_q4k_without_q4k_retained",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
				StreamedDenseQ4K:   true,
			},
		},
		{
			name: "single_residency_q4k_without_q4k_retained",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:     []TensorType{TensorQ2_K},
				FallbackConversion: StorageFallbackQ8OrF32,
				EmbeddingStorage:   EmbeddingStorageConvert,
				SingleResidencyQ4K: true,
			},
		},
		{
			name: "inactive_streamed_bounds",
			ws:   denseWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExpertDeviceRingBytes: 1 << 20,
				StreamedDenseWorkingSetBytes:  1 << 20,
			},
		},
		{
			name: "streamed_experts_zero_ring",
			ws:   streamedWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: 0,
				StreamedDenseWorkingSetBytes:  1 << 20,
			},
		},
		{
			name: "streamed_experts_negative_dense_bound",
			ws:   streamedWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: 1 << 20,
				StreamedDenseWorkingSetBytes:  -1,
			},
		},
		{
			name: "streamed_experts_with_single_residency",
			ws:   streamedWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				SingleResidencyQ4K:            true,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: 1 << 20,
				StreamedDenseWorkingSetBytes:  1 << 20,
			},
		},
		{
			name: "streamed_experts_with_streamed_dense_q4k",
			ws:   streamedWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedDenseQ4K:              true,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: 1 << 20,
				StreamedDenseWorkingSetBytes:  1 << 20,
			},
		},
		{
			name: "streamed_experts_with_f32_fallback",
			ws:   streamedWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: 1 << 20,
				StreamedDenseWorkingSetBytes:  1 << 20,
			},
		},
		{
			name: "streamed_experts_without_q4k_retained",
			ws:   streamedWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: 1 << 20,
				StreamedDenseWorkingSetBytes:  1 << 20,
			},
		},
		{
			name: "streamed_experts_ring_overflow",
			ws:   streamedWS,
			plan: PreflightStoragePlan{
				RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
				FallbackConversion:            StorageFallbackQ8OrF32,
				EmbeddingStorage:              EmbeddingStorageConvert,
				StreamedExperts:               true,
				StreamedExpertDeviceRingBytes: math.MaxInt64,
				StreamedDenseWorkingSetBytes:  1 << 20,
			},
		},
	}

	for _, tc := range invalidPlans {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := estimateLoadForStoragePlan(tc.ws, tc.plan); err == nil {
				t.Fatalf("invalid plan %s unexpectedly succeeded", tc.name)
			}
		})
	}

	t.Run("conflicting_storage_plan_and_legacy_flags", func(t *testing.T) {
		p := PreflightStoragePlan{
			RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
			FallbackConversion: StorageFallbackQ8OrF32,
			EmbeddingStorage:   EmbeddingStorageConvert,
		}
		pf := BuildModelPreflight(PreflightInput{
			Source:         denseWS,
			VulkanMixedQ4K: true,
			StoragePlan:    &p,
		})
		if pf.Verdict != PreflightRefuseHeader || !pf.Refused() {
			t.Fatalf("conflicting storage plan + legacy flags admitted: %+v", pf)
		}
	})

	t.Run("unsupported_split_checkpoint_on_dense_plan", func(t *testing.T) {
		splitWS := mixedVulkanWeightSource(t)
		splitWS.readerFor = make([]io.ReaderAt, len(splitWS.File.Tensors))
		p := PreflightStoragePlan{
			RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
			FallbackConversion: StorageFallbackQ8OrF32,
			EmbeddingStorage:   EmbeddingStorageConvert,
		}
		if _, err := estimateLoadForStoragePlan(splitWS, p); err == nil {
			t.Fatal("dense storage plan unexpectedly admitted a split checkpoint")
		}
	})

	t.Run("impossible_streamed_ring_below_tier_floor", func(t *testing.T) {
		shards, err := streamedWS.FusedExpertTensors()
		if err != nil {
			t.Fatal(err)
		}
		tier, err := buildExpertCheckpointTier(shards, 0, false)
		if err != nil {
			t.Fatal(err)
		}
		var floor *model.ExpertCheckpointDeviceBudgetError
		if err := tier.SetDeviceRingBudget(1); !errors.As(err, &floor) || floor.Bytes <= 1 {
			t.Fatalf("fixture failed to expose expert ring floor: %v", err)
		}
		p := PreflightStoragePlan{
			RetainedDTypes:                []TensorType{TensorQ4_K, TensorQ2_K},
			FallbackConversion:            StorageFallbackQ8OrF32,
			EmbeddingStorage:              EmbeddingStorageConvert,
			StreamedExperts:               true,
			StreamedExpertDeviceRingBytes: floor.Bytes - 1,
			StreamedDenseWorkingSetBytes:  1 << 20,
		}
		if _, err := estimateLoadForStoragePlan(streamedWS, p); err == nil {
			t.Fatalf("streamed plan with ring=%d below floor=%d unexpectedly succeeded", floor.Bytes-1, floor.Bytes)
		}
	})

	t.Run("dense_tensor_integer_overflow", func(t *testing.T) {
		overflowWS := mixedVulkanWeightSource(t)
		overflowWS.File.Tensors = append(overflowWS.File.Tensors, TensorInfo{
			Name: "blk.0.ffn_down.weight",
			Dims: []uint64{1 << 40, 1 << 24},
			Type: TensorF32,
		})
		p := PreflightStoragePlan{
			RetainedDTypes:     []TensorType{TensorQ4_K, TensorQ2_K},
			FallbackConversion: StorageFallbackQ8OrF32,
			EmbeddingStorage:   EmbeddingStorageConvert,
		}
		if _, err := estimateLoadForStoragePlan(overflowWS, p); err == nil {
			t.Fatal("dense storage plan failed to reject int64 overflow tensor")
		}
	})

	if reader.reads.Load() != 0 {
		t.Fatal("invalid storage-plan checks performed payload IO")
	}
}
