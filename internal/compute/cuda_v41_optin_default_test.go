//go:build cuda && cgo && fak_cuda_v41_bf16_publish && fak_cuda_v41_deferred_full_qualification && fak_cuda_v41_deferred_read_qualification && fak_cuda_v41_routed_mmid && fak_cuda_v41_routed_swiglu

package compute

import "testing"

// With every V4.1 candidate tag compiled and every opt-in env unset, each method
// must answer the plain-build result. The witnesses below return before any
// cudaMu lock or device probe, so they need no GPU.

// fak-test:runtime fast est=50ms lane=default
func TestV41OptInDefaultAnswersArePlain(t *testing.T) {
	clearV41OptIns(t)
	c := &cudaBackend{}
	if c.SupportsV41BF16Publish(1) {
		t.Fatal("SupportsV41BF16Publish true with BF16 publish opt-in unset")
	}
	if c.V41BF16CheckedAvailable() {
		t.Fatal("V41BF16CheckedAvailable true with BF16 publish opt-in unset")
	}
	if c.V41RoutedSwiGLUAvailable() {
		t.Fatal("V41RoutedSwiGLUAvailable true with routed SwiGLU opt-in unset")
	}
	if c.V41RoutedLayerQualified() {
		t.Fatal("V41RoutedLayerQualified true with routed layer opt-in unset")
	}
	if p, ok := c.V41DeferredStatusForModel(); ok || p != nil {
		t.Fatal("V41DeferredStatusForModel admitted with deferred read opt-in unset")
	}
	if p, ok := c.V41RoutedDeferredStatusForModel(); ok || p != nil {
		t.Fatal("V41RoutedDeferredStatusForModel admitted with routed layer opt-in unset")
	}
	if c.V41RoutedIDAvailable() || c.V41RoutedFusedAvailable() {
		t.Fatal("routed id/fused probe admitted with routed layer opt-in unset")
	}
	if c.V41RoutedExpertGroupAvailable(IQ2_XXS, 1) {
		t.Fatal("V41RoutedExpertGroupAvailable admitted with grouped-union unset")
	}
	if _, err := c.V41BF16Publish(Tensor{}, 0); err == nil {
		t.Fatal("V41BF16Publish accepted without opt-in")
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestV41GroupedUnionOptInPassesEnvGates(t *testing.T) {
	clearV41OptIns(t)
	t.Setenv(v41EnvGroupedUnion, "on")
	c := &cudaBackend{}
	// Pure gate witnesses: the union env admits the provider gates. Device-only
	// answers (state, capture, residency) are not asserted without a device.
	if c.SupportsV41BF16Publish(1) || c.V41BF16CheckedAvailable() {
		t.Fatal("union alone must not admit the BF16 publish backend")
	}
	if v41RoutedSwiGLUAdmitted() || v41RoutedLayerAdmitted() || v41DeferredReadAdmitted() {
		t.Fatal("union alone must not admit the SwiGLU, routed-layer or deferred-read providers")
	}
	if p, ok := c.V41DeferredStatusForModel(); ok || p != nil {
		t.Fatal("union alone must not expose the deferred-read provider")
	}
}
