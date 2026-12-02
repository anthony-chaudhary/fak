//go:build cuda && cgo && fak_cuda_v41_deferred_full_qualification && fak_cuda_v41_routed_mmid

package compute

import "testing"

// Full-producer admission for the routed seam is opt-in. With FAK_CUDA_V41_ROUTED_LAYER and
// FAK_CUDA_V41_GROUPED_UNION both unset the seam refuses before any archive probe. The
// grouped-union switch admits the seam, so its answer then equals the compiled-archive probe.
// That probe is a pure env + compiled-feature check, so it runs without a device. The build
// needs the native archive, so this file is vetted here and executed on the G4 host.
//
// The abort-path assertion (every issued status reaches V41CancelDeferred on early return) is owned by
// the cohort wiring and is not covered here.
func TestV41RoutedDeferredAdmissionFollowsOptInAndUnion(t *testing.T) {
	c := &cudaBackend{}
	t.Setenv("FAK_CUDA_V41_ROUTED_LAYER", "")
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "")
	if _, admitted := c.V41RoutedDeferredStatusForModel(); admitted {
		t.Fatal("full producer admitted with FAK_CUDA_V41_ROUTED_LAYER and FAK_CUDA_V41_GROUPED_UNION unset")
	}
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	want := cudaV41FullDeferredArchivePresent()
	if _, admitted := c.V41RoutedDeferredStatusForModel(); admitted != want {
		t.Fatalf("FAK_CUDA_V41_GROUPED_UNION=on: full producer admitted=%v, want archive probe %v", admitted, want)
	}
	if !cudaV41GroupedUnionEnabled() {
		t.Fatal("FAK_CUDA_V41_GROUPED_UNION=on must enable the union gate")
	}
}

// The grouped gather is refused by the union switch, and its refusal does not depend on
// FAK_CUDA_V41_ROW_LOG: with the union switch off it refuses even when the row log is on.
func TestV41RoutedExpertGroupGatherRefusesWithoutUnionSwitch(t *testing.T) {
	c := &cudaBackend{}
	t.Setenv("FAK_CUDA_V41_ROW_LOG", "on")
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "")
	if _, err := c.V41RoutedExpertGroupGather(nil, 1); err == nil {
		t.Fatal("gather must refuse with FAK_CUDA_V41_GROUPED_UNION unset")
	}
}
