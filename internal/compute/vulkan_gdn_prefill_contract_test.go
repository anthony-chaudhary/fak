package compute

import (
	"os"
	"strings"
	"testing"
)

// TestVulkanGDNPrefillContract verifies [SW-VERIFIED] that tiled GDN prefill
// and verify-width routes default to enabled (gated by on-device self-check
// verdict and FAK_VULKAN_GDN_PREFILL_TILED=0 opt-out) and that vulkan_batch_window
// lowers non-conflicting dispatches when armed.
func TestVulkanGDNPrefillContract(t *testing.T) {
	shim, err := os.ReadFile("vulkan_shim.cpp")
	if err != nil {
		t.Fatalf("read vulkan_shim.cpp: %v", err)
	}
	s := string(shim)
	if !strings.Contains(s, "constexpr bool kGdnTiledDefaultFlipEarned = true;") {
		t.Fatal("vulkan_shim.cpp must enable kGdnTiledDefaultFlipEarned by default")
	}
	if !strings.Contains(s, "constexpr bool kGdnVerifyDefaultFlipEarned = true;") {
		t.Fatal("vulkan_shim.cpp must enable kGdnVerifyDefaultFlipEarned by default")
	}
	if !strings.Contains(s, "g_gdn_tiled_verdict != 0") || !strings.Contains(s, "g_gdn_verify_verdict") {
		t.Fatal("vulkan_shim.cpp must keep on-device self-check verdict gates")
	}

	var ledger vulkanBatchHazardLedger
	ledger.begin()
	ledger.record(VulkanDispatchAccess{
		NodeID: 1, ShimOrdinal: 0, Declared: true,
		Accesses: []VulkanBufferAccess{{BufferID: 10, Offset: 0, Size: 64, Mode: VulkanAccessWrite}},
	})
	ledger.record(VulkanDispatchAccess{
		NodeID: 2, ShimOrdinal: 1, Declared: true,
		Accesses: []VulkanBufferAccess{{BufferID: 20, Offset: 0, Size: 64, Mode: VulkanAccessRead}},
	})
	plan, stats := ledger.lower(true)
	if !plan.Exact {
		t.Fatalf("expected exact plan for disjoint buffers, got reason=%q", plan.Reason)
	}
	if stats.BarriersExact >= stats.BarriersCoarse {
		t.Fatalf("armed disjoint window did not elide barriers: exact=%d coarse=%d", stats.BarriersExact, stats.BarriersCoarse)
	}
}
