package main

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

func TestServeStaticPlacementExcludesHostEngramTable(t *testing.T) {
	const gib = int64(1) << 30
	tensors := []ggufload.TensorInfo{
		// Dense non-routed tensor (~6 GiB) using F32 (4 bytes/elem) so OnDiskBytes == 6 GiB.
		{Name: "blk.0.attn_q_a.weight", Type: ggufload.TensorF32, Dims: []uint64{1536, 1024 * 1024}},
		// Host-only Engram table (~103 GiB) that must be excluded from VRAM placement.
		{Name: "per_layer_token_embd.weight", Type: ggufload.TensorF32, Dims: []uint64{26368, 1024 * 1024}},
		// Routed experts (~3 GiB layer 0) included in checkpointBytes and subtracted as routedBytes.
		{Name: "blk.0.ffn_gate_exps.weight", Type: ggufload.TensorF32, Dims: []uint64{768, 1024 * 1024}},
	}

	got := serveStaticPlacementCheckpointBytes(tensors)
	want := (6 + 3) * gib
	if got != want {
		t.Fatalf("serveStaticPlacementCheckpointBytes = %d, want %d (Engram must be excluded)", got, want)
	}

	routedBytes := 3 * gib
	// RTX 5080 16 GB free VRAM reading (16,302,735,360 bytes) with 6 GiB reserve.
	plan, err := fakmodel.PlanV41StaticPlacement(fakmodel.V41StaticPlacementInput{
		Layers:         []fakmodel.V41StaticLayerBytes{{Layer: 0, Bytes: routedBytes}},
		NonRoutedBytes: got - routedBytes,
		FreeVRAMBytes:  16302735360,
		ReserveBytes:   6 * gib,
	})
	if err != nil {
		t.Fatalf("PlanV41StaticPlacement refused on 16GB RTX 5080 after Engram exclusion: %v", err)
	}
	if len(plan.DeviceLayers) != 1 || plan.DeviceLayers[0] != 0 {
		t.Fatalf("expected layer 0 placed on device, got device=%v host=%v", plan.DeviceLayers, plan.HostLayers)
	}
}
