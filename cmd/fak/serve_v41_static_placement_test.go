package main

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

func TestServeStaticPlacementExcludesHostEngramTable(t *testing.T) {
	const gib = int64(1) << 30
	tensors := []ggufload.TensorInfo{
		{Name: "blk.0.attn_q_a.weight", Type: ggufload.TensorF32, Dims: []uint64{1536, 1024 * 1024}},
		{Name: "per_layer_token_embd.weight", Type: ggufload.TensorF32, Dims: []uint64{26368, 1024 * 1024}},
		{Name: "blk.0.ffn_gate_exps.weight", Type: ggufload.TensorF32, Dims: []uint64{768, 1024 * 1024}},
	}

	got := serveStaticPlacementCheckpointBytes(tensors)
	want := (6 + 3) * gib
	if got != want {
		t.Fatalf("serveStaticPlacementCheckpointBytes = %d, want %d (Engram must be excluded)", got, want)
	}

	routedBytes := 3 * gib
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

func TestServeStaticPlacementCheckpointBytesWithSpec(t *testing.T) {
	tensors := []ggufload.TensorInfo{
		{Name: "blk.0.attn_q.weight", Type: 0, Dims: []uint64{4, 4}},
		{Name: "blk.0.ffn_gate_exps.weight", Type: 0, Dims: []uint64{4, 4}},
		{Name: "per_layer_token_embd.weight", Type: 0, Dims: []uint64{8, 8}},
	}
	totalAll := serveStaticPlacementCheckpointBytesWithFilter(tensors, nil)
	totalDS41 := serveStaticPlacementCheckpointBytesWithFilter(tensors, ggufload.IsDeepSeek41EngramTableTensor)
	if totalAll <= totalDS41 {
		t.Fatalf("expected unfiltered bytes (%d) > DS41 filtered bytes (%d)", totalAll, totalDS41)
	}
	if totalDS41 != tensors[0].OnDiskBytes()+tensors[1].OnDiskBytes() {
		t.Fatalf("DS41 filtered bytes = %d, want %d", totalDS41, tensors[0].OnDiskBytes()+tensors[1].OnDiskBytes())
	}
}

func TestServeInstallMoEStaticPlacementWithSpecFailClosed(t *testing.T) {
	t.Setenv(fakmodel.MoEStaticPlacementEnvVar, "1")
	specs := []fakmodel.MoEModelSpec{
		{Name: "deepseek41", NumExperts: 256, NumExpertsPerTok: 8, ExcludeHostOnlyTensor: ggufload.IsDeepSeek41EngramTableTensor},
		{Name: "qwen3_moe", NumExperts: 128, NumExpertsPerTok: 8},
	}
	for _, spec := range specs {
		t.Run(spec.Name, func(t *testing.T) {
			if err := serveInstallMoEStaticPlacementWithSpec(nil, nil, "missing.gguf", 0, false, spec); err == nil {
				t.Fatalf("%s: expected fail-closed error when free VRAM unknown", spec.Name)
			}
		})
	}
}
