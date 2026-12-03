package main

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// serve_v41_static_placement.go: the serve-side call into the static hybrid placement installer
// (ticket ds41-hybrid-serve-20261202, lane P2 fix W2). It runs once per streamed-expert GGUF load,
// after the model is built and before serve accepts requests. With FAK_V41_STATIC_PLACEMENT unset
// it returns before touching the checkpoint, so the default serve path is unchanged.

// serveInstallV41StaticPlacement installs the hybrid placement on mm. freeVRAM and known are the
// device memory reading taken BEFORE the load, so they still include the non-routed bytes the
// planner subtracts itself. A refusal is returned fail-closed.
func serveInstallV41StaticPlacement(mm *fakmodel.Model, backend compute.Backend, ggufPath string, freeVRAM int64, known bool) error {
	if !fakmodel.V41StaticPlacementEnabled() {
		return nil
	}
	if !known {
		return fmt.Errorf("fak serve: %s: device free memory unknown; FAK_V41_STATIC_PLACEMENT=1 needs it to plan the split", fakmodel.V41StaticPlacementEnvVar)
	}
	checkpointBytes, err := serveCheckpointOnDiskBytes(ggufPath)
	if err != nil {
		return fmt.Errorf("fak serve: v41 static placement: checkpoint size: %w", err)
	}
	if _, _, err := mm.InstallV41StaticPlacement(backend, checkpointBytes, freeVRAM, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "fak serve: v41 static placement:", err)
		return err
	}
	return nil
}

// serveCheckpointOnDiskBytes sums the on-disk bytes of every tensor in the GGUF checkpoint
// that can occupy device VRAM, excluding host-only DeepSeek-V4.1 Engram tables.
func serveCheckpointOnDiskBytes(ggufPath string) (int64, error) {
	src, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		return 0, err
	}
	total := serveStaticPlacementCheckpointBytes(src.File.Tensors)
	if err := src.Close(); err != nil {
		return 0, err
	}
	return total, nil
}

// serveStaticPlacementCheckpointBytes sums on-disk tensor bytes while skipping
// host-only DeepSeek-V4.1 Engram tables so they are not charged to non-routed VRAM.
func serveStaticPlacementCheckpointBytes(tensors []ggufload.TensorInfo) int64 {
	var total int64
	for _, ti := range tensors {
		if ggufload.IsDeepSeek41EngramTableTensor(ti.Name) {
			continue
		}
		total += ti.OnDiskBytes()
	}
	return total
}
