package main

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/ggufload"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// serve_v41_static_placement.go: the serve-side call into the static hybrid placement installer.
// It runs once per streamed-expert GGUF load, after the model is built and before serve accepts
// requests. With FAK_MOE_STATIC_PLACEMENT (and legacy FAK_V41_STATIC_PLACEMENT) unset, it returns
// before touching the checkpoint, so the default serve path is unchanged.

func serveInstallMoEStaticPlacementWithSpec(mm *fakmodel.Model, backend compute.Backend, ggufPath string, freeVRAM int64, known bool, spec fakmodel.MoEModelSpec) error {
	if !fakmodel.MoEStaticPlacementEnabled() {
		return nil
	}
	if !known {
		return fmt.Errorf("fak serve: %s: device free memory unknown; %s=1 needs it to plan the split", fakmodel.MoEStaticPlacementEnvVar, fakmodel.MoEStaticPlacementEnvVar)
	}
	checkpointBytes, err := serveCheckpointOnDiskBytesWithFilter(ggufPath, spec.ExcludeHostOnlyTensor)
	if err != nil {
		return fmt.Errorf("fak serve: moe static placement: checkpoint size: %w", err)
	}
	if _, _, err := mm.InstallMoEStaticPlacementWithSpec(backend, checkpointBytes, freeVRAM, spec, os.Stderr); err != nil {
		fmt.Fprintln(os.Stderr, "fak serve: moe static placement:", err)
		return err
	}
	return nil
}

func serveInstallMoEStaticPlacement(mm *fakmodel.Model, backend compute.Backend, ggufPath string, freeVRAM int64, known bool) error {
	var spec fakmodel.MoEModelSpec
	if mm != nil {
		spec = fakmodel.MoEModelSpec{
			Name:                  mm.Cfg.ModelType,
			NumExperts:            mm.Cfg.NumExperts,
			NumExpertsPerTok:      mm.Cfg.NumExpertsPerTok,
			ExcludeHostOnlyTensor: ggufload.IsDeepSeek41EngramTableTensor,
		}
	}
	return serveInstallMoEStaticPlacementWithSpec(mm, backend, ggufPath, freeVRAM, known, spec)
}

func serveInstallV41StaticPlacement(mm *fakmodel.Model, backend compute.Backend, ggufPath string, freeVRAM int64, known bool) error {
	return serveInstallMoEStaticPlacement(mm, backend, ggufPath, freeVRAM, known)
}

func serveCheckpointOnDiskBytesWithFilter(ggufPath string, exclude func(string) bool) (int64, error) {
	src, err := ggufload.OpenWeights(ggufPath)
	if err != nil {
		return 0, err
	}
	total := serveStaticPlacementCheckpointBytesWithFilter(src.File.Tensors, exclude)
	if err := src.Close(); err != nil {
		return 0, err
	}
	return total, nil
}

func serveCheckpointOnDiskBytes(ggufPath string) (int64, error) {
	return serveCheckpointOnDiskBytesWithFilter(ggufPath, ggufload.IsDeepSeek41EngramTableTensor)
}

func serveStaticPlacementCheckpointBytesWithFilter(tensors []ggufload.TensorInfo, exclude func(string) bool) int64 {
	var total int64
	for _, ti := range tensors {
		if exclude != nil && exclude(ti.Name) {
			continue
		}
		total += ti.OnDiskBytes()
	}
	return total
}

func serveStaticPlacementCheckpointBytes(tensors []ggufload.TensorInfo) int64 {
	return serveStaticPlacementCheckpointBytesWithFilter(tensors, ggufload.IsDeepSeek41EngramTableTensor)
}
