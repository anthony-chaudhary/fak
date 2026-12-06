package main

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func serveCUDABlackwellAutoGraph(getenv func(string) string, be compute.Backend) (string, bool) {
	if be == nil || upBackendLabel(be) != "cuda" {
		return "", false
	}
	if getenv != nil {
		if getenv("FAK_CUDA_GRAPH") == "0" || getenv("FAK_CUDA_SOTA_DEFAULTS") == "0" {
			return "", false
		}
	}
	_, sm, ok := upCUDAArchitectureSM(be)
	if !ok || (sm != 100 && sm != 103 && sm != 120) {
		return "", false
	}
	return fmt.Sprintf("sm_%d SOTA default", sm), true
}

// serveCUDAGraphKV sizes graph-replay KV for every enable path and returns the capacity and status message.
func serveCUDAGraphKV(flag bool, getenv func(string) string, be compute.Backend, cfg *model.Config, resolved int) (capacity int, msg string, requested bool) {
	envOn := getenv("FAK_CUDA_GRAPH") == "1"
	autoSource, autoOn := serveCUDABlackwellAutoGraph(getenv, be)
	if !flag && !envOn && !autoOn {
		return 0, "", false
	}
	source := autoSource
	if flag {
		source = "--cuda-graph"
	} else if envOn {
		source = "FAK_CUDA_GRAPH=1"
	}
	capacity = max(resolved, compute.GraphKVDefaultPositions)
	if cfg == nil {
		return capacity, fmt.Sprintf("decode replay requested by %s; KV graph capacity=%d positions; model geometry not read at startup", source, capacity), true
	}
	_, free, _ := compute.DeviceMemoryInfo(be)
	sizing := model.CUDAGraphKVSizingFor(*cfg, be, true, capacity, free)
	switch {
	case !sizing.Eligible:
		msg = fmt.Sprintf("decode replay requested by %s; sessions run uncaptured: ineligible (%s)", source, sizing.Reason)
	case !sizing.Prealloc.Preallocate:
		msg = fmt.Sprintf("decode replay requested by %s; sessions run uncaptured: ineligible (%s): prealloc=%d bytes per session at %d positions, free=%d bytes", source, sizing.Prealloc.Reason, sizing.Prealloc.Bytes, capacity, free)
	default:
		msg = fmt.Sprintf("decode replay enabled by %s; KV graph capacity=%d positions; prealloc=%d bytes per session over %d KV rows", source, capacity, sizing.Prealloc.Bytes, sizing.KVRows)
	}
	return capacity, msg, true
}
