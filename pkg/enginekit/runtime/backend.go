package runtime

import (
	"fmt"
	"runtime"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// Backend identifies a compute execution backend for in-process inference.
type Backend string

const (
	BackendAuto   Backend = "auto"
	BackendCUDA   Backend = "cuda"
	BackendMetal  Backend = "metal"
	BackendVulkan Backend = "vulkan"
	BackendCPU    Backend = "cpu"
)

func resolveBackend(b Backend) (Backend, compute.Backend, error) {
	switch b {
	case "", BackendAuto:
		candidates := []Backend{BackendCUDA, BackendVulkan}
		if runtime.GOOS == "darwin" {
			candidates = []Backend{BackendMetal, BackendVulkan}
		}
		for _, cand := range candidates {
			if be, ok := compute.Lookup(string(cand)); ok && be != nil {
				return cand, be, nil
			}
		}
		return BackendCPU, pickCPUBackend(), nil
	case BackendCUDA, BackendMetal, BackendVulkan:
		be, ok := compute.Lookup(string(b))
		if !ok || be == nil {
			return "", nil, fmt.Errorf("enginekit/runtime: backend %q is not available (registered: %v)", b, compute.Registered())
		}
		return b, be, nil
	case BackendCPU:
		return BackendCPU, pickCPUBackend(), nil
	default:
		return "", nil, fmt.Errorf("enginekit/runtime: unsupported backend %q", b)
	}
}

func pickCPUBackend() compute.Backend {
	if be, ok := compute.Lookup("cpu-ref"); ok && be != nil {
		return be
	}
	return compute.Default()
}
