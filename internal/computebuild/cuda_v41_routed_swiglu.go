package computebuild

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

type cudaV41RoutedSwiGLUKey struct{}

// The explicit SM90/SM120 candidate does not qualify public routed-SwiGLU
// capability: untagged builds never compile it, and each arch owes its own
// witness receipt before the tag may join that arch's default set.
// Preserve the same-repository oracle noncontracted binary32 operation order.
// These numeric flags apply to the monolithic object, including peer candidates.
func prepareCUDAV41RoutedSwiGLU(cfg *CUDAConfig) error {
	if err := requireCUDAV41Arch(cfg.Arch, "V4.1 routed-SwiGLU candidate"); err != nil {
		return err
	}
	if _, _, err := LoadCUDAArchMatrix(cfg.RepoRoot, cfg.Arch); err != nil {
		return err
	}
	for _, source := range []struct{ path, marker string }{
		{"internal/compute/cuda_kernels.cu", `#include "cuda_v41_routed_swiglu.cu"`},
		{"internal/compute/cuda_kernels.cu", "if (g_v41_routed_swiglu_uncertain) return true;"},
		{"internal/compute/cuda/runtime_memory.cuh", "g_v41_routed_swiglu_quarantine"},
		{"internal/compute/cuda/runtime_services.cuh", "g_v41_routed_swiglu_quarantine"},
		{"internal/compute/cuda_v41_routed_swiglu.cu", "#ifdef FAK_CUDA_V41_ROUTED_SWIGLU"},
		{"internal/compute/cuda_v41_routed_swiglu.go", "//go:build cuda && cgo && fak_cuda_v41_routed_swiglu"},
	} {
		data, err := os.ReadFile(filepath.Join(cfg.RepoRoot, source.path))
		if err != nil {
			return fmt.Errorf("V4.1 routed-SwiGLU candidate source %s: %w", source.path, err)
		}
		if !strings.Contains(string(data), source.marker) {
			return fmt.Errorf("V4.1 routed-SwiGLU candidate source %s lacks paired opt-in contract", source.path)
		}
	}
	return nil
}

func cudaV41RoutedSwiGLUFlags(ctx context.Context, args, env []string) ([]string, error) {
	enabled, _ := ctx.Value(cudaV41RoutedSwiGLUKey{}).(bool)
	if !enabled {
		return args, nil
	}
	effective := append([]string(nil), args...)
	for _, item := range env {
		key, value, ok := strings.Cut(item, "=")
		if ok && (key == "NVCC_PREPEND_FLAGS" || key == "NVCC_APPEND_FLAGS") {
			effective = append(effective, strings.Fields(value)...)
		}
	}
	for i, arg := range effective {
		arg = strings.Trim(arg, "\"'")
		key, value, assigned := strings.Cut(strings.TrimLeft(arg, "-"), "=")
		if key == "use_fast_math" {
			return nil, fmt.Errorf("V4.1 routed-SwiGLU candidate refuses fast math")
		}
		if key != "ftz" && key != "prec-div" && key != "prec-sqrt" && key != "fmad" {
			continue
		}
		if !assigned && i+1 < len(effective) {
			value = strings.Trim(effective[i+1], "\"'")
		}
		want := "true"
		if key == "ftz" || key == "fmad" {
			want = "false"
		}
		if value != want {
			return nil, fmt.Errorf("V4.1 routed-SwiGLU candidate requires %s=%s (got %q)", key, want, value)
		}
	}
	// The define plus any strict numeric flag the router has not supplied. The router
	// appends the same set only under its own ctx key, which FAK_CUDA_V41=0 can switch
	// off. Union parity against the per-pick path must be re-witnessed on device.
	return cudaV41AppendMissingStrictNumeric(append(args, "-DFAK_CUDA_V41_ROUTED_SWIGLU"), env), nil
}

func cudaV41RoutedSwiGLUTags(cfg *CUDAConfig, tags string) string {
	if cfg.EnableV41RoutedSwiGLU {
		return tags + ",fak_cuda_v41_routed_swiglu"
	}
	return tags
}
