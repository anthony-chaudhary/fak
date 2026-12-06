package compute

import (
	"path/filepath"
	"testing"
)

func TestCUDAFastInitDefaultsAndOverrides(t *testing.T) {
	cfg := ResolveCUDAFastInitConfig(
		func(string) string { return "" },
		func() (string, error) { return filepath.Join("tmp", "cache"), nil },
	)
	if cfg.ModuleLoading != DefaultCUDAModuleLoading {
		t.Fatalf("ModuleLoading = %q, want %q", cfg.ModuleLoading, DefaultCUDAModuleLoading)
	}
	wantCache := filepath.Join("tmp", "cache", "fak", "cuda-cache")
	if cfg.CachePath != wantCache {
		t.Fatalf("CachePath = %q, want %q", cfg.CachePath, wantCache)
	}
	if cfg.CacheMaxSize != DefaultCUDACacheMaxSize {
		t.Fatalf("CacheMaxSize = %q, want %q", cfg.CacheMaxSize, DefaultCUDACacheMaxSize)
	}
	if !cfg.NativeSM103 {
		t.Fatalf("expected default build arches to cover sm_103 natively")
	}

	env := map[string]string{
		"CUDA_MODULE_LOADING": "EAGER",
		"CUDA_CACHE_PATH":     "/nvme/cuda-cache",
		"CUDA_CACHE_MAXSIZE":  "1073741824",
	}
	over := ResolveCUDAFastInitConfig(
		func(k string) string { return env[k] },
		func() (string, error) { return "ignored", nil },
	)
	if over.ModuleLoading != "EAGER" || over.CachePath != "/nvme/cuda-cache" || over.CacheMaxSize != "1073741824" {
		t.Fatalf("overrides not respected: %+v", over)
	}

	disabled := ResolveCUDAFastInitConfig(
		func(k string) string {
			if k == "CUDA_CACHE_DISABLE" {
				return "1"
			}
			return ""
		},
		func() (string, error) { return "ignored", nil },
	)
	if !disabled.CacheDisabled || disabled.CachePath != "" || disabled.CacheMaxSize != "" {
		t.Fatalf("CUDA_CACHE_DISABLE=1 not respected: %+v", disabled)
	}
	if disabled.ModuleLoading != DefaultCUDAModuleLoading {
		t.Fatalf("expected LAZY module loading even when cache disabled, got %q", disabled.ModuleLoading)
	}
}
