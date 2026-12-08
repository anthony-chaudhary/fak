package compute

import (
	"os"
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

func TestCUDAFastInitApplyEnv(t *testing.T) {
	t.Setenv("CUDA_MODULE_LOADING", "")
	t.Setenv("CUDA_CACHE_PATH", "")
	t.Setenv("CUDA_CACHE_MAXSIZE", "")
	t.Setenv("CUDA_CACHE_DISABLE", "")

	cfg := ApplyCUDAFastInitEnv()
	if got := os.Getenv("CUDA_MODULE_LOADING"); got != DefaultCUDAModuleLoading {
		t.Fatalf("CUDA_MODULE_LOADING = %q, want %q", got, DefaultCUDAModuleLoading)
	}
	if got := os.Getenv("CUDA_CACHE_MAXSIZE"); got != DefaultCUDACacheMaxSize {
		t.Fatalf("CUDA_CACHE_MAXSIZE = %q, want %q", got, DefaultCUDACacheMaxSize)
	}
	if got := os.Getenv("CUDA_CACHE_PATH"); got == "" || got != cfg.CachePath {
		t.Fatalf("CUDA_CACHE_PATH = %q (cfg=%q), want non-empty matching path", got, cfg.CachePath)
	}
	if st, err := os.Stat(cfg.CachePath); err != nil || !st.IsDir() {
		t.Fatalf("expected cache dir %q to exist: err=%v", cfg.CachePath, err)
	}

	customCache := filepath.Join(t.TempDir(), "custom-cache")
	t.Setenv("CUDA_MODULE_LOADING", "EAGER")
	t.Setenv("CUDA_CACHE_PATH", customCache)
	t.Setenv("CUDA_CACHE_MAXSIZE", "123456")

	over := ApplyCUDAFastInitEnv()
	if over.ModuleLoading != "EAGER" || over.CachePath != customCache || over.CacheMaxSize != "123456" {
		t.Fatalf("ApplyCUDAFastInitEnv clobbered existing env: %+v", over)
	}
}

func TestCUDAFastInitNativeSM103BuildArches(t *testing.T) {
	prevCompiled := cudaCompiledBuildArch
	t.Cleanup(func() { cudaCompiledBuildArch = prevCompiled })
	cudaCompiledBuildArch = ""

	if IsNativeSM103Build(CUDABuildArches{Cubins: []cudaCC{{8, 9}}}) {
		t.Fatal("sm_89 single-arch build must not report NativeSM103")
	}
	if IsNativeSM103Build(CUDABuildArches{Cubins: []cudaCC{{9, 0}}}) {
		t.Fatal("sm_90 single-arch build must not report NativeSM103")
	}
	if IsNativeSM103Build(CUDABuildArches{Cubins: []cudaCC{{12, 0}}}) {
		t.Fatal("sm_120 single-arch build must not report NativeSM103")
	}
	if IsNativeSM103Build(CUDABuildArches{Cubins: []cudaCC{}}) {
		t.Fatal("empty cubin set must not report NativeSM103")
	}
	if !IsNativeSM103Build(CUDABuildArches{Cubins: []cudaCC{{10, 3}}}) {
		t.Fatal("sm_103 build must report NativeSM103")
	}
	if !IsNativeSM103Build(CUDABuildArches{Cubins: []cudaCC{{10, 0}}}) {
		t.Fatal("sm_100 build covers sm_103 natively via minor-forward SASS")
	}

	cases := []struct {
		arch string
		want bool
	}{
		{"", true},
		{"sm_89", false},
		{"sm_90", false},
		{"sm_120", false},
		{"sm_89,sm_90", false},
		{"invalid", false},
		{"sm_103", true},
		{"sm_103a", true},
		{"103", true},
		{"sm_100f", true},
		{"sm_89,sm_103", true},
	}
	for _, tc := range cases {
		cfg := ResolveCUDAFastInitConfig(
			func(k string) string {
				if k == "FAK_CUDA_ARCH" {
					return tc.arch
				}
				return ""
			},
			func() (string, error) { return "cache", nil },
		)
		if cfg.NativeSM103 != tc.want {
			t.Errorf("FAK_CUDA_ARCH=%q: NativeSM103 = %v, want %v", tc.arch, cfg.NativeSM103, tc.want)
		}
	}

	cudaCompiledBuildArch = "sm_89"
	compiledOff := ResolveCUDAFastInitConfig(
		func(string) string { return "" },
		func() (string, error) { return "cache", nil },
	)
	if compiledOff.NativeSM103 {
		t.Fatal("compiled sm_89 build must not report NativeSM103")
	}
	overrideOn := ResolveCUDAFastInitConfig(
		func(k string) string {
			if k == "FAK_CUDA_ARCH" {
				return "sm_103"
			}
			return ""
		},
		func() (string, error) { return "cache", nil },
	)
	if !overrideOn.NativeSM103 {
		t.Fatal("FAK_CUDA_ARCH=sm_103 override must report NativeSM103")
	}

	cudaCompiledBuildArch = ""
	t.Setenv("FAK_CUDA_ARCH", "sm_89")
	if IsNativeSM103Build(CUDABuildArches{}) {
		t.Fatal("zero CUDABuildArches must inspect FAK_CUDA_ARCH instead of always defaulting true")
	}
	t.Setenv("FAK_CUDA_ARCH", "sm_103")
	if !IsNativeSM103Build(CUDABuildArches{}) {
		t.Fatal("zero CUDABuildArches with FAK_CUDA_ARCH=sm_103 must return true")
	}
}
