package compute

import (
	"os"
	"path/filepath"
	"sync"
)

var cudaFastInitMu sync.Mutex

const (
	DefaultCUDAModuleLoading = "LAZY"
	DefaultCUDACacheMaxSize  = "4294967296"
)

type CUDAFastInitConfig struct {
	ModuleLoading string
	CachePath     string
	CacheMaxSize  string
	CacheDisabled bool
	NativeSM103   bool
}

func ResolveCUDAFastInitConfig(getenv func(string) string, userCacheDir func() (string, error)) CUDAFastInitConfig {
	if getenv == nil {
		getenv = os.Getenv
	}
	if userCacheDir == nil {
		userCacheDir = os.UserCacheDir
	}
	cfg := CUDAFastInitConfig{
		ModuleLoading: getenv("CUDA_MODULE_LOADING"),
		CachePath:     getenv("CUDA_CACHE_PATH"),
		CacheMaxSize:  getenv("CUDA_CACHE_MAXSIZE"),
		CacheDisabled: getenv("CUDA_CACHE_DISABLE") == "1",
		NativeSM103:   IsNativeSM103Build(CUDABuildArches{}),
	}
	if cfg.ModuleLoading == "" {
		cfg.ModuleLoading = DefaultCUDAModuleLoading
	}
	if !cfg.CacheDisabled {
		if cfg.CachePath == "" {
			if base, err := userCacheDir(); err == nil && base != "" {
				cfg.CachePath = filepath.Join(base, "fak", "cuda-cache")
			} else {
				cfg.CachePath = filepath.Join(os.TempDir(), "fak-cuda-cache")
			}
		}
		if cfg.CacheMaxSize == "" {
			cfg.CacheMaxSize = DefaultCUDACacheMaxSize
		}
	}
	return cfg
}

func ApplyCUDAFastInitEnv() CUDAFastInitConfig {
	cudaFastInitMu.Lock()
	defer cudaFastInitMu.Unlock()
	cfg := ResolveCUDAFastInitConfig(os.Getenv, os.UserCacheDir)
	if os.Getenv("CUDA_MODULE_LOADING") == "" && cfg.ModuleLoading != "" {
		_ = os.Setenv("CUDA_MODULE_LOADING", cfg.ModuleLoading)
	}
	if !cfg.CacheDisabled {
		if os.Getenv("CUDA_CACHE_PATH") == "" && cfg.CachePath != "" {
			_ = os.MkdirAll(cfg.CachePath, 0o755)
			_ = os.Setenv("CUDA_CACHE_PATH", cfg.CachePath)
		}
		if os.Getenv("CUDA_CACHE_MAXSIZE") == "" && cfg.CacheMaxSize != "" {
			_ = os.Setenv("CUDA_CACHE_MAXSIZE", cfg.CacheMaxSize)
		}
	}
	return cfg
}

func IsNativeSM103Build(build CUDABuildArches) bool {
	return build.classify(cudaCC{Major: 10, Minor: 3}) == CUDANative
}
