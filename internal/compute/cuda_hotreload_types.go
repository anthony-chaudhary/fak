package compute

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

type CUDAHotReloadRequest struct {
	Op             string  `json:"op"`
	SourcePath     string  `json:"source_path,omitempty"`
	SourceCode     string  `json:"source_code,omitempty"`
	PTXBase64      string  `json:"ptx_base64,omitempty"`
	Symbol         string  `json:"symbol,omitempty"`
	BlockDim       int     `json:"block_dim,omitempty"`
	SharedMemBytes int     `json:"shared_mem_bytes,omitempty"`
	Arch           string  `json:"arch,omitempty"`
	Parity         *bool   `json:"parity,omitempty"`
	ParityTol      float64 `json:"parity_tol,omitempty"`
	BenchmarkIters int     `json:"benchmark_iters,omitempty"`
}

type CUDAHotReloadReceipt struct {
	Op                 string  `json:"op"`
	Symbol             string  `json:"symbol"`
	Generation         int     `json:"generation"`
	PreviousGeneration int     `json:"previous_generation"`
	Status             string  `json:"status"`
	ArtifactDigest     string  `json:"artifact_digest,omitempty"`
	CompileMs          float64 `json:"compile_ms,omitempty"`
	ParityChecked      bool    `json:"parity_checked"`
	ParityPassed       bool    `json:"parity_passed"`
	MaxAbsDiff         float64 `json:"max_abs_diff"`
	BaselineUs         float64 `json:"baseline_us,omitempty"`
	SwappedUs          float64 `json:"swapped_us,omitempty"`
	SpeedupX           float64 `json:"speedup_x,omitempty"`
	Launches           uint64  `json:"launches"`
	Reason             string  `json:"reason,omitempty"`
}

type CUDAHotReloadSlotStatus struct {
	Op             string `json:"op"`
	Active         bool   `json:"active"`
	Symbol         string `json:"symbol,omitempty"`
	Generation     int    `json:"generation"`
	ArtifactDigest string `json:"artifact_digest,omitempty"`
	BlockDim       int    `json:"block_dim,omitempty"`
	Launches       uint64 `json:"launches"`
}

const (
	cudaHRSlotRMSNorm = 0
	cudaHRSlotSwiGLU  = 1
	cudaHRSlotAdd     = 2
)

var cudaHROpNames = [3]string{"rmsnorm", "swiglu", "add"}

func parseCUDAHotReloadSlot(op string) (int, string, error) {
	switch strings.ToLower(strings.TrimSpace(op)) {
	case "rmsnorm":
		return cudaHRSlotRMSNorm, "rmsnorm", nil
	case "swiglu":
		return cudaHRSlotSwiGLU, "swiglu", nil
	case "add":
		return cudaHRSlotAdd, "add", nil
	default:
		return -1, "", fmt.Errorf("unsupported hot-reload op %q (use rmsnorm, swiglu, or add)", op)
	}
}

func defaultCUDAHotReloadSymbol(op string) string {
	return "k_" + op
}

func (r CUDAHotReloadRequest) parityEnabled() bool {
	if r.Parity == nil {
		return true
	}
	return *r.Parity
}

func (r CUDAHotReloadRequest) parityTolerance() float64 {
	if r.ParityTol > 0 {
		return r.ParityTol
	}
	return 1e-4
}

func (r CUDAHotReloadRequest) blockDimOrDefault() int {
	if r.BlockDim > 0 {
		return r.BlockDim
	}
	return 256
}

func (r CUDAHotReloadRequest) benchmarkItersOrDefault() int {
	if r.BenchmarkIters > 0 {
		return r.BenchmarkIters
	}
	return 50
}

func decodeCUDAHotReloadPTX(b64 string) ([]byte, error) {
	raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(b64))
	if err != nil {
		return nil, fmt.Errorf("decode ptx_base64: %w", err)
	}
	if len(raw) == 0 {
		return nil, errors.New("ptx_base64 decoded to empty payload")
	}
	return raw, nil
}

func sha256Digest(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func findNVCCBinary() (string, error) {
	if p, err := exec.LookPath("nvcc"); err == nil {
		return p, nil
	}
	for _, candidate := range []string{"/opt/cuda/bin/nvcc", "/usr/local/cuda/bin/nvcc"} {
		if st, err := os.Stat(candidate); err == nil && !st.IsDir() {
			return candidate, nil
		}
	}
	return "", errors.New("nvcc not found in PATH, /opt/cuda/bin/nvcc, or /usr/local/cuda/bin/nvcc")
}

const maxPTXCompileCacheEntries = 64

var (
	ptxCompileCacheMu sync.Mutex
	ptxCompileCache   = make(map[string][]byte)
)

func ptxCacheKey(arch string, srcBytes []byte) string {
	h := sha256.New()
	h.Write([]byte(strings.TrimSpace(arch)))
	h.Write([]byte{0})
	h.Write(srcBytes)
	return hex.EncodeToString(h.Sum(nil))
}

func CompileCUDAHotReloadPTX(ctx context.Context, sourcePath, sourceCode, arch string) ([]byte, time.Duration, error) {
	arch = strings.TrimSpace(arch)
	var srcBytes []byte
	if strings.TrimSpace(sourceCode) != "" {
		srcBytes = []byte(sourceCode)
	} else if p := strings.TrimSpace(sourcePath); p != "" {
		var err error
		srcBytes, err = os.ReadFile(p)
		if err != nil {
			return nil, 0, fmt.Errorf("read kernel source: %w", err)
		}
	} else {
		return nil, 0, errors.New("source_path, source_code, or ptx_base64 is required")
	}

	key := ptxCacheKey(arch, srcBytes)
	start := time.Now()
	ptxCompileCacheMu.Lock()
	if cached, ok := ptxCompileCache[key]; ok {
		out := append([]byte(nil), cached...)
		ptxCompileCacheMu.Unlock()
		return out, time.Since(start), nil
	}
	ptxCompileCacheMu.Unlock()

	nvcc, err := findNVCCBinary()
	if err != nil {
		return nil, 0, err
	}
	tmpDir, err := os.MkdirTemp("", "fak-cuda-hr-*")
	if err != nil {
		return nil, 0, fmt.Errorf("create temp dir: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	srcFile := strings.TrimSpace(sourcePath)
	if strings.TrimSpace(sourceCode) != "" {
		srcFile = filepath.Join(tmpDir, "kernel.cu")
		if err := os.WriteFile(srcFile, srcBytes, 0o600); err != nil {
			return nil, 0, fmt.Errorf("write kernel source: %w", err)
		}
	}

	outPTX := filepath.Join(tmpDir, "kernel.ptx")
	args := []string{"--ptx", "-O3"}
	if arch != "" {
		args = append(args, "-arch="+arch)
	}
	args = append(args, srcFile, "-o", outPTX)

	compileCtx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()

	cmd := exec.CommandContext(compileCtx, nvcc, args...)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		msg := strings.TrimSpace(stderr.String())
		if msg != "" {
			return nil, time.Since(start), fmt.Errorf("nvcc --ptx failed: %w: %s", err, msg)
		}
		return nil, time.Since(start), fmt.Errorf("nvcc --ptx failed: %w", err)
	}
	dur := time.Since(start)

	ptxBytes, err := os.ReadFile(outPTX)
	if err != nil {
		return nil, dur, fmt.Errorf("read compiled ptx: %w", err)
	}
	if len(ptxBytes) == 0 {
		return nil, dur, errors.New("nvcc produced empty ptx")
	}

	ptxCompileCacheMu.Lock()
	if len(ptxCompileCache) >= maxPTXCompileCacheEntries {
		clear(ptxCompileCache)
	}
	ptxCompileCache[key] = append([]byte(nil), ptxBytes...)
	ptxCompileCacheMu.Unlock()

	return ptxBytes, dur, nil
}
