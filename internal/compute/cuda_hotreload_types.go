package compute

import (
	"bytes"
	"container/list"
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
	Op                     string  `json:"op"`
	SourcePath             string  `json:"source_path,omitempty"`
	SourceCode             string  `json:"source_code,omitempty"`
	PTXBase64              string  `json:"ptx_base64,omitempty"`
	Symbol                 string  `json:"symbol,omitempty"`
	BlockDim               int     `json:"block_dim,omitempty"`
	SharedMemBytes         int     `json:"shared_mem_bytes,omitempty"`
	Arch                   string  `json:"arch,omitempty"`
	Parity                 *bool   `json:"parity,omitempty"`
	ParityTol              float64 `json:"parity_tol,omitempty"`
	BenchmarkIters         int     `json:"benchmark_iters,omitempty"`
	RollbackOnRegression   bool    `json:"rollback_on_regression,omitempty"`
	RegressionTolerancePct float64 `json:"regression_tolerance_pct,omitempty"`
}

type CUDAHotReloadReceipt struct {
	Op                 string  `json:"op"`
	Symbol             string  `json:"symbol"`
	Generation         int     `json:"generation"`
	PreviousGeneration int     `json:"previous_generation"`
	Status             string  `json:"status"`
	ArtifactDigest     string  `json:"artifact_digest,omitempty"`
	CompileMs          float64 `json:"compile_ms,omitempty"`
	EvalMs             float64 `json:"eval_ms,omitempty"`
	BaselineCached     bool    `json:"baseline_cached,omitempty"`
	ParityChecked      bool    `json:"parity_checked"`
	ParityPassed       bool    `json:"parity_passed"`
	MaxAbsDiff         float64 `json:"max_abs_diff"`
	BaselineUs         float64 `json:"baseline_us,omitempty"`
	SwappedUs          float64 `json:"swapped_us,omitempty"`
	SpeedupX           float64 `json:"speedup_x,omitempty"`
	Launches           uint64  `json:"launches"`
	Reason             string  `json:"reason,omitempty"`
}

type CUDAHotReloadBatchRequest struct {
	Op              string                 `json:"op"`
	Candidates      []CUDAHotReloadRequest `json:"candidates"`
	MaxConcurrency  int                    `json:"max_concurrency,omitempty"`
	ContinueOnError bool                   `json:"continue_on_error,omitempty"`
}

type CUDAHotReloadBatchReceipt struct {
	Op               string                 `json:"op"`
	WinnerIndex      int                    `json:"winner_index"`
	WinnerGeneration int                    `json:"winner_generation"`
	BaselineCached   bool                   `json:"baseline_cached"`
	TotalWallMs      float64                `json:"total_wall_ms"`
	CompileWallMs    float64                `json:"compile_wall_ms"`
	Results          []CUDAHotReloadReceipt `json:"results"`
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

func (r CUDAHotReloadRequest) regressionTolerancePct() float64 {
	if r.RegressionTolerancePct > 0 {
		return r.RegressionTolerancePct
	}
	return 2.0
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

const maxPTXCompileCacheEntries = 256

type ptxCacheEntry struct {
	key string
	ptx []byte
}

type ptxInflightCall struct {
	done chan struct{}
	ptx  []byte
	err  error
}

var (
	ptxCompileCacheMu sync.Mutex
	ptxCompileCache   = make(map[string]*list.Element)
	ptxCompileLRU     = list.New()

	ptxInflightMu sync.Mutex
	ptxInflight   = make(map[string]*ptxInflightCall)

	ptxCompileFunc = runNVCCCompile
)

func ptxCacheKey(arch string, srcBytes []byte) string {
	h := sha256.New()
	h.Write([]byte(strings.TrimSpace(arch)))
	h.Write([]byte{0})
	h.Write(srcBytes)
	return hex.EncodeToString(h.Sum(nil))
}

func ptxCacheGet(key string) ([]byte, bool) {
	ptxCompileCacheMu.Lock()
	defer ptxCompileCacheMu.Unlock()
	elem, ok := ptxCompileCache[key]
	if !ok {
		return nil, false
	}
	ptxCompileLRU.MoveToFront(elem)
	entry := elem.Value.(*ptxCacheEntry)
	return append([]byte(nil), entry.ptx...), true
}

func ptxCachePut(key string, ptx []byte) {
	ptxCompileCacheMu.Lock()
	defer ptxCompileCacheMu.Unlock()
	if elem, ok := ptxCompileCache[key]; ok {
		ptxCompileLRU.MoveToFront(elem)
		elem.Value.(*ptxCacheEntry).ptx = append([]byte(nil), ptx...)
		return
	}
	for ptxCompileLRU.Len() >= maxPTXCompileCacheEntries {
		back := ptxCompileLRU.Back()
		if back == nil {
			break
		}
		ptxCompileLRU.Remove(back)
		delete(ptxCompileCache, back.Value.(*ptxCacheEntry).key)
	}
	elem := ptxCompileLRU.PushFront(&ptxCacheEntry{
		key: key,
		ptx: append([]byte(nil), ptx...),
	})
	ptxCompileCache[key] = elem
}

func ptxDiskCacheDir() string {
	if dir := strings.TrimSpace(os.Getenv("FAK_PTX_CACHE_DIR")); dir != "" {
		return dir
	}
	return filepath.Join(os.TempDir(), "fak-ptx-cache")
}

func ptxDiskCacheRead(key string) ([]byte, bool) {
	dir := ptxDiskCacheDir()
	if dir == "" {
		return nil, false
	}
	data, err := os.ReadFile(filepath.Join(dir, key+".ptx"))
	if err != nil || len(data) == 0 {
		return nil, false
	}
	return data, true
}

func ptxDiskCacheWrite(key string, ptx []byte) {
	if len(ptx) == 0 {
		return
	}
	dir := ptxDiskCacheDir()
	if dir == "" {
		return
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return
	}
	tmp, err := os.CreateTemp(dir, key+".*.tmp")
	if err != nil {
		return
	}
	tmpName := tmp.Name()
	if _, err := tmp.Write(ptx); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return
	}
	_ = os.Rename(tmpName, filepath.Join(dir, key+".ptx"))
}

var errNVRTCUnavailable = errors.New("libnvrtc unavailable")

func runNVCCCompile(ctx context.Context, sourcePath, sourceCode string, srcBytes []byte, arch string) ([]byte, error) {
	if ptxBytes, err := compilePTXViaNVRTC(srcBytes, arch); err == nil && len(ptxBytes) > 0 {
		return ptxBytes, nil
	} else if err != nil && !errors.Is(err, errNVRTCUnavailable) {
		return nil, err
	}
	nvcc, err := findNVCCBinary()
	if err != nil {
		return nil, err
	}
	tmpDir, err := os.MkdirTemp("", "fak-cuda-hr-*")
	if err != nil {
		return nil, fmt.Errorf("create temp dir: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	srcFile := strings.TrimSpace(sourcePath)
	if strings.TrimSpace(sourceCode) != "" {
		srcFile = filepath.Join(tmpDir, "kernel.cu")
		if err := os.WriteFile(srcFile, srcBytes, 0o600); err != nil {
			return nil, fmt.Errorf("write kernel source: %w", err)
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
			return nil, fmt.Errorf("nvcc --ptx failed: %w: %s", err, msg)
		}
		return nil, fmt.Errorf("nvcc --ptx failed: %w", err)
	}

	ptxBytes, err := os.ReadFile(outPTX)
	if err != nil {
		return nil, fmt.Errorf("read compiled ptx: %w", err)
	}
	if len(ptxBytes) == 0 {
		return nil, errors.New("nvcc produced empty ptx")
	}
	return ptxBytes, nil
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
	if out, ok := ptxCacheGet(key); ok {
		return out, time.Since(start), nil
	}

	ptxInflightMu.Lock()
	if call, ok := ptxInflight[key]; ok {
		ptxInflightMu.Unlock()
		select {
		case <-call.done:
			if call.err != nil {
				return nil, time.Since(start), call.err
			}
			return append([]byte(nil), call.ptx...), time.Since(start), nil
		case <-ctx.Done():
			return nil, time.Since(start), ctx.Err()
		}
	}
	call := &ptxInflightCall{done: make(chan struct{})}
	ptxInflight[key] = call
	ptxInflightMu.Unlock()

	func() {
		defer func() {
			ptxInflightMu.Lock()
			delete(ptxInflight, key)
			ptxInflightMu.Unlock()
			close(call.done)
		}()

		if out, ok := ptxCacheGet(key); ok {
			call.ptx = out
			return
		}
		if out, ok := ptxDiskCacheRead(key); ok {
			ptxCachePut(key, out)
			call.ptx = out
			return
		}
		ptxBytes, err := ptxCompileFunc(ctx, sourcePath, sourceCode, srcBytes, arch)
		if err != nil {
			call.err = err
			return
		}
		ptxCachePut(key, ptxBytes)
		ptxDiskCacheWrite(key, ptxBytes)
		call.ptx = ptxBytes
	}()

	if call.err != nil {
		return nil, time.Since(start), call.err
	}
	return append([]byte(nil), call.ptx...), time.Since(start), nil
}
