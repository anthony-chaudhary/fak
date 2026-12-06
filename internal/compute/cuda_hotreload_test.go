package compute

import (
	"container/list"
	"context"
	"encoding/base64"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestCUDAHotReloadSlotParsingAndDefaults(t *testing.T) {
	cases := []struct {
		in       string
		wantIdx  int
		wantName string
		wantErr  bool
	}{
		{"rmsnorm", cudaHRSlotRMSNorm, "rmsnorm", false},
		{"RMSNORM", cudaHRSlotRMSNorm, "rmsnorm", false},
		{"swiglu", cudaHRSlotSwiGLU, "swiglu", false},
		{"add", cudaHRSlotAdd, "add", false},
		{"unknown", -1, "", true},
	}
	for _, tc := range cases {
		idx, name, err := parseCUDAHotReloadSlot(tc.in)
		if (err != nil) != tc.wantErr {
			t.Fatalf("parseCUDAHotReloadSlot(%q) err=%v wantErr=%v", tc.in, err, tc.wantErr)
		}
		if idx != tc.wantIdx || name != tc.wantName {
			t.Fatalf("parseCUDAHotReloadSlot(%q) = (%d,%q), want (%d,%q)", tc.in, idx, name, tc.wantIdx, tc.wantName)
		}
	}

	var req CUDAHotReloadRequest
	if !req.parityEnabled() {
		t.Fatal("expected parityEnabled() to default to true")
	}
	if req.parityTolerance() != 1e-4 {
		t.Fatalf("parityTolerance() = %g, want 1e-4", req.parityTolerance())
	}
	if req.blockDimOrDefault() != 256 {
		t.Fatalf("blockDimOrDefault() = %d, want 256", req.blockDimOrDefault())
	}
	if req.benchmarkItersOrDefault() != 50 {
		t.Fatalf("benchmarkItersOrDefault() = %d, want 50", req.benchmarkItersOrDefault())
	}
	if got := defaultCUDAHotReloadSymbol("rmsnorm"); got != "k_rmsnorm" {
		t.Fatalf("defaultCUDAHotReloadSymbol(rmsnorm) = %q, want k_rmsnorm", got)
	}
}

func TestCUDAHotReloadPTXBase64Decode(t *testing.T) {
	raw := []byte(".version 8.0\n.target sm_120\n")
	enc := base64.StdEncoding.EncodeToString(raw)
	got, err := decodeCUDAHotReloadPTX(enc)
	if err != nil {
		t.Fatalf("decodeCUDAHotReloadPTX: %v", err)
	}
	if string(got) != string(raw) {
		t.Fatalf("decoded %q, want %q", string(got), string(raw))
	}
	if _, err := decodeCUDAHotReloadPTX("not-base64!!!"); err == nil {
		t.Fatal("expected error for invalid base64")
	}
}

func TestCUDAHotReloadABIDeclarationsMatchDefinitions(t *testing.T) {
	hdr, err := os.ReadFile("cuda_backend.h")
	if err != nil {
		t.Fatalf("read cuda_backend.h: %v", err)
	}
	cuh, err := os.ReadFile(filepath.Join("cuda", "hotreload_ptx.cuh"))
	if err != nil {
		t.Fatalf("read cuda/hotreload_ptx.cuh: %v", err)
	}
	fns := []string{
		"fcuda_hotreload_available",
		"fcuda_hotreload_load_ptx",
		"fcuda_hotreload_unload",
		"fcuda_hotreload_launches",
		"fcuda_hotreload_active",
	}
	for _, fn := range fns {
		if !strings.Contains(string(hdr), fn) {
			t.Fatalf("cuda_backend.h missing %s", fn)
		}
		if !strings.Contains(string(cuh), fn) {
			t.Fatalf("cuda/hotreload_ptx.cuh missing %s", fn)
		}
	}
}

func TestCUDAHotReloadPTXCacheKeyDeterminism(t *testing.T) {
	src := []byte(`extern "C" __global__ void k_add(float *d, const float *s, int n) {}`)
	k1 := ptxCacheKey("sm_120", src)
	k2 := ptxCacheKey(" sm_120 ", src)
	k3 := ptxCacheKey("sm_89", src)
	if k1 != k2 {
		t.Fatalf("expected trimmed arch keys to match: %s vs %s", k1, k2)
	}
	if k1 == k3 {
		t.Fatalf("expected different arch keys to differ: %s", k1)
	}
}

func resetPTXTestCaches() {
	ptxCompileCacheMu.Lock()
	ptxCompileCache = make(map[string]*list.Element)
	ptxCompileLRU = list.New()
	ptxCompileCacheMu.Unlock()
}

func TestCUDAHotReloadPTXCacheLRU(t *testing.T) {
	resetPTXTestCaches()
	t.Cleanup(resetPTXTestCaches)
	t.Setenv("FAK_PTX_CACHE_DIR", t.TempDir())

	if maxPTXCompileCacheEntries != 256 {
		t.Fatalf("maxPTXCompileCacheEntries = %d, want 256", maxPTXCompileCacheEntries)
	}

	var calls atomic.Int32
	origFn := ptxCompileFunc
	ptxCompileFunc = func(_ context.Context, _, _ string, srcBytes []byte, arch string) ([]byte, error) {
		calls.Add(1)
		return []byte("PTX:" + arch + ":" + string(srcBytes)), nil
	}
	t.Cleanup(func() { ptxCompileFunc = origFn })

	ctx := context.Background()
	for i := 0; i < maxPTXCompileCacheEntries; i++ {
		src := "kernel_" + string(rune('A'+i%26)) + "_" + string(rune('0'+i/26))
		if _, _, err := CompileCUDAHotReloadPTX(ctx, "", src, "sm_120"); err != nil {
			t.Fatalf("compile %d: %v", i, err)
		}
	}
	if got := calls.Load(); got != int32(maxPTXCompileCacheEntries) {
		t.Fatalf("compile calls = %d, want %d", got, maxPTXCompileCacheEntries)
	}

	firstSrc := "kernel_A_0"
	if _, _, err := CompileCUDAHotReloadPTX(ctx, "", firstSrc, "sm_120"); err != nil {
		t.Fatalf("re-read firstSrc: %v", err)
	}
	if got := calls.Load(); got != int32(maxPTXCompileCacheEntries) {
		t.Fatalf("expected memory LRU hit for firstSrc, calls = %d", got)
	}

	if _, _, err := CompileCUDAHotReloadPTX(ctx, "", "kernel_overflow", "sm_120"); err != nil {
		t.Fatalf("compile overflow: %v", err)
	}

	ptxCompileCacheMu.Lock()
	cacheLen := ptxCompileLRU.Len()
	_, firstInMem := ptxCompileCache[ptxCacheKey("sm_120", []byte(firstSrc))]
	_, secondInMem := ptxCompileCache[ptxCacheKey("sm_120", []byte("kernel_B_0"))]
	ptxCompileCacheMu.Unlock()

	if cacheLen != maxPTXCompileCacheEntries {
		t.Fatalf("cacheLen = %d, want %d", cacheLen, maxPTXCompileCacheEntries)
	}
	if !firstInMem {
		t.Fatal("expected recently accessed firstSrc to remain in LRU cache")
	}
	if secondInMem {
		t.Fatal("expected least-recently-used kernel_B_0 to be evicted from LRU cache")
	}
}

func TestCUDAHotReloadPTXDiskCache(t *testing.T) {
	resetPTXTestCaches()
	t.Cleanup(resetPTXTestCaches)
	cacheDir := t.TempDir()
	t.Setenv("FAK_PTX_CACHE_DIR", cacheDir)

	var calls atomic.Int32
	origFn := ptxCompileFunc
	ptxCompileFunc = func(_ context.Context, _, _ string, srcBytes []byte, arch string) ([]byte, error) {
		calls.Add(1)
		return []byte(".version 8.5\n// " + arch + " " + string(srcBytes)), nil
	}
	t.Cleanup(func() { ptxCompileFunc = origFn })

	ctx := context.Background()
	src := `extern "C" __global__ void k_disk() {}`
	ptx1, _, err := CompileCUDAHotReloadPTX(ctx, "", src, "sm_120")
	if err != nil {
		t.Fatalf("first compile: %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("calls = %d, want 1", calls.Load())
	}

	key := ptxCacheKey("sm_120", []byte(src))
	if _, err := os.Stat(filepath.Join(cacheDir, key+".ptx")); err != nil {
		t.Fatalf("expected disk cache file: %v", err)
	}

	resetPTXTestCaches()
	ptx2, _, err := CompileCUDAHotReloadPTX(ctx, "", src, "sm_120")
	if err != nil {
		t.Fatalf("second compile (disk hit): %v", err)
	}
	if calls.Load() != 1 {
		t.Fatalf("expected disk cache hit without nvcc call, calls = %d", calls.Load())
	}
	if string(ptx1) != string(ptx2) {
		t.Fatalf("disk cached PTX mismatch: %q vs %q", string(ptx1), string(ptx2))
	}
}

func TestCUDAHotReloadPTXSingleflight(t *testing.T) {
	resetPTXTestCaches()
	t.Cleanup(resetPTXTestCaches)
	t.Setenv("FAK_PTX_CACHE_DIR", t.TempDir())

	var calls atomic.Int32
	started := make(chan struct{})
	release := make(chan struct{})
	origFn := ptxCompileFunc
	ptxCompileFunc = func(_ context.Context, _, _ string, _ []byte, _ string) ([]byte, error) {
		if calls.Add(1) == 1 {
			close(started)
		}
		<-release
		return []byte(".version 8.5\n.target sm_120\n"), nil
	}
	t.Cleanup(func() { ptxCompileFunc = origFn })

	const workers = 8
	var wg sync.WaitGroup
	results := make([][]byte, workers)
	errs := make([]error, workers)
	src := `extern "C" __global__ void k_sf() {}`

	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			results[idx], _, errs[idx] = CompileCUDAHotReloadPTX(context.Background(), "", src, "sm_120")
		}(i)
	}

	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for singleflight leader")
	}
	time.Sleep(25 * time.Millisecond)
	close(release)
	wg.Wait()

	if got := calls.Load(); got != 1 {
		t.Fatalf("expected exactly 1 compile call across %d concurrent callers, got %d", workers, got)
	}
	for i := 0; i < workers; i++ {
		if errs[i] != nil {
			t.Fatalf("worker %d err: %v", i, errs[i])
		}
		if string(results[i]) != string(results[0]) {
			t.Fatalf("worker %d result mismatch", i)
		}
	}
}

func TestCUDAHotReloadRegressionToleranceAndBatchTypes(t *testing.T) {
	var req CUDAHotReloadRequest
	if req.regressionTolerancePct() != 2.0 {
		t.Fatalf("regressionTolerancePct() = %g, want 2.0", req.regressionTolerancePct())
	}
	req.RegressionTolerancePct = 5.5
	if req.regressionTolerancePct() != 5.5 {
		t.Fatalf("regressionTolerancePct() = %g, want 5.5", req.regressionTolerancePct())
	}

	batchReq := CUDAHotReloadBatchRequest{
		Op:              "rmsnorm",
		MaxConcurrency:  4,
		ContinueOnError: true,
		Candidates: []CUDAHotReloadRequest{
			{Op: "rmsnorm", RollbackOnRegression: true, RegressionTolerancePct: 3.0},
		},
	}
	raw, err := json.Marshal(batchReq)
	if err != nil {
		t.Fatalf("marshal batchReq: %v", err)
	}
	var decoded CUDAHotReloadBatchRequest
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal batchReq: %v", err)
	}
	if decoded.Op != "rmsnorm" || decoded.MaxConcurrency != 4 || !decoded.ContinueOnError || len(decoded.Candidates) != 1 {
		t.Fatalf("decoded batchReq mismatch: %+v", decoded)
	}

	rec, err := HotReloadCUDABatch(context.Background(), batchReq)
	if err == nil {
		t.Fatal("expected unsupported error on non-cuda build")
	}
	if rec.WinnerIndex != -1 {
		t.Fatalf("WinnerIndex = %d, want -1", rec.WinnerIndex)
	}
}
