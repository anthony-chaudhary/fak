package compute

import (
	"container/list"
	"context"
	"encoding/base64"
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"os"
	"path/filepath"
	"regexp"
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
		{"argmax", cudaHRSlotArgmax, "argmax", false},
		{"q4k_gemv", cudaHRSlotQ4KGEMV, "q4k_gemv", false},
		{"q8_0_gemv", cudaHRSlotQ80GEMV, "q8_0_gemv", false},
		{"rope", cudaHRSlotRoPE, "rope", false},
		{"flash_attention", cudaHRSlotFlashAttention, "flash_attention", false},
		{"gdn_decode", cudaHRSlotGDNDecode, "gdn_decode", false},
		{"GDN_DECODE", cudaHRSlotGDNDecode, "gdn_decode", false},
		{"routed_expert_gemv", cudaHRSlotRoutedExpertGEMV, "routed_expert_gemv", false},
		{"qknorm_rope_cache", cudaHRSlotQKNormRoPECache, "qknorm_rope_cache", false},
		{"ple_hash", cudaHRSlotPLEHash, "ple_hash", false},
		{"q4k_mmvq", cudaHRSlotQ4KMMVQ, "q4k_mmvq", false},
		{"Q4K_MMVQ", cudaHRSlotQ4KMMVQ, "q4k_mmvq", false},
		{"q6k_lm_head", cudaHRSlotQ6KLMHead, "q6k_lm_head", false},
		{"gdn_ssm_decode", cudaHRSlotGDNSSMDecode, "gdn_ssm_decode", false},
		{"q4k_mmq_prefill", cudaHRSlotQ4KMMQPrefill, "q4k_mmq_prefill", false},
		{"Q4K_MMQ_PREFILL", cudaHRSlotQ4KMMQPrefill, "q4k_mmq_prefill", false},
		{"cascade_attend", cudaHRSlotCascadeAttend, "cascade_attend", false},
		{"q8_0_mmq_prefill", cudaHRSlotQ80MMQPrefill, "q8_0_mmq_prefill", false},
		{"inkling2_iq_expert_gemv", cudaHRSlotInkling2IQExpertGEMV, "inkling2_iq_expert_gemv", false},
		{"INKLING2_IQ_EXPERT_GEMV", cudaHRSlotInkling2IQExpertGEMV, "inkling2_iq_expert_gemv", false},
		{"inkling2_attend_decode", cudaHRSlotInkling2AttendDecode, "inkling2_attend_decode", false},
		{"INKLING2_ATTEND_DECODE", cudaHRSlotInkling2AttendDecode, "inkling2_attend_decode", false},
		{"unknown", -1, "", true},
	}
	if len(cudaHROpNames) != cudaHRSlotCount || cudaHRSlotCount != 20 {
		t.Fatalf("cudaHROpNames len=%d count=%d, want 20", len(cudaHROpNames), cudaHRSlotCount)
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
	for _, op := range []string{"rmsnorm", "gdn_decode", "routed_expert_gemv", "qknorm_rope_cache", "ple_hash", "q4k_mmvq", "q6k_lm_head", "gdn_ssm_decode", "q4k_mmq_prefill", "cascade_attend", "q8_0_mmq_prefill", "inkling2_iq_expert_gemv", "inkling2_attend_decode"} {
		if got := defaultCUDAHotReloadSymbol(op); got != "k_"+op {
			t.Fatalf("defaultCUDAHotReloadSymbol(%s) = %q, want k_%s", op, got, op)
		}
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
		"fcuda_hotreload_bind_slot",
		"fcuda_hotreload_unload",
		"fcuda_hotreload_launches",
		"fcuda_hotreload_reset_launches",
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

	enums := []string{
		"FCUDA_HR_RMSNORM = 0",
		"FCUDA_HR_SWIGLU = 1",
		"FCUDA_HR_ADD = 2",
		"FCUDA_HR_ARGMAX = 3",
		"FCUDA_HR_Q4K_GEMV = 4",
		"FCUDA_HR_Q8_0_GEMV = 5",
		"FCUDA_HR_ROPE = 6",
		"FCUDA_HR_FLASH_ATTENTION = 7",
		"FCUDA_HR_GDN_DECODE = 8",
		"FCUDA_HR_ROUTED_EXPERT_GEMV = 9",
		"FCUDA_HR_QKNORM_ROPE_CACHE = 10",
		"FCUDA_HR_PLE_HASH = 11",
		"FCUDA_HR_Q4K_MMVQ = 12",
		"FCUDA_HR_Q6K_LM_HEAD = 13",
		"FCUDA_HR_GDN_SSM_DECODE = 14",
		"FCUDA_HR_Q4K_MMQ_PREFILL = 15",
		"FCUDA_HR_CASCADE_ATTEND = 16",
		"FCUDA_HR_Q8_0_MMQ_PREFILL = 17",
		"FCUDA_HR_INKLING2_IQ_EXPERT_GEMV = 18",
		"FCUDA_HR_INKLING2_ATTEND_DECODE = 19",
		"FCUDA_HR_SLOT_COUNT = 20",
		"fcuda_hotreload_try_ple_hash",
		"fcuda_get_q4k_decode_arm",
		"fcuda_q4k_mmvq_matmul_f32",
	}
	for _, sym := range enums {
		if !strings.Contains(string(hdr), sym) {
			t.Fatalf("cuda_backend.h missing enum %q", sym)
		}
	}

	cuhStr := string(cuh)
	ifdefIdx := strings.Index(cuhStr, "#ifdef __linux__")
	elseIdx := strings.Index(cuhStr, "#else")
	if ifdefIdx < 0 || elseIdx <= ifdefIdx {
		t.Fatalf("cuda/hotreload_ptx.cuh missing #ifdef __linux__ / #else structure")
	}
	linuxSection := cuhStr[ifdefIdx:elseIdx]
	stubSection := cuhStr[elseIdx:]
	for _, helper := range []string{
		"fcuda_hotreload_available",
		"fcuda_hotreload_load_ptx",
		"fcuda_hotreload_bind_slot",
		"fcuda_hotreload_unload",
		"fcuda_hotreload_launches",
		"fcuda_hotreload_reset_launches",
		"fcuda_hotreload_active",
		"fcuda_hotreload_active_mask",
		"fcuda_hotreload_graph_generation",
		"fcuda_hotreload_slot_generation",
		"fcuda_hotreload_try_rmsnorm",
		"fcuda_hotreload_try_swiglu",
		"fcuda_hotreload_try_add",
		"fcuda_hotreload_try_argmax",
		"fcuda_hotreload_try_q4k_gemv",
		"fcuda_hotreload_try_q8_0_gemv",
		"fcuda_hotreload_try_rope",
		"fcuda_hotreload_try_flash_attention",
		"fcuda_hotreload_try_gdn_decode",
		"fcuda_hotreload_try_routed_expert_gemv",
		"fcuda_hotreload_try_qknorm_rope_cache",
		"fcuda_hotreload_try_ple_hash",
		"fcuda_hotreload_try_q4k_mmvq",
		"fcuda_hotreload_try_q6k_lm_head",
		"fcuda_hotreload_try_gdn_ssm_decode",
		"fcuda_hotreload_try_q4k_mmq_prefill",
		"fcuda_hotreload_try_cascade_attend",
		"fcuda_hotreload_try_q8_0_mmq_prefill",
		"fcuda_hotreload_try_inkling2_iq_expert_gemv",
		"fcuda_hotreload_try_inkling2_attend_decode",
	} {
		if !strings.Contains(linuxSection, helper) {
			t.Fatalf("cuda/hotreload_ptx.cuh linux section missing %s", helper)
		}
		if !strings.Contains(stubSection, helper) {
			t.Fatalf("cuda/hotreload_ptx.cuh stub section missing %s", helper)
		}
	}
}

func TestNVRTCArchFlagNormalization(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"  ", ""},
		{"sm_89", "--gpu-architecture=compute_89"},
		{"sm_103", "--gpu-architecture=compute_103"},
		{"sm_103a", "--gpu-architecture=compute_103a"},
		{" SM_103A ", "--gpu-architecture=compute_103a"},
		{"sm_103f", "--gpu-architecture=compute_103f"},
		{" SM_103F ", "--gpu-architecture=compute_103f"},
		{"sm_120", "--gpu-architecture=compute_120"},
		{"compute_103", "--gpu-architecture=compute_103"},
		{"compute_103a", "--gpu-architecture=compute_103a"},
		{"compute_103f", "--gpu-architecture=compute_103f"},
	}
	for _, tc := range cases {
		if got := nvrtcArchFlag(tc.in); got != tc.want {
			t.Fatalf("nvrtcArchFlag(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	resetPTXTestCaches()
	t.Cleanup(resetPTXTestCaches)
	t.Setenv("FAK_PTX_CACHE_DIR", t.TempDir())
	var seenArches []string
	origFn := ptxCompileFunc
	ptxCompileFunc = func(_ context.Context, _, _ string, _ []byte, arch string) ([]byte, error) {
		seenArches = append(seenArches, arch)
		return []byte(".version 8.7\n.target " + arch + "\n"), nil
	}
	t.Cleanup(func() { ptxCompileFunc = origFn })
	for _, arch := range []string{"sm_103", "SM_103", "sm_103a", "sm_103f", "compute_103"} {
		ptx, _, err := CompileCUDAHotReloadPTX(context.Background(), "", `extern "C" __global__ void k_sm103() {}`, arch)
		if err != nil || len(ptx) == 0 {
			t.Fatalf("CompileCUDAHotReloadPTX(%q) = (%d bytes, %v)", arch, len(ptx), err)
		}
	}
	wantCompiled := []string{"sm_103", "sm_103a", "sm_103f", "compute_103"}
	if len(seenArches) != len(wantCompiled) {
		t.Fatalf("compiled arches = %v, want %v", seenArches, wantCompiled)
	}
	for i, w := range wantCompiled {
		if seenArches[i] != w {
			t.Fatalf("compiled arch[%d] = %q, want %q", i, seenArches[i], w)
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

func TestCUDAHotReloadGraphResetOnLoadAndRestore(t *testing.T) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "cuda_hotreload_cuda.go", nil, 0)
	if err != nil {
		t.Fatalf("parse cuda_hotreload_cuda.go: %v", err)
	}

	checkResetAfter := func(funcName, targetCall string) {
		t.Helper()
		var fn *ast.FuncDecl
		for _, decl := range file.Decls {
			if d, ok := decl.(*ast.FuncDecl); ok && d.Name.Name == funcName {
				fn = d
				break
			}
		}
		if fn == nil {
			t.Fatalf("function %s not found", funcName)
		}
		resetPos := token.NoPos
		targetPos := token.NoPos
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			sel, ok := call.Fun.(*ast.SelectorExpr)
			if !ok {
				return true
			}
			ident, ok := sel.X.(*ast.Ident)
			if !ok || ident.Name != "C" {
				return true
			}
			if sel.Sel.Name == "fcuda_graph_reset" && resetPos == token.NoPos {
				resetPos = call.Pos()
			}
			if sel.Sel.Name == targetCall && targetPos == token.NoPos {
				targetPos = call.Pos()
			}
			return true
		})
		if resetPos == token.NoPos {
			t.Fatalf("%s missing C.fcuda_graph_reset()", funcName)
		}
		if targetPos == token.NoPos {
			t.Fatalf("%s missing C.%s()", funcName, targetCall)
		}
		if resetPos <= targetPos {
			t.Fatalf("%s must call C.fcuda_graph_reset() after C.%s()", funcName, targetCall)
		}
	}

	checkResetAfter("loadPTXIntoSlot", "fcuda_hotreload_load_ptx")
	checkResetAfter("restoreCUDAHotReloadSlotLocked", "fcuda_hotreload_unload")
}

func TestCUDAHotReloadBatchPrepopulatesDistinctIterBaselines(t *testing.T) {
	prev := cudaHRSlotEntry{generation: 0, symbol: "builtin"}
	slotState := &cudaHRSlotState{history: []cudaHRSlotEntry{prev}}

	activeKernel := "prev"
	benchCalls := 0
	benchFn := func(iters int) ([]float32, float64, error) {
		benchCalls++
		if activeKernel != "prev" {
			t.Fatalf("baseline benchmark ran while %q was active instead of prev", activeKernel)
		}
		return []float32{1.0, float32(iters)}, float64(iters) * 10.0, nil
	}

	candidates := []CUDAHotReloadRequest{
		{Op: "rmsnorm", BenchmarkIters: 10},
		{Op: "rmsnorm", BenchmarkIters: 20},
		{Op: "rmsnorm", BenchmarkIters: 10},
		{Op: "rmsnorm", BenchmarkIters: 30},
	}
	skip := []bool{false, false, false, true}

	prepop := prepopulateBatchBaselines(slotState, prev, candidates, skip, true, benchFn)
	if benchCalls != 2 {
		t.Fatalf("prepopulate benchCalls = %d, want 2 (10 and 20, skipping 30)", benchCalls)
	}

	out0, us0, cached0, err := prepop.lookupBaseline(slotState, prev, 10, benchFn)
	if err != nil || cached0 || out0[0] != 1.0 || out0[1] != 10 || us0 != 100.0 {
		t.Fatalf("cand0 baseline = (%v, %g, %v, %v), want ([1 10], 100, false, nil)", out0, us0, cached0, err)
	}
	activeKernel = "cand0"

	out1, us1, cached1, err := prepop.lookupBaseline(slotState, prev, 20, benchFn)
	if err != nil || cached1 || out1[0] != 1.0 || out1[1] != 20 || us1 != 200.0 {
		t.Fatalf("cand1 baseline = (%v, %g, %v, %v), want ([1 20], 200, false, nil)", out1, us1, cached1, err)
	}
	activeKernel = "cand1"

	out2, us2, cached2, err := prepop.lookupBaseline(slotState, prev, 10, benchFn)
	if err != nil || !cached2 || out2[0] != 1.0 || out2[1] != 10 || us2 != 100.0 {
		t.Fatalf("cand2 baseline = (%v, %g, %v, %v), want ([1 10], 100, true, nil)", out2, us2, cached2, err)
	}
	if benchCalls != 2 {
		t.Fatalf("total benchCalls = %d, want 2 (no candidate benchmarked as baseline)", benchCalls)
	}
}

func TestCUDAHotReloadBaselineCacheRollbackAndReapply(t *testing.T) {
	gen0 := cudaHRSlotEntry{generation: 0, symbol: "builtin"}
	gen1A := cudaHRSlotEntry{generation: 1, symbol: "k_rmsnorm", blockDim: 256, digest: "sha256:aaa"}
	gen1B := cudaHRSlotEntry{generation: 1, symbol: "k_rmsnorm", blockDim: 256, digest: "sha256:bbb"}

	slotState := &cudaHRSlotState{history: []cudaHRSlotEntry{gen0, gen1A}}

	if _, _, _, err := getOrRunBaselineWithBench(slotState, gen0, 50, func(int) ([]float32, float64, error) {
		return []float32{0.5}, 50.0, nil
	}); err != nil {
		t.Fatalf("gen0 baseline: %v", err)
	}
	if _, _, _, err := getOrRunBaselineWithBench(slotState, gen1A, 50, func(int) ([]float32, float64, error) {
		return []float32{1.5}, 40.0, nil
	}); err != nil {
		t.Fatalf("gen1A baseline: %v", err)
	}

	outB, usB, cachedB, err := getOrRunBaselineWithBench(slotState, gen1B, 50, func(int) ([]float32, float64, error) {
		return []float32{2.5}, 30.0, nil
	})
	if err != nil {
		t.Fatalf("gen1B baseline: %v", err)
	}
	if cachedB {
		t.Fatal("expected gen1B with different digest to miss gen1A cached baseline")
	}
	if outB[0] != 2.5 || usB != 30.0 {
		t.Fatalf("gen1B baseline = (%v, %g), want ([2.5], 30)", outB, usB)
	}

	slotState.pruneBaselinesAfter(0)
	if len(slotState.baselines) != 1 {
		t.Fatalf("baselines after prune(0) = %d, want 1", len(slotState.baselines))
	}
	if _, ok := slotState.baselines[makeCUDAHRBaselineKey(gen0, 50)]; !ok {
		t.Fatal("expected gen0 baseline to survive prune(0)")
	}
	if _, ok := slotState.baselines[makeCUDAHRBaselineKey(gen1A, 50)]; ok {
		t.Fatal("expected gen1A baseline to be pruned after rollback to gen0")
	}
	if _, ok := slotState.baselines[makeCUDAHRBaselineKey(gen1B, 50)]; ok {
		t.Fatal("expected gen1B baseline to be pruned after rollback to gen0")
	}
}

func TestCUDAHotReloadPTXCacheKeyCompilerIdentityAndTmpCleanup(t *testing.T) {
	src := []byte(`extern "C" __global__ void k_add(float *d, const float *s, int n) {}`)
	kNVRTC := ptxCacheKeyWithCompiler("nvrtc:12.8", "sm_120", src)
	kNVCC128 := ptxCacheKeyWithCompiler("nvcc:12.8", "sm_120", src)
	kNVCC126 := ptxCacheKeyWithCompiler("nvcc:12.6", "sm_120", src)
	if kNVRTC == kNVCC128 {
		t.Fatal("expected nvrtc and nvcc cache keys to differ")
	}
	if kNVCC128 == kNVCC126 {
		t.Fatal("expected different nvcc version cache keys to differ")
	}

	origOnce := ptxCompilerIDOnce
	origVal := ptxCompilerIDVal
	origFn := ptxCompilerIDFunc
	var idCalls atomic.Int32
	ptxCompilerIDOnce = new(sync.Once)
	ptxCompilerIDVal = ""
	ptxCompilerIDFunc = func() string {
		idCalls.Add(1)
		return "nvcc:test-12.9"
	}
	t.Cleanup(func() {
		ptxCompilerIDOnce = origOnce
		ptxCompilerIDVal = origVal
		ptxCompilerIDFunc = origFn
	})

	k1 := ptxCacheKey("sm_120", src)
	k2 := ptxCacheKey("sm_120", src)
	if k1 != k2 || k1 != ptxCacheKeyWithCompiler("nvcc:test-12.9", "sm_120", src) {
		t.Fatalf("ptxCacheKey did not incorporate cached compiler identity: %s vs %s", k1, k2)
	}
	if got := idCalls.Load(); got != 1 {
		t.Fatalf("ptxCompilerIDFunc called %d times, want 1", got)
	}

	cacheDir := t.TempDir()
	t.Setenv("FAK_PTX_CACHE_DIR", cacheDir)
	blocker := filepath.Join(cacheDir, "rename_fail.ptx")
	if err := os.MkdirAll(filepath.Join(blocker, "nested"), 0o755); err != nil {
		t.Fatalf("mkdir blocker: %v", err)
	}
	ptxDiskCacheWrite("rename_fail", []byte(".version 8.5\n"))

	entries, err := os.ReadDir(cacheDir)
	if err != nil {
		t.Fatalf("readdir cacheDir: %v", err)
	}
	for _, entry := range entries {
		if strings.HasSuffix(entry.Name(), ".tmp") {
			t.Fatalf("leaked temp file after failed rename: %s", entry.Name())
		}
	}
}

func TestCUDAHotReloadGraphGenerationContract(t *testing.T) {
	hotreloadSrc, err := os.ReadFile(filepath.Join("cuda", "hotreload_ptx.cuh"))
	if err != nil {
		t.Fatalf("read cuda/hotreload_ptx.cuh: %v", err)
	}
	hotreloadText := string(hotreloadSrc)
	for _, required := range []string{
		"uint64_t generation;",
		"static uint64_t g_hr_graph_generation = 0;",
		"fcuda_hotreload_graph_generation",
		"fcuda_hotreload_slot_generation",
		"g_hr_graph_generation++;",
		"g_hr_slots[slot].generation = g_hr_graph_generation;",
	} {
		if !strings.Contains(hotreloadText, required) {
			t.Fatalf("cuda/hotreload_ptx.cuh missing %q", required)
		}
	}
	if strings.Count(hotreloadText, "g_hr_graph_generation++;") != 2 {
		t.Fatalf("expected g_hr_graph_generation++ in both load and unload, got %d", strings.Count(hotreloadText, "g_hr_graph_generation++;"))
	}

	graphOnceSrc, err := os.ReadFile(filepath.Join("cuda", "graph_capture_once.cuh"))
	if err != nil {
		t.Fatalf("read cuda/graph_capture_once.cuh: %v", err)
	}
	graphOnceText := string(graphOnceSrc)
	if !strings.Contains(graphOnceText, "uint64_t hotreload_generation;") {
		t.Fatal("cuda/graph_capture_once.cuh missing hotreload_generation field")
	}
	for _, fn := range []string{"fak_graph_once_begin", "fak_graph_once_end", "fak_graph_once_replay", "fak_graph_once_copy_input"} {
		body := hrCUDAFunctionBody(t, graphOnceText, fn)
		if !strings.Contains(body, "fcuda_hotreload_graph_generation()") {
			t.Fatalf("%s missing fcuda_hotreload_graph_generation() check", fn)
		}
	}

	gdnSrc, err := os.ReadFile(filepath.Join("cuda", "graph_gdn_capture.cuh"))
	if err != nil {
		t.Fatalf("read cuda/graph_gdn_capture.cuh: %v", err)
	}
	gdnText := string(gdnSrc)
	for _, fn := range []string{"graph_gdn_manifest_check", "fak_graph_once_gdn_record"} {
		body := hrCUDAFunctionBody(t, gdnText, fn)
		if !strings.Contains(body, "fcuda_hotreload_graph_generation()") {
			t.Fatalf("%s missing fcuda_hotreload_graph_generation() check", fn)
		}
	}
}

func hrCUDAFunctionBody(t *testing.T, src, fn string) string {
	t.Helper()
	start := strings.Index(src, fn+"(")
	if start < 0 {
		t.Fatalf("function %s not found", fn)
	}
	open := strings.Index(src[start:], "{")
	if open < 0 {
		t.Fatalf("function %s has no body", fn)
	}
	depth := 0
	for i := start + open; i < len(src); i++ {
		switch src[i] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return src[start+open : i+1]
			}
		}
	}
	t.Fatalf("function %s body is unbalanced", fn)
	return ""
}

func TestCUDAHotReloadSlotStatusTelemetry(t *testing.T) {
	status := CUDAHotReloadSlotStatus{
		Op:                    "rmsnorm",
		Active:                true,
		Symbol:                "k_rmsnorm",
		Generation:            2,
		ActiveGraphGeneration: 5,
		NVRTCCompileMs:        12.5,
		Launches:              42,
		LiveDecodeLaunches:    42,
	}
	raw, err := json.Marshal(status)
	if err != nil {
		t.Fatalf("marshal CUDAHotReloadSlotStatus: %v", err)
	}
	var decoded map[string]any
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatalf("unmarshal CUDAHotReloadSlotStatus: %v", err)
	}
	for _, key := range []string{"active_graph_generation", "nvrtc_compile_ms", "live_decode_launches"} {
		if _, ok := decoded[key]; !ok {
			t.Fatalf("CUDAHotReloadSlotStatus JSON missing %q: %s", key, string(raw))
		}
	}

	_, slots := CUDAHotReloadStatus()
	if len(slots) != cudaHRSlotCount {
		t.Fatalf("CUDAHotReloadStatus len = %d, want %d", len(slots), cudaHRSlotCount)
	}

	cudaSrc, err := os.ReadFile("cuda_hotreload_cuda.go")
	if err != nil {
		t.Fatalf("read cuda_hotreload_cuda.go: %v", err)
	}
	cudaText := string(cudaSrc)
	for _, required := range []string{
		"cudaHRGraphGeneration",
		"ActiveGraphGeneration:",
		"NVRTCCompileMs:",
		"LiveDecodeLaunches:",
	} {
		if !strings.Contains(cudaText, required) {
			t.Fatalf("cuda_hotreload_cuda.go missing %q", required)
		}
	}
}

func TestCUDAHotReloadHybridSlotsWiring(t *testing.T) {
	checks := []struct {
		file   string
		needle string
	}{
		{filepath.Join("cuda", "qwen35_gdn.cuh"), "fcuda_hotreload_try_gdn_decode("},
		{filepath.Join("cuda", "qwen35_gdn.cuh"), "fcuda_hotreload_try_gdn_ssm_decode("},
		{filepath.Join("cuda", "qwen35_gdn.cuh"), "!fcuda_hotreload_active(FCUDA_HR_GDN_SSM_DECODE)"},
		{filepath.Join("cuda", "gdn_decode_vllm.cuh"), "fcuda_hotreload_try_gdn_decode("},
		{filepath.Join("cuda", "q4k_mmvq.cuh"), "fcuda_hotreload_try_q4k_mmvq("},
		{filepath.Join("cuda", "quant_matmul.cuh"), "fcuda_hotreload_try_q6k_lm_head("},
		{filepath.Join("cuda", "quant_matmul.cuh"), "fcuda_hotreload_try_q4k_mmq_prefill("},
		{filepath.Join("cuda", "quant_matmul.cuh"), "fcuda_hotreload_try_q8_0_mmq_prefill("},
		{filepath.Join("cuda", "inkling2_loop.cuh"), "fcuda_hotreload_try_cascade_attend("},
		{filepath.Join("cuda", "inkling2_expert_gemv.cuh"), "fcuda_hotreload_try_routed_expert_gemv("},
		{filepath.Join("cuda", "inkling2_expert_gemv.cuh"), "fcuda_hotreload_try_inkling2_iq_expert_gemv("},
		{filepath.Join("cuda", "inkling2_loop.cuh"), "fcuda_hotreload_try_inkling2_attend_decode("},
		{filepath.Join("cuda", "qwen35_qknorm_rope_cache_vllm.cuh"), "fcuda_hotreload_try_qknorm_rope_cache("},
		{"cuda_qwen4exp_ple_hash_cuda.go", "C.fcuda_hotreload_try_ple_hash("},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotGDNDecode, cudaHRSlotGDNSSMDecode:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotRoutedExpertGEMV:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotInkling2IQExpertGEMV:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotInkling2AttendDecode:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotQKNormRoPECache:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotPLEHash:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotQ4KMMVQ:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotQ6KLMHead:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotQ4KMMQPrefill:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotCascadeAttend:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotQ80MMQPrefill:"},
		{"cuda_hotreload_cuda.go", "C.fcuda_hotreload_reset_launches(C.int(slotIdx))"},
		{"cuda_hotreload_cuda.go", "C.fcuda_set_q4k_decode_arm(0)"},
	}
	for _, chk := range checks {
		b, err := os.ReadFile(chk.file)
		if err != nil {
			t.Fatalf("read %s: %v", chk.file, err)
		}
		if !strings.Contains(string(b), chk.needle) {
			t.Fatalf("%s missing %q", chk.file, chk.needle)
		}
	}

	kernelsCU, err := os.ReadFile("cuda_kernels.cu")
	if err != nil {
		t.Fatalf("read cuda_kernels.cu: %v", err)
	}
	kernelsStr := string(kernelsCU)
	hrIdx := strings.Index(kernelsStr, `#include "cuda/hotreload_ptx.cuh"`)
	if hrIdx < 0 {
		t.Fatal(`cuda_kernels.cu missing #include "cuda/hotreload_ptx.cuh"`)
	}
	for _, inc := range []string{
		`#include "cuda/qwen35_gdn.cuh"`,
		`#include "cuda/quant_matmul.cuh"`,
		`#include "cuda/transformer_ops.cuh"`,
		`#include "cuda/qwen35_qknorm_rope_cache_vllm.cuh"`,
		`#include "cuda/attention.cuh"`,
		`#include "cuda/spec_graph.cuh"`,
		`#include "cuda/inkling2_loop.cuh"`,
	} {
		idx := strings.Index(kernelsStr, inc)
		if idx < 0 {
			t.Fatalf("cuda_kernels.cu missing %s", inc)
		}
		if hrIdx >= idx {
			t.Fatalf("cuda_kernels.cu must include cuda/hotreload_ptx.cuh before %s", inc)
		}
	}
}

func TestCUDAHotReloadBatchPreservesWinnerLaunches(t *testing.T) {
	if got := batchWinnerLaunches(51, 0); got != 51 {
		t.Fatalf("batchWinnerLaunches(51, 0) = %d, want 51", got)
	}
	if got := batchWinnerLaunches(10, 25); got != 25 {
		t.Fatalf("batchWinnerLaunches(10, 25) = %d, want 25", got)
	}
	if got := batchWinnerLaunches(0, 0); got != 0 {
		t.Fatalf("batchWinnerLaunches(0, 0) = %d, want 0", got)
	}

	src, err := os.ReadFile("cuda_hotreload_cuda.go")
	if err != nil {
		t.Fatalf("read cuda_hotreload_cuda.go: %v", err)
	}
	text := string(src)
	for _, needle := range []string{
		"rec.Launches = uint64(C.fcuda_hotreload_launches(C.int(slotIdx)))",
		"winLaunches := results[winnerIdx].Launches",
		"results[winnerIdx].Launches = batchWinnerLaunches(winLaunches, uint64(C.fcuda_hotreload_launches(C.int(slotIdx))))",
	} {
		if !strings.Contains(text, needle) {
			t.Fatalf("cuda_hotreload_cuda.go missing %q", needle)
		}
	}
}

func TestCUDAKernelSlotUnifiedOnHotReloadDriverAPI(t *testing.T) {
	src, err := os.ReadFile(filepath.Join("cuda", "kernel_slot.cuh"))
	if err != nil {
		t.Fatalf("read cuda/kernel_slot.cuh: %v", err)
	}
	text := string(src)
	ifdefIdx := strings.Index(text, "#ifdef __linux__")
	if ifdefIdx < 0 {
		t.Fatalf("cuda/kernel_slot.cuh missing #ifdef __linux__")
	}
	relElseIdx := strings.Index(text[ifdefIdx:], "#else")
	if relElseIdx <= 0 {
		t.Fatalf("cuda/kernel_slot.cuh missing #else after #ifdef __linux__")
	}
	linuxSection := text[ifdefIdx : ifdefIdx+relElseIdx]
	for _, needle := range []string{
		"fcuda_kslot_supported",
		"fcuda_kslot_load",
		"fcuda_kslot_unload",
		"fcuda_kslot_argmax_f32",
		"fcuda_hr_ensure_loaded()",
		"g_hr_api.module_load_data_ex",
		"g_hr_api.module_get_function",
		"g_hr_api.module_unload",
		"g_hr_api.launch_kernel",
	} {
		if !strings.Contains(linuxSection, needle) {
			t.Fatalf("cuda/kernel_slot.cuh linux section missing %q", needle)
		}
	}
	if strings.Contains(linuxSection, "cudaLibraryLoadData") {
		t.Fatal("cuda/kernel_slot.cuh linux section must not use separate cudaLibraryLoadData registry")
	}

	slotGo, err := os.ReadFile("cuda_kernel_slot.go")
	if err != nil {
		t.Fatalf("read cuda_kernel_slot.go: %v", err)
	}
	if !strings.Contains(string(slotGo), "fcuda_hotreload_bind_slot") {
		t.Fatal("cuda_kernel_slot.go missing fcuda_hotreload_bind_slot synchronization")
	}

	lcudaRE := regexp.MustCompile(`(?m)^\s*#cgo\b.*LDFLAGS:.*-lcuda\b`)
	for _, file := range []string{
		"cuda.go",
		"cuda_residency.go",
		"cuda_specialized.go",
		"cuda_upload.go",
		"cuda_kernel_slot.go",
		"cuda_hotreload_cuda.go",
	} {
		b, err := os.ReadFile(file)
		if err != nil {
			t.Fatalf("read %s: %v", file, err)
		}
		if lcudaRE.Match(b) {
			t.Fatalf("%s must not link -lcuda in default cuda build", file)
		}
	}
}

func TestCUDAHotReloadDecodeSlotsWiringAndParity(t *testing.T) {
	checks := []struct {
		file   string
		needle string
	}{
		{filepath.Join("cuda", "spec_graph.cuh"), "fcuda_hotreload_try_argmax("},
		{filepath.Join("cuda", "quant_matmul.cuh"), "fcuda_hotreload_try_q4k_gemv("},
		{filepath.Join("cuda", "quant_matmul.cuh"), "fcuda_hotreload_try_q8_0_gemv("},
		{filepath.Join("cuda", "transformer_ops.cuh"), "fcuda_hotreload_try_rope("},
		{filepath.Join("cuda", "attention.cuh"), "fcuda_hotreload_try_flash_attention("},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotArgmax:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotQ4KGEMV:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotQ80GEMV:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotRoPE:"},
		{"cuda_hotreload_cuda.go", "case cudaHRSlotFlashAttention:"},
	}
	for _, chk := range checks {
		b, err := os.ReadFile(chk.file)
		if err != nil {
			t.Fatalf("read %s: %v", chk.file, err)
		}
		if !strings.Contains(string(b), chk.needle) {
			t.Fatalf("%s missing %q", chk.file, chk.needle)
		}
	}

	ops := []struct {
		op   string
		slot int
		sym  string
	}{
		{"q4k_gemv", cudaHRSlotQ4KGEMV, "k_q4k_gemv"},
		{"q8_0_gemv", cudaHRSlotQ80GEMV, "k_q8_0_gemv"},
		{"rope", cudaHRSlotRoPE, "k_rope"},
		{"flash_attention", cudaHRSlotFlashAttention, "k_flash_attention"},
		{"q4k_mmvq", cudaHRSlotQ4KMMVQ, "k_q4k_mmvq"},
		{"q6k_lm_head", cudaHRSlotQ6KLMHead, "k_q6k_lm_head"},
		{"gdn_ssm_decode", cudaHRSlotGDNSSMDecode, "k_gdn_ssm_decode"},
		{"q4k_mmq_prefill", cudaHRSlotQ4KMMQPrefill, "k_q4k_mmq_prefill"},
		{"cascade_attend", cudaHRSlotCascadeAttend, "k_cascade_attend"},
		{"q8_0_mmq_prefill", cudaHRSlotQ80MMQPrefill, "k_q8_0_mmq_prefill"},
		{"inkling2_iq_expert_gemv", cudaHRSlotInkling2IQExpertGEMV, "k_inkling2_iq_expert_gemv"},
		{"inkling2_attend_decode", cudaHRSlotInkling2AttendDecode, "k_inkling2_attend_decode"},
	}
	for _, tc := range ops {
		idx, name, err := parseCUDAHotReloadSlot(tc.op)
		if err != nil || idx != tc.slot || name != tc.op {
			t.Fatalf("parseCUDAHotReloadSlot(%q) = (%d, %q, %v)", tc.op, idx, name, err)
		}
		if sym := defaultCUDAHotReloadSymbol(name); sym != tc.sym {
			t.Fatalf("defaultCUDAHotReloadSymbol(%q) = %q, want %q", name, sym, tc.sym)
		}
	}

	if d, ok := compareFloatSlices([]float32{1, 2, 3}, []float32{1, 2.00005, 3}, 1e-4); !ok || d > 1e-4 {
		t.Fatalf("expected parity pass, got diff=%g ok=%v", d, ok)
	}
	if _, ok := compareFloatSlices([]float32{1, 2, 3}, []float32{1, 2.01, 3}, 1e-4); ok {
		t.Fatal("expected parity mismatch above tol")
	}
	if _, ok := compareFloatSlices([]float32{1, 2}, []float32{1, 2, 3}, 1e-4); ok {
		t.Fatal("expected length mismatch to fail parity")
	}
}

func TestCUDAHotReloadSlotActiveMask(t *testing.T) {
	orig := cudaHRSlotActiveMask.Swap(0)
	t.Cleanup(func() { cudaHRSlotActiveMask.Store(orig) })

	for _, slot := range []int{-1, 32, 100} {
		setCUDAHotReloadSlotActive(slot, true)
		if isCUDAHotReloadSlotActive(slot) {
			t.Fatalf("expected out-of-bounds slot %d to remain inactive", slot)
		}
		if cudaHRSlotActiveMask.Load() != 0 {
			t.Fatalf("out-of-bounds slot %d modified mask: %#x", slot, cudaHRSlotActiveMask.Load())
		}
	}

	for slot := 0; slot < cudaHRSlotCount; slot++ {
		if isCUDAHotReloadSlotActive(slot) {
			t.Fatalf("slot %d unexpectedly active initially", slot)
		}
		setCUDAHotReloadSlotActive(slot, true)
		if !isCUDAHotReloadSlotActive(slot) {
			t.Fatalf("slot %d not active after set(true)", slot)
		}
	}
	for slot := 0; slot < cudaHRSlotCount; slot++ {
		setCUDAHotReloadSlotActive(slot, false)
		if isCUDAHotReloadSlotActive(slot) {
			t.Fatalf("slot %d still active after set(false)", slot)
		}
	}
	if cudaHRSlotActiveMask.Load() != 0 {
		t.Fatalf("expected mask 0 after clearing all slots, got %#x", cudaHRSlotActiveMask.Load())
	}
}

func TestCUDAHotReloadSlotActiveMaskConcurrent(t *testing.T) {
	orig := cudaHRSlotActiveMask.Swap(0)
	t.Cleanup(func() { cudaHRSlotActiveMask.Store(orig) })

	var wg sync.WaitGroup
	for g := 0; g < 16; g++ {
		slot := g % cudaHRSlotCount
		wg.Add(1)
		go func(s int) {
			defer wg.Done()
			for i := 0; i < 200; i++ {
				setCUDAHotReloadSlotActive(s, i%2 == 0)
				_ = isCUDAHotReloadSlotActive(s)
			}
		}(slot)
	}
	wg.Wait()
}

func TestHotReloadGeneralizationMatrix(t *testing.T) {
	familyFiles := map[string][]string{
		"dense": {
			filepath.Join("cuda", "transformer_ops.cuh"),
			filepath.Join("cuda", "quant_matmul.cuh"),
			filepath.Join("cuda", "q4k_mmvq.cuh"),
			filepath.Join("cuda", "attention.cuh"),
			filepath.Join("cuda", "spec_graph.cuh"),
		},
		"qwen": {
			filepath.Join("cuda", "transformer_ops.cuh"),
			filepath.Join("cuda", "quant_matmul.cuh"),
			filepath.Join("cuda", "q4k_mmvq.cuh"),
			filepath.Join("cuda", "attention.cuh"),
			filepath.Join("cuda", "spec_graph.cuh"),
		},
		"llama": {
			filepath.Join("cuda", "transformer_ops.cuh"),
			filepath.Join("cuda", "quant_matmul.cuh"),
			filepath.Join("cuda", "q4k_mmvq.cuh"),
			filepath.Join("cuda", "attention.cuh"),
			filepath.Join("cuda", "spec_graph.cuh"),
		},
		"qwen35": {
			filepath.Join("cuda", "qwen35_residual_norm.cuh"),
			filepath.Join("cuda", "qwen35_gdn.cuh"),
			filepath.Join("cuda", "gdn_decode_vllm.cuh"),
			filepath.Join("cuda", "qwen35_qknorm_rope_cache_vllm.cuh"),
		},
		"inkling2": {
			filepath.Join("cuda", "inkling2_loop.cuh"),
			filepath.Join("cuda", "inkling2_expert_gemv.cuh"),
		},
		"qwen4exp": {
			"cuda_qwen4exp_ple_hash_cuda.go",
		},
	}

	fileContents := make(map[string]string)
	for _, files := range familyFiles {
		for _, f := range files {
			if _, ok := fileContents[f]; ok {
				continue
			}
			b, err := os.ReadFile(f)
			if err != nil {
				t.Fatalf("read %s: %v", f, err)
			}
			fileContents[f] = string(b)
		}
	}

	catalog := HotReloadSlotCatalog()
	if len(catalog) != cudaHRSlotCount {
		t.Fatalf("HotReloadSlotCatalog() len=%d, want %d", len(catalog), cudaHRSlotCount)
	}

	for _, spec := range catalog {
		if len(spec.ModelFamilies) == 0 {
			t.Fatalf("slot %q (%d) has empty ModelFamilies", spec.Op, spec.SlotID)
		}
		needle := "fcuda_hotreload_try_" + spec.Op + "("
		for _, family := range spec.ModelFamilies {
			files, ok := familyFiles[family]
			if !ok {
				t.Fatalf("slot %q references unmapped model family %q", spec.Op, family)
			}
			found := false
			for _, f := range files {
				if strings.Contains(fileContents[f], needle) {
					found = true
					break
				}
			}
			if !found {
				t.Fatalf("(%s, %s) missing %s in %v", spec.Op, family, needle, files)
			}
		}
	}
}

func TestCUDAHotReloadAll18SlotsBenchCoverageAndFixtures(t *testing.T) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "cuda_hotreload_cuda.go", nil, 0)
	if err != nil {
		t.Fatalf("parse cuda_hotreload_cuda.go: %v", err)
	}
	var benchFn *ast.FuncDecl
	for _, decl := range file.Decls {
		if d, ok := decl.(*ast.FuncDecl); ok && d.Name.Name == "runCUDAHotReloadOpBench" {
			benchFn = d
			break
		}
	}
	if benchFn == nil {
		t.Fatal("runCUDAHotReloadOpBench not found in cuda_hotreload_cuda.go")
	}
	covered := make(map[string]bool)
	ast.Inspect(benchFn.Body, func(n ast.Node) bool {
		cc, ok := n.(*ast.CaseClause)
		if !ok {
			return true
		}
		for _, expr := range cc.List {
			if id, ok := expr.(*ast.Ident); ok {
				covered[id.Name] = true
			}
		}
		return true
	})
	wantSlots := []string{
		"cudaHRSlotRMSNorm",
		"cudaHRSlotSwiGLU",
		"cudaHRSlotAdd",
		"cudaHRSlotArgmax",
		"cudaHRSlotQ4KGEMV",
		"cudaHRSlotQ80GEMV",
		"cudaHRSlotRoPE",
		"cudaHRSlotFlashAttention",
		"cudaHRSlotGDNDecode",
		"cudaHRSlotRoutedExpertGEMV",
		"cudaHRSlotQKNormRoPECache",
		"cudaHRSlotPLEHash",
		"cudaHRSlotQ4KMMVQ",
		"cudaHRSlotQ6KLMHead",
		"cudaHRSlotGDNSSMDecode",
		"cudaHRSlotQ4KMMQPrefill",
		"cudaHRSlotCascadeAttend",
		"cudaHRSlotQ80MMQPrefill",
		"cudaHRSlotInkling2IQExpertGEMV",
		"cudaHRSlotInkling2AttendDecode",
	}
	if len(wantSlots) != cudaHRSlotCount {
		t.Fatalf("wantSlots len=%d, cudaHRSlotCount=%d", len(wantSlots), cudaHRSlotCount)
	}
	for _, slotConst := range wantSlots {
		if !covered[slotConst] {
			t.Fatalf("runCUDAHotReloadOpBench missing case for %s", slotConst)
		}
	}

	hdr, err := os.ReadFile("cuda_backend.h")
	if err != nil {
		t.Fatalf("read cuda_backend.h: %v", err)
	}
	hdrText := string(hdr)
	for _, proto := range []string{
		"int fcuda_q4k_matmul_f32(",
		"int fcuda_ink2_attend_cascade_seq(",
		"int fcuda_q8_matmul_f32(",
	} {
		if !strings.Contains(hdrText, proto) {
			t.Fatalf("cuda_backend.h missing prototype %q", proto)
		}
	}

	if cudaHRQ4KPrefillRows < 4 || cudaHRQ4KPrefillRows >= 8 {
		t.Fatalf("cudaHRQ4KPrefillRows=%d must be in [4,7] to avoid mmvq/mmq activation quant mismatch", cudaHRQ4KPrefillRows)
	}
	q4W, q4X := makeDetQ4KPrefillFixture(cudaHRQ4KPrefillOutDim, cudaHRQ4KPrefillInDim, cudaHRQ4KPrefillRows)
	if len(q4W) != cudaHRQ4KPrefillOutDim*(cudaHRQ4KPrefillInDim/256)*144 {
		t.Fatalf("q4W len=%d", len(q4W))
	}
	if len(q4X) != cudaHRQ4KPrefillRows*cudaHRQ4KPrefillInDim {
		t.Fatalf("q4X len=%d", len(q4X))
	}

	codes, scales, q8X := makeDetQ80PrefillFixture(cudaHRQ80PrefillOutDim, cudaHRQ80PrefillInDim, cudaHRQ80PrefillRows, cudaHRQ80PrefillBlock)
	nblk := cudaHRQ80PrefillInDim / cudaHRQ80PrefillBlock
	q8Round := func(v float32) int8 {
		iv := int(v)
		f := v - float32(iv)
		if f >= 0.5 {
			iv++
		} else if f <= -0.5 {
			iv--
		}
		if iv > 127 {
			return 127
		}
		if iv < -127 {
			return -127
		}
		return int8(iv)
	}
	maxDiff := 0.0
	for p := 0; p < cudaHRQ80PrefillRows; p++ {
		qX := make([]int8, cudaHRQ80PrefillInDim)
		xScales := make([]float32, nblk)
		for b := 0; b < nblk; b++ {
			base := p*cudaHRQ80PrefillInDim + b*cudaHRQ80PrefillBlock
			var amax float32
			for j := 0; j < cudaHRQ80PrefillBlock; j++ {
				if av := float32(math.Abs(float64(q8X[base+j]))); av > amax {
					amax = av
				}
			}
			d := amax / 127.0
			if d != cudaHRQ80PrefillXScale {
				t.Fatalf("block (%d,%d) d=%g, want %g", p, b, d, cudaHRQ80PrefillXScale)
			}
			xScales[b] = d
			inv := float32(1.0) / d
			for j := 0; j < cudaHRQ80PrefillBlock; j++ {
				q := q8Round(q8X[base+j] * inv)
				qX[b*cudaHRQ80PrefillBlock+j] = q
				if float32(q)*d != q8X[base+j] {
					t.Fatalf("non-exact q8 roundtrip at (%d,%d,%d): %g != %g", p, b, j, float32(q)*d, q8X[base+j])
				}
			}
		}
		for o := 0; o < 16; o++ {
			var sumQ8, sumF32 float32
			for b := 0; b < nblk; b++ {
				var iacc int32
				var facc float32
				wBase := o*cudaHRQ80PrefillInDim + b*cudaHRQ80PrefillBlock
				xBase := p*cudaHRQ80PrefillInDim + b*cudaHRQ80PrefillBlock
				for j := 0; j < cudaHRQ80PrefillBlock; j++ {
					iacc += int32(codes[wBase+j]) * int32(qX[b*cudaHRQ80PrefillBlock+j])
					facc += float32(codes[wBase+j]) * q8X[xBase+j]
				}
				ws := scales[o*nblk+b]
				sumQ8 += float32(iacc) * ws * xScales[b]
				sumF32 += facc * ws
			}
			if diff := math.Abs(float64(sumQ8 - sumF32)); diff > maxDiff {
				maxDiff = diff
			}
		}
	}
	if maxDiff >= 1e-5 {
		t.Fatalf("q8_0 prefill baseline vs f32-x maxDiff=%g exceeds 1e-5", maxDiff)
	}

	fx := makeDetCascadeAttendFixture()
	if fx.headDim != 128 || fx.seqCount != 2 || fx.heads%fx.kvHeads != 0 {
		t.Fatalf("unexpected cascade fixture geometry: hd=%d seq=%d h=%d kv=%d", fx.headDim, fx.seqCount, fx.heads, fx.kvHeads)
	}
	if fx.strides[0] != int64(fx.heads*fx.headDim) ||
		fx.strides[1] != int64(fx.heads*fx.relLen) ||
		fx.strides[6] != int64(fx.heads) ||
		fx.strides[7] != int64(fx.sufCap*fx.kvHeads*fx.headDim) ||
		fx.strides[8] != int64(fx.sufCap*fx.kvHeads*fx.headDim) ||
		fx.strides[11] != int64(fx.heads*fx.headDim) ||
		fx.strides[12] != 1 {
		t.Fatalf("unexpected Ink2Seq strides: %v", fx.strides)
	}
	if fx.strides[0]%4 != 0 || fx.strides[7]%4 != 0 || fx.strides[8]%4 != 0 {
		t.Fatalf("cascade strides not 16-byte float4 aligned: %v", fx.strides)
	}
	if len(fx.meta) != fx.seqCount {
		t.Fatalf("meta len=%d, want %d", len(fx.meta), fx.seqCount)
	}
	for s := 0; s < fx.seqCount; s++ {
		pos := int(math.Float32bits(fx.meta[s]))
		if pos < fx.prefLen || pos >= fx.prefLen+fx.sufCap {
			t.Fatalf("seq %d pos=%d outside [%d,%d)", s, pos, fx.prefLen, fx.prefLen+fx.sufCap)
		}
	}
}
