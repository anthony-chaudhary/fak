package cudadrv

import (
	"bytes"
	"errors"
	"slices"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/cubinelf"
)

type fakeNVJitLinkBackend struct {
	mu          sync.Mutex
	nextHandle  NVJitLinkHandle
	liveHandles map[NVJitLinkHandle]bool
	createCalls int
	destroyCnt  int
	lastOptions []string
	lastInput   NVJitLinkInputType
	lastData    []byte
	lastName    string
	cubinOut    []byte
	infoLog     string
	errorLog    string
	completeErr error
	addDataErr  error
	closed      bool
}

func newFakeNVJitLinkBackend(cubin []byte) *fakeNVJitLinkBackend {
	return &fakeNVJitLinkBackend{
		nextHandle:  500,
		liveHandles: make(map[NVJitLinkHandle]bool),
		cubinOut:    append([]byte(nil), cubin...),
		infoLog:     "ptxas info : 0 bytes gmem, 16 registers",
	}
}

func (f *fakeNVJitLinkBackend) Create(options []string) (NVJitLinkHandle, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return 0, ErrNVJitLinkClosed
	}
	f.createCalls++
	f.lastOptions = append([]string(nil), options...)
	f.nextHandle++
	h := f.nextHandle
	f.liveHandles[h] = true
	return h, nil
}

func (f *fakeNVJitLinkBackend) AddData(handle NVJitLinkHandle, inputType NVJitLinkInputType, data []byte, name string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.liveHandles[handle] {
		return &NVJitLinkError{Op: "nvJitLinkAddData", Code: NVJitLinkErrorInvalidInput}
	}
	f.lastInput = inputType
	f.lastData = append([]byte(nil), data...)
	f.lastName = name
	if f.addDataErr != nil {
		return f.addDataErr
	}
	return nil
}

func (f *fakeNVJitLinkBackend) Complete(handle NVJitLinkHandle) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.liveHandles[handle] {
		return &NVJitLinkError{Op: "nvJitLinkComplete", Code: NVJitLinkErrorInvalidInput}
	}
	if f.completeErr != nil {
		return f.completeErr
	}
	return nil
}

func (f *fakeNVJitLinkBackend) GetLinkedCubinSize(handle NVJitLinkHandle) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.liveHandles[handle] {
		return 0, &NVJitLinkError{Op: "nvJitLinkGetLinkedCubinSize", Code: NVJitLinkErrorInvalidInput}
	}
	return len(f.cubinOut), nil
}

func (f *fakeNVJitLinkBackend) GetLinkedCubin(handle NVJitLinkHandle, dst []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.liveHandles[handle] {
		return &NVJitLinkError{Op: "nvJitLinkGetLinkedCubin", Code: NVJitLinkErrorInvalidInput}
	}
	copy(dst, f.cubinOut)
	return nil
}

func (f *fakeNVJitLinkBackend) GetErrorLogSize(handle NVJitLinkHandle) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.errorLog) == 0 {
		return 0, nil
	}
	return len(f.errorLog) + 1, nil
}

func (f *fakeNVJitLinkBackend) GetErrorLog(handle NVJitLinkHandle, dst []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	copy(dst, f.errorLog)
	if len(dst) > len(f.errorLog) {
		dst[len(f.errorLog)] = 0
	}
	return nil
}

func (f *fakeNVJitLinkBackend) GetInfoLogSize(handle NVJitLinkHandle) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if len(f.infoLog) == 0 {
		return 0, nil
	}
	return len(f.infoLog) + 1, nil
}

func (f *fakeNVJitLinkBackend) GetInfoLog(handle NVJitLinkHandle, dst []byte) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	copy(dst, f.infoLog)
	if len(dst) > len(f.infoLog) {
		dst[len(f.infoLog)] = 0
	}
	return nil
}

func (f *fakeNVJitLinkBackend) Destroy(handle NVJitLinkHandle) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if !f.liveHandles[handle] {
		return &NVJitLinkError{Op: "nvJitLinkDestroy", Code: NVJitLinkErrorInvalidInput}
	}
	delete(f.liveHandles, handle)
	f.destroyCnt++
	return nil
}

func (f *fakeNVJitLinkBackend) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.closed = true
	return nil
}

func TestNVJitLinkCompileLifecycle(t *testing.T) {
	expectedCubin := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 32)
	fake := newFakeNVJitLinkBackend(expectedCubin)
	compiler := NewNVJitLinkCompiler(fake, CacheConfig{MaxEntries: 4, MaxBytes: 4096})

	ptx := []byte(".version 8.7\n.target sm_120\n.visible .entry vec_add() { ret; }\n")
	opts := NVJitLinkOptions{
		SMArch:           "sm_120",
		Flags:            []string{"-O3", "-maxrregcount=64"},
		ToolchainVersion: "13.0",
		UnitName:         "vec_add.ptx",
	}

	res, err := compiler.CompilePTX(ptx, opts)
	if err != nil {
		t.Fatalf("CompilePTX: %v", err)
	}
	if res.CacheHit {
		t.Fatalf("expected CacheHit=false on first compile")
	}
	if !bytes.Equal(res.Cubin, expectedCubin) {
		t.Fatalf("compiled cubin mismatch")
	}
	if res.InfoLog != fake.infoLog {
		t.Fatalf("InfoLog=%q, want %q", res.InfoLog, fake.infoLog)
	}
	wantOpts := []string{"-arch=sm_120", "-O3", "-maxrregcount=64"}
	if !slices.Equal(fake.lastOptions, wantOpts) {
		t.Fatalf("options=%v, want %v", fake.lastOptions, wantOpts)
	}
	if fake.lastInput != NVJitLinkInputPTX || fake.lastName != "vec_add.ptx" {
		t.Fatalf("input=%v name=%q", fake.lastInput, fake.lastName)
	}
	if len(fake.liveHandles) != 0 || fake.destroyCnt != 1 {
		t.Fatalf("handle leak: live=%d destroy=%d", len(fake.liveHandles), fake.destroyCnt)
	}
}

func TestNVJitLinkErrorLogCapture(t *testing.T) {
	fake := newFakeNVJitLinkBackend(nil)
	fake.completeErr = &NVJitLinkError{Op: "nvJitLinkComplete", Code: NVJitLinkErrorPTXCompile}
	fake.errorLog = "ptxas error : syntax error on line 3"
	compiler := NewNVJitLinkCompiler(fake, CacheConfig{MaxEntries: 4, MaxBytes: 4096})

	ptx := []byte(".version 8.7\n.target sm_120\nINVALID_OPCODE;\n")
	_, err := compiler.CompilePTX(ptx, NVJitLinkOptions{SMArch: "sm_120"})
	var je *NVJitLinkError
	if !errors.As(err, &je) {
		t.Fatalf("expected *NVJitLinkError, got %v", err)
	}
	if je.Code != NVJitLinkErrorPTXCompile {
		t.Fatalf("Code=%v, want NVJitLinkErrorPTXCompile", je.Code)
	}
	if je.Log != fake.errorLog {
		t.Fatalf("Log=%q, want %q", je.Log, fake.errorLog)
	}
	if len(fake.liveHandles) != 0 || fake.destroyCnt != 1 {
		t.Fatalf("expected Destroy called on error path: live=%d destroy=%d", len(fake.liveHandles), fake.destroyCnt)
	}
}

func TestNVJitLinkCacheHitAndKeySensitivity(t *testing.T) {
	cubin := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 16)
	fake := newFakeNVJitLinkBackend(cubin)
	compiler := NewNVJitLinkCompiler(fake, CacheConfig{MaxEntries: 2, MaxBytes: 4096})

	ptx := []byte(".version 8.7\n.target sm_120\n.visible .entry k() { ret; }\n")
	opts := NVJitLinkOptions{
		SMArch:           "sm_120",
		Flags:            []string{"-O3"},
		ToolchainVersion: "13.0",
	}

	r1, err := compiler.CompilePTX(ptx, opts)
	if err != nil || r1.CacheHit {
		t.Fatalf("first compile: hit=%v err=%v", r1.CacheHit, err)
	}
	r2, err := compiler.CompilePTX(ptx, opts)
	if err != nil || !r2.CacheHit {
		t.Fatalf("second compile: hit=%v err=%v", r2.CacheHit, err)
	}
	if fake.createCalls != 1 {
		t.Fatalf("createCalls=%d, want 1", fake.createCalls)
	}

	optsDiffFlag := opts
	optsDiffFlag.Flags = []string{"-O1"}
	r3, err := compiler.CompilePTX(ptx, optsDiffFlag)
	if err != nil || r3.CacheHit {
		t.Fatalf("diff flags compile: hit=%v err=%v", r3.CacheHit, err)
	}

	optsDiffArch := opts
	optsDiffArch.SMArch = "sm_100"
	r4, err := compiler.CompilePTX(ptx, optsDiffArch)
	if err != nil || r4.CacheHit {
		t.Fatalf("diff arch compile: hit=%v err=%v", r4.CacheHit, err)
	}

	stats := compiler.Stats()
	if stats.Hits != 1 || stats.Misses != 3 || stats.Evictions != 1 || stats.Entries != 2 {
		t.Fatalf("unexpected compiler cache stats: %+v", stats)
	}
}

func TestNVJitLinkCompileAndLoadIntegration(t *testing.T) {
	cubin := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 24)
	fakeJit := newFakeNVJitLinkBackend(cubin)
	fakeDrv := newFakeDriverBackend()
	compiler := NewNVJitLinkCompiler(fakeJit, CacheConfig{MaxEntries: 4, MaxBytes: 4096})
	modCache := NewModuleCache(fakeDrv, CacheConfig{MaxEntries: 4, MaxBytes: 4096})

	ptx := []byte(".version 8.7\n.target sm_120\n.visible .entry gemm() { ret; }\n")
	opts := NVJitLinkOptions{SMArch: "sm_120", ToolchainVersion: "13.0"}

	h1, res1, err := compiler.CompilePTXAndLoad(modCache, ptx, opts)
	if err != nil || h1 == 0 || res1.CacheHit {
		t.Fatalf("first CompilePTXAndLoad: h=%v hit=%v err=%v", h1, res1.CacheHit, err)
	}
	h2, res2, err := compiler.CompilePTXAndLoad(modCache, ptx, opts)
	if err != nil || h2 != h1 || !res2.CacheHit {
		t.Fatalf("second CompilePTXAndLoad: h=%v hit=%v err=%v", h2, res2.CacheHit, err)
	}
	if fakeJit.createCalls != 1 {
		t.Fatalf("expected 1 jitlink compile, got %d", fakeJit.createCalls)
	}
	if err := modCache.Close(); err != nil {
		t.Fatalf("modCache.Close: %v", err)
	}
	if fakeDrv.liveCount() != 0 {
		t.Fatalf("liveCount=%d, want 0", fakeDrv.liveCount())
	}
}

func TestNVJitLinkMissingLibrary(t *testing.T) {
	_, err := OpenNVJitLink("nonexistent_fak_nvjitlink_99999.dll")
	if !errors.Is(err, ErrNoNVJitLink) {
		t.Fatalf("expected ErrNoNVJitLink, got %v", err)
	}

	compiler := NewNVJitLinkCompiler(nil, CacheConfig{})
	if _, err := compiler.CompilePTX(nil, NVJitLinkOptions{}); !errors.Is(err, ErrEmptyPTX) {
		t.Fatalf("expected ErrEmptyPTX, got %v", err)
	}
	if _, err := compiler.CompilePTX([]byte(".version 8.7"), NVJitLinkOptions{}); !errors.Is(err, ErrNoNVJitLink) {
		t.Fatalf("expected ErrNoNVJitLink with nil backend, got %v", err)
	}
}

func TestNVJitLinkDriverWorkerLoadPTXForDevice(t *testing.T) {
	cubin := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 24)
	fakeJit := newFakeNVJitLinkBackend(cubin)
	fakeDrv := newFakeDriverBackend()
	worker := NewDriverWorker(fakeDrv)
	defer func() { _ = worker.Close() }()

	if _, _, err := worker.LoadPTXForDevice(nil, []byte(".version 8.7"), 12, 0, NVJitLinkOptions{}); !errors.Is(err, ErrNoNVJitLink) {
		t.Fatalf("expected ErrNoNVJitLink for nil compiler, got %v", err)
	}

	compiler := NewNVJitLinkCompiler(fakeJit, CacheConfig{MaxEntries: 4, MaxBytes: 4096})
	ptx := []byte(".version 8.7\n.target sm_120\n.visible .entry vec_add() { ret; }\n")
	h, res, err := worker.LoadPTXForDevice(compiler, ptx, 12, 0, NVJitLinkOptions{ToolchainVersion: "13.0"})
	if err != nil {
		t.Fatalf("LoadPTXForDevice: %v", err)
	}
	if h == 0 || res.CacheHit {
		t.Fatalf("unexpected load result: h=%v hit=%v", h, res.CacheHit)
	}
	if res.Key.SMArch != "sm_120" {
		t.Fatalf("SMArch=%q, want sm_120", res.Key.SMArch)
	}
	if fakeDrv.liveCount() != 1 {
		t.Fatalf("liveCount=%d, want 1", fakeDrv.liveCount())
	}
}
