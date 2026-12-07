package cudadrv

import (
	"debug/elf"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/cubinelf"
)

type fakeDriverBackend struct {
	mu            sync.Mutex
	nextMod       ModuleHandle
	nextFn        FunctionHandle
	liveMods      map[ModuleHandle][]byte
	loadedOrder   []ModuleHandle
	unloadedOrder []ModuleHandle
	launches      int
	lastLaunchCfg LaunchConfig
	lastArgCount  int
	loadErr       error
	launchErr     error
	closed        bool
}

func newFakeDriverBackend() *fakeDriverBackend {
	return &fakeDriverBackend{
		nextMod:  100,
		nextFn:   1000,
		liveMods: make(map[ModuleHandle][]byte),
	}
}

func (f *fakeDriverBackend) Init(flags uint32) error {
	return nil
}

func (f *fakeDriverBackend) ModuleLoadData(image []byte) (ModuleHandle, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.closed {
		return 0, ErrDriverClosed
	}
	if f.loadErr != nil {
		return 0, f.loadErr
	}
	f.nextMod++
	h := f.nextMod
	f.liveMods[h] = append([]byte(nil), image...)
	f.loadedOrder = append(f.loadedOrder, h)
	return h, nil
}

func (f *fakeDriverBackend) ModuleUnload(mod ModuleHandle) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.liveMods[mod]; !ok {
		return &CUDAError{Op: "cuModuleUnload", Code: CUDAErrorInvalidValue}
	}
	delete(f.liveMods, mod)
	f.unloadedOrder = append(f.unloadedOrder, mod)
	return nil
}

func (f *fakeDriverBackend) ModuleGetFunction(mod ModuleHandle, name string) (FunctionHandle, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.liveMods[mod]; !ok {
		return 0, &CUDAError{Op: "cuModuleGetFunction", Code: CUDAErrorNotFound}
	}
	f.nextFn++
	return f.nextFn, nil
}

func (f *fakeDriverBackend) LaunchKernel(fn FunctionHandle, cfg LaunchConfig, kernelParams []unsafe.Pointer) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.launchErr != nil {
		return f.launchErr
	}
	f.launches++
	f.lastLaunchCfg = cfg
	f.lastArgCount = len(kernelParams)
	return nil
}

func (f *fakeDriverBackend) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.closed = true
	return nil
}

func (f *fakeDriverBackend) liveCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.liveMods)
}

func buildSyntheticCubin(abiVersion uint8, sm uint32, padBytes int) []byte {
	size := cubinelf.ELF64HeaderSize + padBytes
	buf := make([]byte, size)
	buf[0] = 0x7f
	buf[1] = 'E'
	buf[2] = 'L'
	buf[3] = 'F'
	buf[4] = byte(elf.ELFCLASS64)
	buf[5] = byte(elf.ELFDATA2LSB)
	buf[6] = byte(elf.EV_CURRENT)
	buf[7] = byte(cubinelf.ELFOSABI_CUDA)
	buf[8] = abiVersion
	binary.LittleEndian.PutUint16(buf[16:18], uint16(elf.ET_EXEC))
	binary.LittleEndian.PutUint16(buf[18:20], uint16(cubinelf.EM_CUDA))
	binary.LittleEndian.PutUint32(buf[20:24], uint32(elf.EV_CURRENT))
	binary.LittleEndian.PutUint32(buf[48:52], cubinelf.EncodeSMArchFlags(abiVersion, sm, sm, true))
	binary.LittleEndian.PutUint16(buf[52:54], uint16(cubinelf.ELF64HeaderSize))
	return buf
}

func TestDetectImageKind(t *testing.T) {
	t.Run("elf_cubin", func(t *testing.T) {
		img := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 0)
		if got := DetectImageKind(img); got != ImageELF {
			t.Fatalf("got %v, want %v", got, ImageELF)
		}
	})

	t.Run("fatbin_magic", func(t *testing.T) {
		buf := make([]byte, 16)
		binary.LittleEndian.PutUint32(buf[:4], fatbinMagic)
		if got := DetectImageKind(buf); got != ImageFatbin {
			t.Fatalf("got %v, want %v", got, ImageFatbin)
		}
	})

	t.Run("fatbin_wrapper_magic", func(t *testing.T) {
		buf := make([]byte, 16)
		binary.LittleEndian.PutUint32(buf[:4], fatbinWrapperMagic)
		if got := DetectImageKind(buf); got != ImageFatbin {
			t.Fatalf("got %v, want %v", got, ImageFatbin)
		}
	})

	t.Run("ptx_source", func(t *testing.T) {
		ptx := []byte("\n.version 8.5\n.target sm_90\n")
		if got := DetectImageKind(ptx); got != ImagePTX {
			t.Fatalf("got %v, want %v", got, ImagePTX)
		}
	})

	t.Run("unknown_and_empty", func(t *testing.T) {
		if got := DetectImageKind(nil); got != ImageUnknown {
			t.Fatalf("got %v, want %v", got, ImageUnknown)
		}
		if got := DetectImageKind([]byte("not a cuda image")); got != ImageUnknown {
			t.Fatalf("got %v, want %v", got, ImageUnknown)
		}
	})
}

func TestArgPackAndPool(t *testing.T) {
	pack := AcquireArgPack()
	defer ReleaseArgPack(pack)

	var devPtr uintptr = 0xdeadbeef0000
	err := pack.PackAll(devPtr, uint32(42), int32(-7), float32(3.5), float64(6.25), true)
	if err != nil {
		t.Fatalf("PackAll: %v", err)
	}
	if pack.Len() != 6 {
		t.Fatalf("Len=%d, want 6", pack.Len())
	}
	if pack.Extra() != nil {
		t.Fatalf("Extra=%v, want nil", pack.Extra())
	}

	params := pack.KernelParams()
	if len(params) != pack.Len() {
		t.Fatalf("len(KernelParams)=%d, want %d", len(params), pack.Len())
	}
	if got := *(*uintptr)(params[0]); got != devPtr {
		t.Fatalf("arg[0]=%#x, want %#x", got, devPtr)
	}
	if got := *(*uint32)(params[1]); got != 42 {
		t.Fatalf("arg[1]=%d, want 42", got)
	}
	if got := *(*int32)(params[2]); got != -7 {
		t.Fatalf("arg[2]=%d, want -7", got)
	}
	if got := math.Float32frombits(*(*uint32)(params[3])); got != 3.5 {
		t.Fatalf("arg[3]=%v, want 3.5", got)
	}
	if got := math.Float64frombits(*(*uint64)(params[4])); got != 6.25 {
		t.Fatalf("arg[4]=%v, want 6.25", got)
	}
	if got := *(*uint8)(params[5]); got != 1 {
		t.Fatalf("arg[5]=%d, want 1", got)
	}

	if err := pack.Add("unsupported-string"); !errors.Is(err, ErrUnsupportedArg) {
		t.Fatalf("expected ErrUnsupportedArg, got %v", err)
	}

	pack.Reset()
	for i := 0; i < MaxKernelArgs; i++ {
		if err := pack.Add(uint32(i)); err != nil {
			t.Fatalf("Add(%d): %v", i, err)
		}
	}
	if err := pack.Add(uint32(999)); !errors.Is(err, ErrTooManyKernelArgs) {
		t.Fatalf("expected ErrTooManyKernelArgs, got %v", err)
	}
}

func TestCubinArchCoverageFailClosed(t *testing.T) {
	sm89Cubin := buildSyntheticCubin(7, 89, 16)
	sm80Cubin := buildSyntheticCubin(7, 80, 16)
	sm120Cubin := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 16)

	t.Run("sm89_on_blackwell_uncovered", func(t *testing.T) {
		cov, err := ValidateCubinCoverage(sm89Cubin, 10, 0)
		if cov != compute.CUDAUncovered {
			t.Fatalf("cov=%v, want CUDAUncovered", cov)
		}
		if !errors.Is(err, ErrUncoveredArch) {
			t.Fatalf("err=%v, want ErrUncoveredArch", err)
		}
	})

	t.Run("sm80_minor_forward_compat_on_89", func(t *testing.T) {
		cov, err := ValidateCubinCoverage(sm80Cubin, 8, 9)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if cov != compute.CUDANative {
			t.Fatalf("cov=%v, want CUDANative", cov)
		}
	})

	t.Run("sm120_abi8_on_120_native", func(t *testing.T) {
		cov, err := ValidateCubinCoverage(sm120Cubin, 12, 0)
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if cov != compute.CUDANative {
			t.Fatalf("cov=%v, want CUDANative", cov)
		}
	})

	t.Run("worker_rejects_uncovered_before_load", func(t *testing.T) {
		fake := newFakeDriverBackend()
		worker := NewDriverWorker(fake)
		defer worker.Close()

		_, err := worker.LoadModuleForDevice(sm89Cubin, 10, 0)
		if !errors.Is(err, ErrUncoveredArch) {
			t.Fatalf("err=%v, want ErrUncoveredArch", err)
		}
		if fake.liveCount() != 0 {
			t.Fatalf("liveCount=%d, want 0", fake.liveCount())
		}

		h, err := worker.LoadModuleForDevice(sm120Cubin, 12, 0)
		if err != nil {
			t.Fatalf("LoadModuleForDevice(sm120): %v", err)
		}
		if h == 0 || fake.liveCount() != 1 {
			t.Fatalf("handle=%v live=%d, want non-zero and 1", h, fake.liveCount())
		}
	})
}

func TestCacheKeySensitivity(t *testing.T) {
	base := CacheKey{
		SourceHash:       HashBytes([]byte("kernel_a")),
		CompilerFlags:    []string{"-O3", "--use_fast_math"},
		ToolchainVersion: "13.0",
		SMArch:           "sm_120",
		ConstParams:      "tile=64",
	}
	baseDigest := base.Digest()

	variants := []struct {
		name string
		key  CacheKey
	}{
		{"diff_source", CacheKey{SourceHash: HashBytes([]byte("kernel_b")), CompilerFlags: base.CompilerFlags, ToolchainVersion: base.ToolchainVersion, SMArch: base.SMArch, ConstParams: base.ConstParams}},
		{"diff_flags", CacheKey{SourceHash: base.SourceHash, CompilerFlags: []string{"-O2", "--use_fast_math"}, ToolchainVersion: base.ToolchainVersion, SMArch: base.SMArch, ConstParams: base.ConstParams}},
		{"diff_toolchain", CacheKey{SourceHash: base.SourceHash, CompilerFlags: base.CompilerFlags, ToolchainVersion: "12.8", SMArch: base.SMArch, ConstParams: base.ConstParams}},
		{"diff_arch", CacheKey{SourceHash: base.SourceHash, CompilerFlags: base.CompilerFlags, ToolchainVersion: base.ToolchainVersion, SMArch: "sm_100", ConstParams: base.ConstParams}},
		{"diff_const_params", CacheKey{SourceHash: base.SourceHash, CompilerFlags: base.CompilerFlags, ToolchainVersion: base.ToolchainVersion, SMArch: base.SMArch, ConstParams: "tile=128"}},
	}

	for _, tc := range variants {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.key.Digest(); got == baseDigest {
				t.Fatalf("expected distinct digest for %s, got collision %s", tc.name, got)
			}
		})
	}
}

func TestModuleCacheLRUEvictionAndUnload(t *testing.T) {
	fake := newFakeDriverBackend()
	cache := NewModuleCache(fake, CacheConfig{MaxEntries: 2, MaxBytes: 200})

	k1 := CacheKey{SourceHash: "s1", SMArch: "sm_120", ToolchainVersion: "13.0"}
	k2 := CacheKey{SourceHash: "s2", SMArch: "sm_120", ToolchainVersion: "13.0"}
	k3 := CacheKey{SourceHash: "s3", SMArch: "sm_120", ToolchainVersion: "13.0"}

	img1 := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 16)
	img2 := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 16)
	img3 := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 16)

	h1, hit, err := cache.GetOrLoad(k1, img1)
	if err != nil || hit {
		t.Fatalf("load k1: hit=%v err=%v", hit, err)
	}
	h2, hit, err := cache.GetOrLoad(k2, img2)
	if err != nil || hit {
		t.Fatalf("load k2: hit=%v err=%v", hit, err)
	}

	gotH1, hit, err := cache.GetOrLoad(k1, img1)
	if err != nil || !hit || gotH1 != h1 {
		t.Fatalf("hit k1: handle=%v hit=%v err=%v", gotH1, hit, err)
	}

	h3, hit, err := cache.GetOrLoad(k3, img3)
	if err != nil || hit || h3 == 0 {
		t.Fatalf("load k3: handle=%v hit=%v err=%v", h3, hit, err)
	}

	if fake.liveCount() != 2 {
		t.Fatalf("liveCount=%d, want 2", fake.liveCount())
	}
	if _, ok := cache.Get(k2); ok {
		t.Fatalf("expected k2 to be evicted as LRU")
	}
	if _, ok := cache.Get(k1); !ok {
		t.Fatalf("expected k1 to remain resident")
	}

	fake.mu.Lock()
	if len(fake.unloadedOrder) != 1 || fake.unloadedOrder[0] != h2 {
		fake.mu.Unlock()
		t.Fatalf("expected h2 (%v) to be unloaded first, got %v", h2, fake.unloadedOrder)
	}
	fake.mu.Unlock()

	oversized := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 300)
	if _, _, err := cache.GetOrLoad(CacheKey{SourceHash: "huge"}, oversized); !errors.Is(err, ErrCacheOversize) {
		t.Fatalf("expected ErrCacheOversize, got %v", err)
	}

	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if fake.liveCount() != 0 {
		t.Fatalf("liveCount after Close=%d, want 0", fake.liveCount())
	}
	stats := cache.Stats()
	if stats.Entries != 0 || stats.Bytes != 0 || !stats.Closed || stats.Unloads != 3 || stats.Evictions != 1 {
		t.Fatalf("unexpected stats after Close: %+v", stats)
	}
	if _, _, err := cache.GetOrLoad(k1, img1); !errors.Is(err, ErrCacheClosed) {
		t.Fatalf("expected ErrCacheClosed, got %v", err)
	}
}

func TestModuleCacheByteCapEviction(t *testing.T) {
	fake := newFakeDriverBackend()
	cache := NewModuleCache(fake, CacheConfig{MaxEntries: 10, MaxBytes: 180})

	imgA := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 36)
	imgB := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 36)

	if _, _, err := cache.GetOrLoad(CacheKey{SourceHash: "a"}, imgA); err != nil {
		t.Fatalf("load a: %v", err)
	}
	if _, _, err := cache.GetOrLoad(CacheKey{SourceHash: "b"}, imgB); err != nil {
		t.Fatalf("load b: %v", err)
	}

	stats := cache.Stats()
	if stats.Entries != 1 || stats.Bytes != int64(len(imgB)) || stats.Evictions != 1 || stats.Unloads != 1 {
		t.Fatalf("unexpected byte-cap stats: %+v", stats)
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if fake.liveCount() != 0 {
		t.Fatalf("liveCount=%d, want 0", fake.liveCount())
	}
}

func TestModuleCacheConcurrentAccess(t *testing.T) {
	fake := newFakeDriverBackend()
	cache := NewModuleCache(fake, CacheConfig{MaxEntries: 4, MaxBytes: 4096})
	img := buildSyntheticCubin(cubinelf.ABIVersionCUDA13, 120, 16)

	var wg sync.WaitGroup
	errCh := make(chan error, 32)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				key := CacheKey{
					SourceHash: fmt.Sprintf("src-%d", (id+i)%6),
					SMArch:     "sm_120",
				}
				if _, _, err := cache.GetOrLoad(key, img); err != nil {
					errCh <- err
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent GetOrLoad error: %v", err)
	}

	if fake.liveCount() > 4 {
		t.Fatalf("liveCount=%d exceeds maxEntries=4", fake.liveCount())
	}
	if err := cache.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if fake.liveCount() != 0 {
		t.Fatalf("liveCount after Close=%d, want 0", fake.liveCount())
	}
}

func TestDriverWorkerQuarantine(t *testing.T) {
	t.Run("panic_quarantines_thread", func(t *testing.T) {
		fake := newFakeDriverBackend()
		var quarantinedCount atomic.Int32
		worker := newDriverWorkerWithHook(fake, func() {
			quarantinedCount.Add(1)
		})
		defer worker.Close()

		cfg := LaunchConfig{GridDimX: 1, GridDimY: 1, GridDimZ: 1, BlockDimX: 32, BlockDimY: 1, BlockDimZ: 1}
		if err := worker.LaunchDirect(FunctionHandle(1), cfg, uint32(10), uintptr(0x1000)); err != nil {
			t.Fatalf("LaunchDirect: %v", err)
		}

		err := worker.Do(func(b DriverBackend) error {
			panic("simulated native fault")
		})
		if !errors.Is(err, ErrThreadQuarantined) {
			t.Fatalf("expected ErrThreadQuarantined on panic, got %v", err)
		}
		if !worker.Quarantined() {
			t.Fatalf("expected worker.Quarantined() == true")
		}
		if quarantinedCount.Load() != 1 {
			t.Fatalf("quarantinedCount=%d, want 1", quarantinedCount.Load())
		}

		if err := worker.Do(func(b DriverBackend) error { return nil }); !errors.Is(err, ErrThreadQuarantined) {
			t.Fatalf("subsequent Do: expected ErrThreadQuarantined, got %v", err)
		}
	})

	t.Run("context_poison_quarantines_thread", func(t *testing.T) {
		fake := newFakeDriverBackend()
		fake.launchErr = &CUDAError{Op: "cuLaunchKernel", Code: CUDAErrorIllegalAddress}
		var quarantinedCount atomic.Int32
		worker := newDriverWorkerWithHook(fake, func() {
			quarantinedCount.Add(1)
		})
		defer worker.Close()

		cfg := LaunchConfig{GridDimX: 1, GridDimY: 1, GridDimZ: 1, BlockDimX: 1, BlockDimY: 1, BlockDimZ: 1}
		err := worker.LaunchDirect(FunctionHandle(2), cfg)
		var ce *CUDAError
		if !errors.As(err, &ce) || ce.Code != CUDAErrorIllegalAddress {
			t.Fatalf("expected CUDAErrorIllegalAddress, got %v", err)
		}
		<-worker.exited
		if !worker.Quarantined() || quarantinedCount.Load() != 1 {
			t.Fatalf("expected thread quarantined after illegal address, got q=%v count=%d", worker.Quarantined(), quarantinedCount.Load())
		}
		if err := worker.Do(func(b DriverBackend) error { return nil }); !errors.Is(err, ErrThreadQuarantined) {
			t.Fatalf("expected ErrThreadQuarantined after poison, got %v", err)
		}
	})
}

func TestOpenDriverMissingLibrary(t *testing.T) {
	_, err := OpenDriver("nonexistent_fak_nvcuda_driver_99999.dll")
	if !errors.Is(err, ErrNoCUDADriver) {
		t.Fatalf("expected ErrNoCUDADriver, got %v", err)
	}
}

// TestOpenDriverMissingLibraryFailsClosed pins the no-cgo dlopen path: a
// missing shared object must surface as ErrNoCUDADriver through the dl*
// trampolines rather than faulting inside cgocall.
func TestOpenDriverMissingLibraryFailsClosed(t *testing.T) {
	_, err := OpenDriver("libfak_nocgo_missing_driver_99999.so.1")
	if !errors.Is(err, ErrNoCUDADriver) {
		t.Fatalf("expected ErrNoCUDADriver for missing .so, got %v", err)
	}
}
