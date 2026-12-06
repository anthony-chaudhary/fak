// SPDX-License-Identifier: Apache-2.0

package cudadrv

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/compute/cubinelf"
	"github.com/anthony-chaudhary/fak/internal/compute/ffi"
)

const (
	MaxKernelArgs = 64

	fatbinMagic        uint32 = 0xba55ed50
	fatbinWrapperMagic uint32 = 0x466243b1
)

var (
	ErrNoCUDADriver      = errors.New("cudadrv: CUDA driver library not available")
	ErrDriverClosed      = errors.New("cudadrv: CUDA driver is closed")
	ErrThreadQuarantined = errors.New("cudadrv: CUDA worker OS thread is quarantined")
	ErrInvalidImage      = errors.New("cudadrv: invalid or unsupported CUDA module image")
	ErrUncoveredArch     = errors.New("cudadrv: cubin architecture is uncovered on target device")
	ErrInvalidLaunch     = errors.New("cudadrv: invalid kernel launch configuration")
	ErrTooManyKernelArgs = errors.New("cudadrv: kernel argument count exceeds maximum")
	ErrUnsupportedArg    = errors.New("cudadrv: unsupported kernel argument type")
	ErrMissingSymbol     = errors.New("cudadrv: required CUDA driver symbol not found")
)

type CUResult uint32

const (
	CUDASuccess             CUResult = 0
	CUDAErrorInvalidValue   CUResult = 1
	CUDAErrorOutOfMemory    CUResult = 2
	CUDAErrorNotInitialized CUResult = 3
	CUDAErrorDeinitialized  CUResult = 4
	CUDAErrorNoDevice       CUResult = 100
	CUDAErrorInvalidDevice  CUResult = 101
	CUDAErrorInvalidImage   CUResult = 200
	CUDAErrorInvalidContext CUResult = 201
	CUDAErrorNotFound       CUResult = 500
	CUDAErrorNotReady       CUResult = 600
	CUDAErrorIllegalAddress CUResult = 700
	CUDAErrorLaunchOutOfRes CUResult = 701
	CUDAErrorLaunchTimeout  CUResult = 702
	CUDAErrorLaunchFailed   CUResult = 719
	CUDAErrorUnknown        CUResult = 999
)

func (r CUResult) String() string {
	switch r {
	case CUDASuccess:
		return "CUDA_SUCCESS"
	case CUDAErrorInvalidValue:
		return "CUDA_ERROR_INVALID_VALUE"
	case CUDAErrorOutOfMemory:
		return "CUDA_ERROR_OUT_OF_MEMORY"
	case CUDAErrorNotInitialized:
		return "CUDA_ERROR_NOT_INITIALIZED"
	case CUDAErrorDeinitialized:
		return "CUDA_ERROR_DEINITIALIZED"
	case CUDAErrorNoDevice:
		return "CUDA_ERROR_NO_DEVICE"
	case CUDAErrorInvalidDevice:
		return "CUDA_ERROR_INVALID_DEVICE"
	case CUDAErrorInvalidImage:
		return "CUDA_ERROR_INVALID_IMAGE"
	case CUDAErrorInvalidContext:
		return "CUDA_ERROR_INVALID_CONTEXT"
	case CUDAErrorNotFound:
		return "CUDA_ERROR_NOT_FOUND"
	case CUDAErrorNotReady:
		return "CUDA_ERROR_NOT_READY"
	case CUDAErrorIllegalAddress:
		return "CUDA_ERROR_ILLEGAL_ADDRESS"
	case CUDAErrorLaunchOutOfRes:
		return "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"
	case CUDAErrorLaunchTimeout:
		return "CUDA_ERROR_LAUNCH_TIMEOUT"
	case CUDAErrorLaunchFailed:
		return "CUDA_ERROR_LAUNCH_FAILED"
	case CUDAErrorUnknown:
		return "CUDA_ERROR_UNKNOWN"
	default:
		return fmt.Sprintf("CUDA_ERROR_%d", uint32(r))
	}
}

type CUDAError struct {
	Op   string
	Code CUResult
}

func (e *CUDAError) Error() string {
	if e == nil {
		return "<nil>"
	}
	return fmt.Sprintf("cudadrv: %s failed: %s (%d)", e.Op, e.Code.String(), uint32(e.Code))
}

func checkCUResult(op string, r1 uintptr) error {
	code := CUResult(r1)
	if code == CUDASuccess {
		return nil
	}
	return &CUDAError{Op: op, Code: code}
}

type ImageKind uint8

const (
	ImageUnknown ImageKind = iota
	ImageELF
	ImageFatbin
	ImagePTX
)

func (k ImageKind) String() string {
	switch k {
	case ImageELF:
		return "elf-cubin"
	case ImageFatbin:
		return "fatbin"
	case ImagePTX:
		return "ptx"
	default:
		return "unknown"
	}
}

func DetectImageKind(image []byte) ImageKind {
	if len(image) >= 4 {
		if image[0] == 0x7f && image[1] == 'E' && image[2] == 'L' && image[3] == 'F' {
			return ImageELF
		}
		magic := binary.LittleEndian.Uint32(image[:4])
		if magic == fatbinMagic || magic == fatbinWrapperMagic {
			return ImageFatbin
		}
	}
	trimmed := bytes.TrimLeft(image, " \t\r\n")
	if bytes.HasPrefix(trimmed, []byte(".version")) ||
		bytes.HasPrefix(trimmed, []byte("//")) && bytes.Contains(trimmed, []byte(".version")) {
		return ImagePTX
	}
	return ImageUnknown
}

func CheckArchCoverage(cubinSM uint32, devMajor, devMinor int) (compute.CUDACoverage, error) {
	if cubinSM == 0 {
		return compute.CUDAUncovered, fmt.Errorf("%w: cubin SM arch is 0", ErrUncoveredArch)
	}
	archMajor := int(cubinSM / 10)
	archMinor := int(cubinSM % 10)
	cov := compute.ClassifyCUDAArchSingle(archMajor, archMinor, devMajor, devMinor)
	if cov == compute.CUDAUncovered {
		return cov, fmt.Errorf("%w: cubin sm_%d on device %d.%d", ErrUncoveredArch, cubinSM, devMajor, devMinor)
	}
	return cov, nil
}

func ValidateCubinCoverage(image []byte, devMajor, devMinor int) (compute.CUDACoverage, error) {
	kind := DetectImageKind(image)
	if kind != ImageELF {
		return compute.CUDAUncovered, fmt.Errorf("%w: expected ELF cubin, got %s", ErrInvalidImage, kind.String())
	}
	c, err := cubinelf.OpenCubin(bytes.NewReader(image), int64(len(image)))
	if err != nil {
		return compute.CUDAUncovered, fmt.Errorf("%w: %v", ErrInvalidImage, err)
	}
	defer c.Close()
	return CheckArchCoverage(c.SMArch, devMajor, devMinor)
}

type ModuleHandle uintptr
type FunctionHandle uintptr
type StreamHandle uintptr

type LaunchConfig struct {
	GridDimX       uint32
	GridDimY       uint32
	GridDimZ       uint32
	BlockDimX      uint32
	BlockDimY      uint32
	BlockDimZ      uint32
	SharedMemBytes uint32
	Stream         StreamHandle
}

func (c LaunchConfig) Validate() error {
	if c.GridDimX == 0 || c.GridDimY == 0 || c.GridDimZ == 0 {
		return fmt.Errorf("%w: grid dimensions must be non-zero (%d,%d,%d)", ErrInvalidLaunch, c.GridDimX, c.GridDimY, c.GridDimZ)
	}
	if c.BlockDimX == 0 || c.BlockDimY == 0 || c.BlockDimZ == 0 {
		return fmt.Errorf("%w: block dimensions must be non-zero (%d,%d,%d)", ErrInvalidLaunch, c.BlockDimX, c.BlockDimY, c.BlockDimZ)
	}
	return nil
}

type DriverBackend interface {
	Init(flags uint32) error
	ModuleLoadData(image []byte) (ModuleHandle, error)
	ModuleUnload(mod ModuleHandle) error
	ModuleGetFunction(mod ModuleHandle, name string) (FunctionHandle, error)
	LaunchKernel(fn FunctionHandle, cfg LaunchConfig, kernelParams []unsafe.Pointer) error
	Close() error
}

type ArgPack struct {
	storage [MaxKernelArgs]uint64
	ptrs    [MaxKernelArgs]unsafe.Pointer
	count   int
}

var argPackPool = sync.Pool{
	New: func() any {
		return &ArgPack{}
	},
}

func AcquireArgPack() *ArgPack {
	p := argPackPool.Get().(*ArgPack)
	p.Reset()
	return p
}

func ReleaseArgPack(p *ArgPack) {
	if p == nil {
		return
	}
	p.Reset()
	argPackPool.Put(p)
}

func (p *ArgPack) Reset() {
	for i := 0; i < p.count; i++ {
		p.storage[i] = 0
		p.ptrs[i] = nil
	}
	p.count = 0
}

func (p *ArgPack) Add(arg any) error {
	if p.count >= MaxKernelArgs {
		return fmt.Errorf("%w: max %d", ErrTooManyKernelArgs, MaxKernelArgs)
	}
	idx := p.count
	switch v := arg.(type) {
	case bool:
		if v {
			p.storage[idx] = 1
		} else {
			p.storage[idx] = 0
		}
	case int8:
		p.storage[idx] = uint64(uint8(v))
	case uint8:
		p.storage[idx] = uint64(v)
	case int16:
		p.storage[idx] = uint64(uint16(v))
	case uint16:
		p.storage[idx] = uint64(v)
	case int32:
		p.storage[idx] = uint64(uint32(v))
	case uint32:
		p.storage[idx] = uint64(v)
	case int64:
		p.storage[idx] = uint64(v)
	case uint64:
		p.storage[idx] = v
	case int:
		p.storage[idx] = uint64(v)
	case uint:
		p.storage[idx] = uint64(v)
	case float32:
		p.storage[idx] = uint64(math.Float32bits(v))
	case float64:
		p.storage[idx] = math.Float64bits(v)
	case uintptr:
		p.storage[idx] = uint64(v)
	case unsafe.Pointer:
		p.storage[idx] = uint64(uintptr(v))
	default:
		return fmt.Errorf("%w: %T", ErrUnsupportedArg, arg)
	}
	p.ptrs[idx] = unsafe.Pointer(&p.storage[idx])
	p.count++
	return nil
}

func (p *ArgPack) PackAll(args ...any) error {
	p.Reset()
	for _, a := range args {
		if err := p.Add(a); err != nil {
			p.Reset()
			return err
		}
	}
	return nil
}

func (p *ArgPack) KernelParams() []unsafe.Pointer {
	if p.count == 0 {
		return nil
	}
	return p.ptrs[:p.count]
}

func (p *ArgPack) Extra() unsafe.Pointer {
	return nil
}

func (p *ArgPack) Len() int {
	return p.count
}

func DefaultDriverLibraryNames() []string {
	switch runtime.GOOS {
	case "windows":
		return []string{"nvcuda.dll"}
	case "darwin":
		return []string{"libcuda.dylib"}
	default:
		return []string{"libcuda.so.1", "libcuda.so"}
	}
}

type FFIDriver struct {
	mu               sync.RWMutex
	lib              *ffi.Library
	closed           bool
	cuInit           uintptr
	cuModuleLoadData uintptr
	cuModuleUnload   uintptr
	cuModuleGetFunc  uintptr
	cuLaunchKernel   uintptr
	cuDriverGetVer   uintptr
	cuCtxSynchronize uintptr
}

func OpenDriver(paths ...string) (*FFIDriver, error) {
	if len(paths) == 0 {
		paths = DefaultDriverLibraryNames()
	}
	var lib *ffi.Library
	var lastErr error
	for _, p := range paths {
		if p == "" {
			continue
		}
		opened, err := ffi.Open(p)
		if err == nil {
			lib = opened
			break
		}
		lastErr = err
	}
	if lib == nil {
		if lastErr != nil {
			return nil, fmt.Errorf("%w: %v", ErrNoCUDADriver, lastErr)
		}
		return nil, ErrNoCUDADriver
	}

	d := &FFIDriver{lib: lib}
	syms := []struct {
		name string
		dst  *uintptr
		req  bool
	}{
		{"cuInit", &d.cuInit, true},
		{"cuModuleLoadData", &d.cuModuleLoadData, true},
		{"cuModuleUnload", &d.cuModuleUnload, true},
		{"cuModuleGetFunction", &d.cuModuleGetFunc, true},
		{"cuLaunchKernel", &d.cuLaunchKernel, true},
		{"cuDriverGetVersion", &d.cuDriverGetVer, false},
		{"cuCtxSynchronize", &d.cuCtxSynchronize, false},
	}
	for _, s := range syms {
		addr, err := lib.Sym(s.name)
		if err != nil {
			if s.req {
				_ = lib.Close()
				return nil, fmt.Errorf("%w: %s: %v", ErrMissingSymbol, s.name, err)
			}
			continue
		}
		*s.dst = addr
	}
	return d, nil
}

func (d *FFIDriver) Init(flags uint32) error {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.closed {
		return ErrDriverClosed
	}
	r1, _, err := ffi.SyscallN(d.cuInit, uintptr(flags))
	if err != nil && r1 == 0 {
		return err
	}
	return checkCUResult("cuInit", r1)
}

func (d *FFIDriver) DriverVersion() (int, error) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.closed {
		return 0, ErrDriverClosed
	}
	if d.cuDriverGetVer == 0 {
		return 0, fmt.Errorf("%w: cuDriverGetVersion", ErrMissingSymbol)
	}
	var ver int32
	r1, _, err := ffi.SyscallN(d.cuDriverGetVer, uintptr(unsafe.Pointer(&ver)))
	runtime.KeepAlive(&ver)
	if err != nil && r1 == 0 {
		return 0, err
	}
	if err := checkCUResult("cuDriverGetVersion", r1); err != nil {
		return 0, err
	}
	return int(ver), nil
}

func (d *FFIDriver) ModuleLoadData(image []byte) (ModuleHandle, error) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.closed {
		return 0, ErrDriverClosed
	}
	if len(image) == 0 {
		return 0, fmt.Errorf("%w: empty image", ErrInvalidImage)
	}
	kind := DetectImageKind(image)
	if kind == ImageUnknown {
		return 0, fmt.Errorf("%w: unrecognized header", ErrInvalidImage)
	}
	var mod uintptr
	r1, _, err := ffi.SyscallN(d.cuModuleLoadData, uintptr(unsafe.Pointer(&mod)), uintptr(unsafe.Pointer(&image[0])))
	runtime.KeepAlive(image)
	runtime.KeepAlive(&mod)
	if err != nil && r1 == 0 {
		return 0, err
	}
	if err := checkCUResult("cuModuleLoadData", r1); err != nil {
		return 0, err
	}
	return ModuleHandle(mod), nil
}

func (d *FFIDriver) ModuleUnload(mod ModuleHandle) error {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.closed {
		return ErrDriverClosed
	}
	if mod == 0 {
		return nil
	}
	r1, _, err := ffi.SyscallN(d.cuModuleUnload, uintptr(mod))
	if err != nil && r1 == 0 {
		return err
	}
	return checkCUResult("cuModuleUnload", r1)
}

func (d *FFIDriver) ModuleGetFunction(mod ModuleHandle, name string) (FunctionHandle, error) {
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.closed {
		return 0, ErrDriverClosed
	}
	cBuf, cPtr, err := ffi.CString(name)
	if err != nil {
		return 0, err
	}
	var fn uintptr
	r1, _, callErr := ffi.SyscallN(d.cuModuleGetFunc, uintptr(unsafe.Pointer(&fn)), uintptr(mod), cPtr)
	runtime.KeepAlive(cBuf)
	runtime.KeepAlive(&fn)
	if callErr != nil && r1 == 0 {
		return 0, callErr
	}
	if err := checkCUResult("cuModuleGetFunction", r1); err != nil {
		return 0, err
	}
	return FunctionHandle(fn), nil
}

func (d *FFIDriver) LaunchKernel(fn FunctionHandle, cfg LaunchConfig, kernelParams []unsafe.Pointer) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	d.mu.RLock()
	defer d.mu.RUnlock()
	if d.closed {
		return ErrDriverClosed
	}
	var paramsPtr uintptr
	if len(kernelParams) > 0 {
		paramsPtr = uintptr(unsafe.Pointer(&kernelParams[0]))
	}
	var extraPtr uintptr
	r1, _, err := ffi.SyscallN(
		d.cuLaunchKernel,
		uintptr(fn),
		uintptr(cfg.GridDimX),
		uintptr(cfg.GridDimY),
		uintptr(cfg.GridDimZ),
		uintptr(cfg.BlockDimX),
		uintptr(cfg.BlockDimY),
		uintptr(cfg.BlockDimZ),
		uintptr(cfg.SharedMemBytes),
		uintptr(cfg.Stream),
		paramsPtr,
		extraPtr,
	)
	runtime.KeepAlive(kernelParams)
	if err != nil && r1 == 0 {
		return err
	}
	return checkCUResult("cuLaunchKernel", r1)
}

func (d *FFIDriver) Close() error {
	d.mu.Lock()
	if d.closed {
		d.mu.Unlock()
		return nil
	}
	d.closed = true
	lib := d.lib
	d.lib = nil
	d.mu.Unlock()
	if lib != nil {
		return lib.Close()
	}
	return nil
}

type workerTask struct {
	fn   func(DriverBackend) error
	done chan error
}

type DriverWorker struct {
	backend      DriverBackend
	tasks        chan workerTask
	stop         chan struct{}
	exited       chan struct{}
	quarantined  atomic.Bool
	closed       atomic.Bool
	onQuarantine func()
}

func NewDriverWorker(backend DriverBackend) *DriverWorker {
	return newDriverWorkerWithHook(backend, nil)
}

func newDriverWorkerWithHook(backend DriverBackend, onQuarantine func()) *DriverWorker {
	w := &DriverWorker{
		backend:      backend,
		tasks:        make(chan workerTask),
		stop:         make(chan struct{}),
		exited:       make(chan struct{}),
		onQuarantine: onQuarantine,
	}
	go w.loop()
	return w
}

func (w *DriverWorker) loop() {
	runtime.LockOSThread()
	quarantined := false
	defer func() {
		if r := recover(); r != nil {
			quarantined = true
			w.quarantineThread()
		}
		if !quarantined {
			runtime.UnlockOSThread()
		}
		close(w.exited)
	}()

	for {
		select {
		case <-w.stop:
			return
		case task := <-w.tasks:
			err, panicked := w.runTask(task.fn)
			task.done <- err
			if panicked || isContextPoison(err) {
				quarantined = true
				w.quarantineThread()
				return
			}
		}
	}
}

func (w *DriverWorker) runTask(fn func(DriverBackend) error) (err error, panicked bool) {
	defer func() {
		if r := recover(); r != nil {
			panicked = true
			err = fmt.Errorf("%w: panic: %v", ErrThreadQuarantined, r)
		}
	}()
	return fn(w.backend), false
}

func (w *DriverWorker) quarantineThread() {
	// Intentionally skip runtime.UnlockOSThread so the Go runtime terminates the poisoned OS thread.
	w.quarantined.Store(true)
	if w.onQuarantine != nil {
		w.onQuarantine()
	}
}

func isContextPoison(err error) bool {
	var ce *CUDAError
	if !errors.As(err, &ce) {
		return false
	}
	switch ce.Code {
	case CUDAErrorIllegalAddress, CUDAErrorLaunchFailed, CUDAErrorDeinitialized, CUDAErrorInvalidContext:
		return true
	default:
		return false
	}
}

func (w *DriverWorker) Quarantined() bool {
	return w.quarantined.Load()
}

func (w *DriverWorker) Do(fn func(DriverBackend) error) error {
	if w.quarantined.Load() {
		return ErrThreadQuarantined
	}
	if w.closed.Load() {
		return ErrDriverClosed
	}
	task := workerTask{fn: fn, done: make(chan error, 1)}
	select {
	case w.tasks <- task:
	case <-w.exited:
		if w.quarantined.Load() {
			return ErrThreadQuarantined
		}
		return ErrDriverClosed
	}
	return <-task.done
}

func (w *DriverWorker) LoadModuleForDevice(image []byte, devMajor, devMinor int) (ModuleHandle, error) {
	kind := DetectImageKind(image)
	if kind == ImageUnknown {
		return 0, fmt.Errorf("%w: unrecognized module image", ErrInvalidImage)
	}
	if kind == ImageELF {
		if _, err := ValidateCubinCoverage(image, devMajor, devMinor); err != nil {
			return 0, err
		}
	}
	var handle ModuleHandle
	err := w.Do(func(b DriverBackend) error {
		h, loadErr := b.ModuleLoadData(image)
		if loadErr != nil {
			return loadErr
		}
		handle = h
		return nil
	})
	return handle, err
}

func (w *DriverWorker) LoadPTXForDevice(compiler *NVJitLinkCompiler, ptx []byte, devMajor, devMinor int, opts NVJitLinkOptions) (ModuleHandle, CompileResult, error) {
	if compiler == nil {
		return 0, CompileResult{}, ErrNoNVJitLink
	}
	if opts.SMArch == "" && devMajor > 0 {
		opts.SMArch = fmt.Sprintf("sm_%d%d", devMajor, devMinor)
	}
	res, err := compiler.CompilePTX(ptx, opts)
	if err != nil {
		return 0, CompileResult{}, err
	}
	h, err := w.LoadModuleForDevice(res.Cubin, devMajor, devMinor)
	if err != nil {
		return 0, res, err
	}
	return h, res, nil
}

func (w *DriverWorker) LaunchDirect(fn FunctionHandle, cfg LaunchConfig, args ...any) error {
	if err := cfg.Validate(); err != nil {
		return err
	}
	pack := AcquireArgPack()
	defer ReleaseArgPack(pack)
	if err := pack.PackAll(args...); err != nil {
		return err
	}
	return w.Do(func(b DriverBackend) error {
		return b.LaunchKernel(fn, cfg, pack.KernelParams())
	})
}

func (w *DriverWorker) Close() error {
	if w.closed.Swap(true) {
		return nil
	}
	close(w.stop)
	<-w.exited
	if w.backend != nil {
		return w.backend.Close()
	}
	return nil
}
