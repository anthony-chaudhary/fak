// SPDX-License-Identifier: Apache-2.0

package cudadrv

import (
	"bytes"
	"container/list"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute/ffi"
)

var (
	ErrNoNVJitLink     = errors.New("cudadrv: libnvJitLink library not available")
	ErrNVJitLinkClosed = errors.New("cudadrv: nvJitLink backend is closed")
	ErrEmptyPTX        = errors.New("cudadrv: empty PTX input")
	ErrNVJitLinkSymbol = errors.New("cudadrv: required nvJitLink symbol not found")
)

type NVJitLinkResult uint32

const (
	NVJitLinkSuccess                 NVJitLinkResult = 0
	NVJitLinkErrorUnrecognizedOption NVJitLinkResult = 1
	NVJitLinkErrorMissingArch        NVJitLinkResult = 2
	NVJitLinkErrorInvalidInput       NVJitLinkResult = 3
	NVJitLinkErrorPTXCompile         NVJitLinkResult = 4
	NVJitLinkErrorNVVMCompile        NVJitLinkResult = 5
	NVJitLinkErrorInternal           NVJitLinkResult = 6
	NVJitLinkErrorThreadPool         NVJitLinkResult = 7
	NVJitLinkErrorUnrecognizedInput  NVJitLinkResult = 8
	NVJitLinkErrorFinalization       NVJitLinkResult = 9
)

func (r NVJitLinkResult) String() string {
	switch r {
	case NVJitLinkSuccess:
		return "NVJITLINK_SUCCESS"
	case NVJitLinkErrorUnrecognizedOption:
		return "NVJITLINK_ERROR_UNRECOGNIZED_OPTION"
	case NVJitLinkErrorMissingArch:
		return "NVJITLINK_ERROR_MISSING_ARCH"
	case NVJitLinkErrorInvalidInput:
		return "NVJITLINK_ERROR_INVALID_INPUT"
	case NVJitLinkErrorPTXCompile:
		return "NVJITLINK_ERROR_PTXCOMPILE"
	case NVJitLinkErrorNVVMCompile:
		return "NVJITLINK_ERROR_NVVMCOMPILE"
	case NVJitLinkErrorInternal:
		return "NVJITLINK_ERROR_INTERNAL"
	case NVJitLinkErrorThreadPool:
		return "NVJITLINK_ERROR_THREADPOOL"
	case NVJitLinkErrorUnrecognizedInput:
		return "NVJITLINK_ERROR_UNRECOGNIZED_INPUT"
	case NVJitLinkErrorFinalization:
		return "NVJITLINK_ERROR_FINALIZATION"
	default:
		return fmt.Sprintf("NVJITLINK_ERROR_%d", uint32(r))
	}
}

type NVJitLinkError struct {
	Op   string
	Code NVJitLinkResult
	Log  string
}

func (e *NVJitLinkError) Error() string {
	if e == nil {
		return "<nil>"
	}
	if e.Log != "" {
		return fmt.Sprintf("cudadrv: %s failed: %s (%d): %s", e.Op, e.Code.String(), uint32(e.Code), e.Log)
	}
	return fmt.Sprintf("cudadrv: %s failed: %s (%d)", e.Op, e.Code.String(), uint32(e.Code))
}

func checkNVJitLinkResult(op string, r1 uintptr) error {
	code := NVJitLinkResult(r1)
	if code == NVJitLinkSuccess {
		return nil
	}
	return &NVJitLinkError{Op: op, Code: code}
}

type NVJitLinkInputType uint32

const (
	NVJitLinkInputNone    NVJitLinkInputType = 0
	NVJitLinkInputCubin   NVJitLinkInputType = 1
	NVJitLinkInputPTX     NVJitLinkInputType = 2
	NVJitLinkInputLTOIR   NVJitLinkInputType = 3
	NVJitLinkInputFatbin  NVJitLinkInputType = 4
	NVJitLinkInputObject  NVJitLinkInputType = 5
	NVJitLinkInputLibrary NVJitLinkInputType = 6
)

type NVJitLinkHandle uintptr

type NVJitLinkBackend interface {
	Create(options []string) (NVJitLinkHandle, error)
	AddData(handle NVJitLinkHandle, inputType NVJitLinkInputType, data []byte, name string) error
	Complete(handle NVJitLinkHandle) error
	GetLinkedCubinSize(handle NVJitLinkHandle) (int, error)
	GetLinkedCubin(handle NVJitLinkHandle, dst []byte) error
	GetErrorLogSize(handle NVJitLinkHandle) (int, error)
	GetErrorLog(handle NVJitLinkHandle, dst []byte) error
	GetInfoLogSize(handle NVJitLinkHandle) (int, error)
	GetInfoLog(handle NVJitLinkHandle, dst []byte) error
	Destroy(handle NVJitLinkHandle) error
	Close() error
}

func DefaultNVJitLinkLibraryNames() []string {
	switch runtime.GOOS {
	case "windows":
		return []string{"nvJitLink_130_0.dll", "nvJitLink_120_0.dll", "nvJitLink.dll"}
	case "darwin":
		return []string{"libnvJitLink.dylib"}
	default:
		return []string{"libnvJitLink.so.13", "libnvJitLink.so.12", "libnvJitLink.so"}
	}
}

var nvJitLinkVersionSuffixes = []string{
	"13_0", "12_9", "12_8", "12_6", "12_5", "12_4", "12_3", "12_2", "12_1", "12_0",
}

func resolveNVJitLinkSym(lib *ffi.Library, base string) (uintptr, error) {
	if addr, err := lib.Sym(base); err == nil {
		return addr, nil
	}
	for _, ver := range nvJitLinkVersionSuffixes {
		if addr, err := lib.Sym("__" + base + "_" + ver); err == nil {
			return addr, nil
		}
	}
	return 0, fmt.Errorf("%w: %s", ErrNVJitLinkSymbol, base)
}

type FFINVJitLink struct {
	mu                 sync.RWMutex
	lib                *ffi.Library
	closed             bool
	create             uintptr
	addData            uintptr
	complete           uintptr
	getLinkedCubinSize uintptr
	getLinkedCubin     uintptr
	getErrorLogSize    uintptr
	getErrorLog        uintptr
	getInfoLogSize     uintptr
	getInfoLog         uintptr
	destroy            uintptr
}

func OpenNVJitLink(paths ...string) (*FFINVJitLink, error) {
	if len(paths) == 0 {
		paths = DefaultNVJitLinkLibraryNames()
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
			return nil, fmt.Errorf("%w: %v", ErrNoNVJitLink, lastErr)
		}
		return nil, ErrNoNVJitLink
	}

	j := &FFINVJitLink{lib: lib}
	syms := []struct {
		name string
		dst  *uintptr
		req  bool
	}{
		{"nvJitLinkCreate", &j.create, true},
		{"nvJitLinkAddData", &j.addData, true},
		{"nvJitLinkComplete", &j.complete, true},
		{"nvJitLinkGetLinkedCubinSize", &j.getLinkedCubinSize, true},
		{"nvJitLinkGetLinkedCubin", &j.getLinkedCubin, true},
		{"nvJitLinkGetErrorLogSize", &j.getErrorLogSize, false},
		{"nvJitLinkGetErrorLog", &j.getErrorLog, false},
		{"nvJitLinkGetInfoLogSize", &j.getInfoLogSize, false},
		{"nvJitLinkGetInfoLog", &j.getInfoLog, false},
		{"nvJitLinkDestroy", &j.destroy, true},
	}
	for _, s := range syms {
		addr, err := resolveNVJitLinkSym(lib, s.name)
		if err != nil {
			if s.req {
				_ = lib.Close()
				return nil, err
			}
			continue
		}
		*s.dst = addr
	}
	return j, nil
}

func (j *FFINVJitLink) Create(options []string) (NVJitLinkHandle, error) {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed {
		return 0, ErrNVJitLinkClosed
	}
	cBufs := make([][]byte, len(options))
	cPtrs := make([]uintptr, len(options))
	for i, opt := range options {
		buf, ptr, err := ffi.CString(opt)
		if err != nil {
			return 0, err
		}
		cBufs[i] = buf
		cPtrs[i] = ptr
	}
	var optsPtr uintptr
	if len(cPtrs) > 0 {
		optsPtr = uintptr(unsafe.Pointer(&cPtrs[0]))
	}
	var handle uintptr
	r1, _, err := ffi.SyscallN(j.create, uintptr(unsafe.Pointer(&handle)), uintptr(len(cPtrs)), optsPtr)
	runtime.KeepAlive(cBufs)
	runtime.KeepAlive(cPtrs)
	runtime.KeepAlive(&handle)
	if err != nil && r1 == 0 {
		return 0, err
	}
	if err := checkNVJitLinkResult("nvJitLinkCreate", r1); err != nil {
		return 0, err
	}
	return NVJitLinkHandle(handle), nil
}

func (j *FFINVJitLink) AddData(handle NVJitLinkHandle, inputType NVJitLinkInputType, data []byte, name string) error {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed {
		return ErrNVJitLinkClosed
	}
	if len(data) == 0 {
		return ErrEmptyPTX
	}
	nameBuf, namePtr, err := ffi.CString(name)
	if err != nil {
		return err
	}
	r1, _, callErr := ffi.SyscallN(
		j.addData,
		uintptr(handle),
		uintptr(inputType),
		uintptr(unsafe.Pointer(&data[0])),
		uintptr(len(data)),
		namePtr,
	)
	runtime.KeepAlive(data)
	runtime.KeepAlive(nameBuf)
	if callErr != nil && r1 == 0 {
		return callErr
	}
	return checkNVJitLinkResult("nvJitLinkAddData", r1)
}

func (j *FFINVJitLink) Complete(handle NVJitLinkHandle) error {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed {
		return ErrNVJitLinkClosed
	}
	r1, _, err := ffi.SyscallN(j.complete, uintptr(handle))
	if err != nil && r1 == 0 {
		return err
	}
	return checkNVJitLinkResult("nvJitLinkComplete", r1)
}

func (j *FFINVJitLink) GetLinkedCubinSize(handle NVJitLinkHandle) (int, error) {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed {
		return 0, ErrNVJitLinkClosed
	}
	var size uintptr
	r1, _, err := ffi.SyscallN(j.getLinkedCubinSize, uintptr(handle), uintptr(unsafe.Pointer(&size)))
	runtime.KeepAlive(&size)
	if err != nil && r1 == 0 {
		return 0, err
	}
	if err := checkNVJitLinkResult("nvJitLinkGetLinkedCubinSize", r1); err != nil {
		return 0, err
	}
	return int(size), nil
}

func (j *FFINVJitLink) GetLinkedCubin(handle NVJitLinkHandle, dst []byte) error {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed {
		return ErrNVJitLinkClosed
	}
	if len(dst) == 0 {
		return nil
	}
	r1, _, err := ffi.SyscallN(j.getLinkedCubin, uintptr(handle), uintptr(unsafe.Pointer(&dst[0])))
	runtime.KeepAlive(dst)
	if err != nil && r1 == 0 {
		return err
	}
	return checkNVJitLinkResult("nvJitLinkGetLinkedCubin", r1)
}

func (j *FFINVJitLink) GetErrorLogSize(handle NVJitLinkHandle) (int, error) {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed || j.getErrorLogSize == 0 {
		return 0, nil
	}
	var size uintptr
	r1, _, err := ffi.SyscallN(j.getErrorLogSize, uintptr(handle), uintptr(unsafe.Pointer(&size)))
	runtime.KeepAlive(&size)
	if err != nil && r1 == 0 {
		return 0, err
	}
	if err := checkNVJitLinkResult("nvJitLinkGetErrorLogSize", r1); err != nil {
		return 0, err
	}
	return int(size), nil
}

func (j *FFINVJitLink) GetErrorLog(handle NVJitLinkHandle, dst []byte) error {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed || j.getErrorLog == 0 || len(dst) == 0 {
		return nil
	}
	r1, _, err := ffi.SyscallN(j.getErrorLog, uintptr(handle), uintptr(unsafe.Pointer(&dst[0])))
	runtime.KeepAlive(dst)
	if err != nil && r1 == 0 {
		return err
	}
	return checkNVJitLinkResult("nvJitLinkGetErrorLog", r1)
}

func (j *FFINVJitLink) GetInfoLogSize(handle NVJitLinkHandle) (int, error) {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed || j.getInfoLogSize == 0 {
		return 0, nil
	}
	var size uintptr
	r1, _, err := ffi.SyscallN(j.getInfoLogSize, uintptr(handle), uintptr(unsafe.Pointer(&size)))
	runtime.KeepAlive(&size)
	if err != nil && r1 == 0 {
		return 0, err
	}
	if err := checkNVJitLinkResult("nvJitLinkGetInfoLogSize", r1); err != nil {
		return 0, err
	}
	return int(size), nil
}

func (j *FFINVJitLink) GetInfoLog(handle NVJitLinkHandle, dst []byte) error {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed || j.getInfoLog == 0 || len(dst) == 0 {
		return nil
	}
	r1, _, err := ffi.SyscallN(j.getInfoLog, uintptr(handle), uintptr(unsafe.Pointer(&dst[0])))
	runtime.KeepAlive(dst)
	if err != nil && r1 == 0 {
		return err
	}
	return checkNVJitLinkResult("nvJitLinkGetInfoLog", r1)
}

func (j *FFINVJitLink) Destroy(handle NVJitLinkHandle) error {
	j.mu.RLock()
	defer j.mu.RUnlock()
	if j.closed {
		return ErrNVJitLinkClosed
	}
	if handle == 0 {
		return nil
	}
	h := uintptr(handle)
	r1, _, err := ffi.SyscallN(j.destroy, uintptr(unsafe.Pointer(&h)))
	runtime.KeepAlive(&h)
	if err != nil && r1 == 0 {
		return err
	}
	return checkNVJitLinkResult("nvJitLinkDestroy", r1)
}

func (j *FFINVJitLink) Close() error {
	j.mu.Lock()
	if j.closed {
		j.mu.Unlock()
		return nil
	}
	j.closed = true
	lib := j.lib
	j.lib = nil
	j.mu.Unlock()
	if lib != nil {
		return lib.Close()
	}
	return nil
}

type NVJitLinkOptions struct {
	SMArch           string
	Flags            []string
	ToolchainVersion string
	UnitName         string
	ConstParams      string
}

type CompileResult struct {
	Cubin    []byte
	InfoLog  string
	Key      CacheKey
	CacheHit bool
}

type cubinCacheEntry struct {
	digest  string
	cubin   []byte
	infoLog string
}

type NVJitLinkCompiler struct {
	mu         sync.Mutex
	backend    NVJitLinkBackend
	maxEntries int
	maxBytes   int64
	curBytes   int64
	lru        *list.List
	entries    map[string]*list.Element
	hits       uint64
	misses     uint64
	evictions  uint64
}

func NewNVJitLinkCompiler(backend NVJitLinkBackend, cfg CacheConfig) *NVJitLinkCompiler {
	maxEntries := cfg.MaxEntries
	if maxEntries <= 0 {
		maxEntries = DefaultCacheMaxEntries
	}
	maxBytes := cfg.MaxBytes
	if maxBytes <= 0 {
		maxBytes = DefaultCacheMaxBytes
	}
	return &NVJitLinkCompiler{
		backend:    backend,
		maxEntries: maxEntries,
		maxBytes:   maxBytes,
		lru:        list.New(),
		entries:    make(map[string]*list.Element),
	}
}

func buildNVJitLinkFlags(opts NVJitLinkOptions) []string {
	hasArch := false
	for _, f := range opts.Flags {
		if strings.HasPrefix(f, "-arch=") {
			hasArch = true
			break
		}
	}
	var out []string
	if opts.SMArch != "" && !hasArch {
		out = append(out, "-arch="+opts.SMArch)
	}
	out = append(out, opts.Flags...)
	return out
}

func (c *NVJitLinkCompiler) CacheKeyForPTX(ptx []byte, opts NVJitLinkOptions) CacheKey {
	return CacheKey{
		SourceHash:       HashBytes(ptx),
		CompilerFlags:    buildNVJitLinkFlags(opts),
		ToolchainVersion: opts.ToolchainVersion,
		SMArch:           opts.SMArch,
		ConstParams:      opts.ConstParams,
	}
}

func (c *NVJitLinkCompiler) CompilePTX(ptx []byte, opts NVJitLinkOptions) (CompileResult, error) {
	if len(ptx) == 0 {
		return CompileResult{}, ErrEmptyPTX
	}
	flags := buildNVJitLinkFlags(opts)
	key := CacheKey{
		SourceHash:       HashBytes(ptx),
		CompilerFlags:    flags,
		ToolchainVersion: opts.ToolchainVersion,
		SMArch:           opts.SMArch,
		ConstParams:      opts.ConstParams,
	}
	digest := key.Digest()

	c.mu.Lock()
	if el, ok := c.entries[digest]; ok {
		c.lru.MoveToFront(el)
		c.hits++
		entry := el.Value.(*cubinCacheEntry)
		cubinCopy := append([]byte(nil), entry.cubin...)
		infoLog := entry.infoLog
		c.mu.Unlock()
		return CompileResult{
			Cubin:    cubinCopy,
			InfoLog:  infoLog,
			Key:      key,
			CacheHit: true,
		}, nil
	}
	c.misses++
	backend := c.backend
	c.mu.Unlock()

	if backend == nil {
		return CompileResult{}, ErrNoNVJitLink
	}

	handle, err := backend.Create(flags)
	if err != nil {
		return CompileResult{}, err
	}
	defer func() {
		_ = backend.Destroy(handle)
	}()

	unitName := opts.UnitName
	if unitName == "" {
		unitName = "kernel.ptx"
	}
	if err := backend.AddData(handle, NVJitLinkInputPTX, ptx, unitName); err != nil {
		return CompileResult{}, attachErrorLog(backend, handle, err)
	}
	if err := backend.Complete(handle); err != nil {
		return CompileResult{}, attachErrorLog(backend, handle, err)
	}

	cubinSize, err := backend.GetLinkedCubinSize(handle)
	if err != nil {
		return CompileResult{}, attachErrorLog(backend, handle, err)
	}
	if cubinSize <= 0 {
		return CompileResult{}, fmt.Errorf("%w: empty linked cubin", ErrInvalidImage)
	}
	cubin := make([]byte, cubinSize)
	if err := backend.GetLinkedCubin(handle, cubin); err != nil {
		return CompileResult{}, attachErrorLog(backend, handle, err)
	}

	infoLog := readInfoLog(backend, handle)

	c.storeCompiled(digest, cubin, infoLog)
	return CompileResult{
		Cubin:    append([]byte(nil), cubin...),
		InfoLog:  infoLog,
		Key:      key,
		CacheHit: false,
	}, nil
}

func (c *NVJitLinkCompiler) CompilePTXAndLoad(modCache *ModuleCache, ptx []byte, opts NVJitLinkOptions) (ModuleHandle, CompileResult, error) {
	if modCache == nil {
		return 0, CompileResult{}, ErrCacheClosed
	}
	key := c.CacheKeyForPTX(ptx, opts)
	if h, ok := modCache.Get(key); ok {
		return h, CompileResult{Key: key, CacheHit: true}, nil
	}
	res, err := c.CompilePTX(ptx, opts)
	if err != nil {
		return 0, CompileResult{}, err
	}
	h, _, err := modCache.GetOrLoad(res.Key, res.Cubin)
	if err != nil {
		return 0, res, err
	}
	return h, res, nil
}

func (c *NVJitLinkCompiler) storeCompiled(digest string, cubin []byte, infoLog string) {
	size := int64(len(cubin))
	if size > c.maxBytes {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if el, ok := c.entries[digest]; ok {
		c.lru.MoveToFront(el)
		return
	}
	for c.lru.Len() > 0 && (c.lru.Len() >= c.maxEntries || c.curBytes+size > c.maxBytes) {
		back := c.lru.Back()
		if back == nil {
			break
		}
		ev := back.Value.(*cubinCacheEntry)
		c.lru.Remove(back)
		delete(c.entries, ev.digest)
		c.curBytes -= int64(len(ev.cubin))
		if c.curBytes < 0 {
			c.curBytes = 0
		}
		c.evictions++
	}
	entry := &cubinCacheEntry{
		digest:  digest,
		cubin:   append([]byte(nil), cubin...),
		infoLog: infoLog,
	}
	el := c.lru.PushFront(entry)
	c.entries[digest] = el
	c.curBytes += size
}

func (c *NVJitLinkCompiler) Stats() CacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return CacheStats{
		Hits:       c.hits,
		Misses:     c.misses,
		Evictions:  c.evictions,
		Entries:    len(c.entries),
		Bytes:      c.curBytes,
		MaxEntries: c.maxEntries,
		MaxBytes:   c.maxBytes,
	}
}

func attachErrorLog(backend NVJitLinkBackend, handle NVJitLinkHandle, err error) error {
	size, sizeErr := backend.GetErrorLogSize(handle)
	if sizeErr != nil || size <= 0 {
		return err
	}
	buf := make([]byte, size)
	if readErr := backend.GetErrorLog(handle, buf); readErr != nil {
		return err
	}
	logText := strings.TrimSpace(string(bytes.TrimRight(buf, "\x00")))
	if logText == "" {
		return err
	}
	var je *NVJitLinkError
	if errors.As(err, &je) {
		je.Log = logText
		return je
	}
	return fmt.Errorf("%w: %s", err, logText)
}

func readInfoLog(backend NVJitLinkBackend, handle NVJitLinkHandle) string {
	size, err := backend.GetInfoLogSize(handle)
	if err != nil || size <= 0 {
		return ""
	}
	buf := make([]byte, size)
	if err := backend.GetInfoLog(handle, buf); err != nil {
		return ""
	}
	return strings.TrimSpace(string(bytes.TrimRight(buf, "\x00")))
}
