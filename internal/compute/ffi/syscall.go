// SPDX-License-Identifier: Apache-2.0

package ffi

import (
	"errors"
	"fmt"
	"strings"
	"sync"
	"unsafe"
)

const (
	MaxSyscallArgs       = 32
	DefaultNoCgoProvider = "internal/compute/ffi"
)

var (
	ErrNilFunction            = errors.New("ffi: nil function pointer")
	ErrTooManyArgs            = errors.New("ffi: argument count exceeds maximum")
	ErrClosedLibrary          = errors.New("ffi: library is closed")
	ErrEmptyPath              = errors.New("ffi: empty library path")
	ErrEmptySymbol            = errors.New("ffi: empty symbol name")
	ErrNulByte                = errors.New("ffi: string contains embedded NUL byte")
	ErrDuplicateNoCgoProvider = errors.New("ffi: competing !cgo FFI provider already registered")
	ErrShortArgBuffer         = errors.New("ffi: destination argument buffer too small")
)

var (
	noCgoMu       sync.Mutex
	noCgoProvider string
)

func RegisterNoCgoProvider(name string) error {
	if name == "" {
		return errors.New("ffi: empty !cgo provider name")
	}
	noCgoMu.Lock()
	defer noCgoMu.Unlock()
	if noCgoProvider == "" {
		noCgoProvider = name
		return nil
	}
	if noCgoProvider == name {
		return nil
	}
	return fmt.Errorf("%w: active=%q requested=%q", ErrDuplicateNoCgoProvider, noCgoProvider, name)
}

func NoCgoProvider() string {
	noCgoMu.Lock()
	defer noCgoMu.Unlock()
	return noCgoProvider
}

func resetNoCgoProviderForTest() {
	noCgoMu.Lock()
	noCgoProvider = ""
	noCgoMu.Unlock()
}

type Library struct {
	mu     sync.RWMutex
	path   string
	handle uintptr
	closed bool
}

func Open(path string) (*Library, error) {
	if path == "" {
		return nil, ErrEmptyPath
	}
	h, err := OpenLibrary(path)
	if err != nil {
		return nil, err
	}
	return &Library{path: path, handle: h}, nil
}

func (l *Library) Handle() uintptr {
	if l == nil {
		return 0
	}
	l.mu.RLock()
	defer l.mu.RUnlock()
	if l.closed {
		return 0
	}
	return l.handle
}

func (l *Library) Path() string {
	if l == nil {
		return ""
	}
	return l.path
}

func (l *Library) Sym(name string) (uintptr, error) {
	if l == nil {
		return 0, ErrClosedLibrary
	}
	if name == "" {
		return 0, ErrEmptySymbol
	}
	l.mu.RLock()
	defer l.mu.RUnlock()
	if l.closed || l.handle == 0 {
		return 0, ErrClosedLibrary
	}
	return Sym(l.handle, name)
}

func (l *Library) Close() error {
	if l == nil {
		return nil
	}
	l.mu.Lock()
	if l.closed || l.handle == 0 {
		l.closed = true
		l.handle = 0
		l.mu.Unlock()
		return nil
	}
	h := l.handle
	l.closed = true
	l.handle = 0
	l.mu.Unlock()
	return CloseLibrary(h)
}

func PackArgs(dst []uintptr, args ...uintptr) (int, error) {
	if len(args) > MaxSyscallArgs {
		return 0, fmt.Errorf("%w: got %d, max %d", ErrTooManyArgs, len(args), MaxSyscallArgs)
	}
	if len(dst) < len(args) {
		return 0, fmt.Errorf("%w: dst=%d args=%d", ErrShortArgBuffer, len(dst), len(args))
	}
	copy(dst, args)
	for i := len(args); i < len(dst); i++ {
		dst[i] = 0
	}
	return len(args), nil
}

func CString(s string) ([]byte, uintptr, error) {
	if strings.IndexByte(s, 0) >= 0 {
		return nil, 0, ErrNulByte
	}
	buf := make([]byte, len(s)+1)
	copy(buf, s)
	return buf, uintptr(unsafe.Pointer(&buf[0])), nil
}

//go:uintptrescapes
func SyscallN(fn uintptr, args ...uintptr) (r1, r2 uintptr, err error) {
	if fn == 0 {
		return 0, 0, ErrNilFunction
	}
	if len(args) > MaxSyscallArgs {
		return 0, 0, fmt.Errorf("%w: got %d, max %d", ErrTooManyArgs, len(args), MaxSyscallArgs)
	}
	return syscallN(fn, args...)
}
