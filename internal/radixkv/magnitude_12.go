package radixkv

import (
	"errors"
	"fmt"
	"io"
	"os"
	"syscall"
)

const (
	// FileFlagNoBuffering corresponds to Win32 FILE_FLAG_NO_BUFFERING.
	FileFlagNoBuffering uint32 = 0x20000000
	// FileFlagRandomAccess corresponds to Win32 FILE_FLAG_RANDOM_ACCESS.
	FileFlagRandomAccess uint32 = 0x10000000
	// ErrInvalidParameter corresponds to Win32 ERROR_INVALID_PARAMETER (87).
	ErrInvalidParameter = syscall.Errno(87)
)

// WeightOpenFunc opens a weight file with the requested Win32-style access flags.
type WeightOpenFunc func(path string, flags uint32) (io.ReadCloser, error)

// WeightOpenResult reports the opened reader and whether unbuffered direct I/O
// fell back to cached random-access I/O.
type WeightOpenResult struct {
	Reader         io.ReadCloser
	RequestedFlags uint32
	EffectiveFlags uint32
	UsedFallback   bool
}

// OpenWeightFileWithFallback opens path with FILE_FLAG_NO_BUFFERING when direct
// is true, falling back to FILE_FLAG_RANDOM_ACCESS on ERROR_INVALID_PARAMETER.
// When direct is false, it opens directly with FILE_FLAG_RANDOM_ACCESS.
func OpenWeightFileWithFallback(path string, direct bool, openFn WeightOpenFunc) (*WeightOpenResult, error) {
	if path == "" {
		return nil, fmt.Errorf("radixkv: empty weight path")
	}
	if openFn == nil {
		openFn = func(p string, _ uint32) (io.ReadCloser, error) {
			return os.Open(p)
		}
	}

	if !direct {
		r, err := openFn(path, FileFlagRandomAccess)
		if err != nil {
			return nil, err
		}
		return &WeightOpenResult{
			Reader:         r,
			RequestedFlags: FileFlagRandomAccess,
			EffectiveFlags: FileFlagRandomAccess,
			UsedFallback:   false,
		}, nil
	}

	r, err := openFn(path, FileFlagNoBuffering)
	if err == nil {
		return &WeightOpenResult{
			Reader:         r,
			RequestedFlags: FileFlagNoBuffering,
			EffectiveFlags: FileFlagNoBuffering,
			UsedFallback:   false,
		}, nil
	}
	if !errors.Is(err, ErrInvalidParameter) {
		return nil, err
	}

	fallbackReader, fbErr := openFn(path, FileFlagRandomAccess)
	if fbErr != nil {
		return nil, fbErr
	}
	return &WeightOpenResult{
		Reader:         fallbackReader,
		RequestedFlags: FileFlagNoBuffering,
		EffectiveFlags: FileFlagRandomAccess,
		UsedFallback:   true,
	}, nil
}
