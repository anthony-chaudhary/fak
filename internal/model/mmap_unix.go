//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd || solaris

package model

import (
	"io"
	"os"
	"syscall"
)

func mmapOpen(path string) ([]byte, io.Closer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, nil, err
	}
	size := st.Size()
	if size <= 0 || size != int64(int(size)) {
		_ = f.Close()
		return nil, nil, errMmapUnsupported
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		_ = f.Close()
		return nil, nil, err
	}
	return data, closerFunc(func() error {
		merr := syscall.Munmap(data)
		ferr := f.Close()
		if merr != nil {
			return merr
		}
		return ferr
	}), nil
}
