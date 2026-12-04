//go:build linux

package main

import (
	"os"
	"strings"
	"sync/atomic"
	"syscall"
	"unsafe"
)

const (
	earlyReadaheadCapBytes   = int64(2) << 30
	earlyReadaheadChunkBytes = 8 << 20
	madvPopulateRead         = 22
	madvWillneed             = 3
)

func startServeEarlyReadahead(ggufPath string) func() {
	path := strings.TrimSpace(ggufPath)
	if path == "" || os.Getenv("FAK_SERVE_EARLY_READAHEAD") == "0" {
		return func() {}
	}
	f, err := os.Open(path)
	if err != nil {
		return func() {}
	}
	st, err := f.Stat()
	if err != nil || st.Size() <= 0 {
		f.Close()
		return func() {}
	}
	limit := st.Size()
	if limit > earlyReadaheadCapBytes {
		limit = earlyReadaheadCapBytes
	}
	data, err := syscall.Mmap(int(f.Fd()), 0, int(limit), syscall.PROT_READ, syscall.MAP_SHARED)
	_ = f.Close()
	if err != nil || len(data) == 0 {
		return func() {}
	}

	var stop atomic.Bool
	go func() {
		defer syscall.Munmap(data)
		base := unsafe.Pointer(&data[0])
		for off := 0; off < len(data) && !stop.Load(); off += earlyReadaheadChunkBytes {
			n := earlyReadaheadChunkBytes
			if off+n > len(data) {
				n = len(data) - off
			}
			_, _, errno := syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Add(base, off)), uintptr(n), uintptr(madvPopulateRead))
			if errno == syscall.EINVAL {
				_, _, _ = syscall.Syscall(syscall.SYS_MADVISE, uintptr(unsafe.Add(base, off)), uintptr(n), uintptr(madvWillneed))
			}
		}
	}()

	return func() {
		stop.Store(true)
	}
}
