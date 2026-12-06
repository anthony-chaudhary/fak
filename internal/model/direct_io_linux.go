//go:build linux

package model

import (
	"os"
	"syscall"
	"unsafe"

	"golang.org/x/sys/unix"
)

const directIOBlockAlign = 4096

func directIOAvailable() bool {
	return true
}

func openDirectIO(path string) (*os.File, int64, bool, error) {
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_DIRECT, 0)
	direct := true
	if err != nil {
		f, err = os.Open(path)
		if err != nil {
			return nil, 0, false, err
		}
		direct = false
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, 0, false, err
	}
	return f, st.Size(), direct, nil
}

func fadviseWillNeed(f *os.File, offset, length int64) error {
	if f == nil || length <= 0 {
		return nil
	}
	return unix.Fadvise(int(f.Fd()), offset, length, unix.FADV_WILLNEED)
}

func adviseMmapWillNeed(data []byte) error {
	if len(data) == 0 {
		return nil
	}
	return unix.Madvise(data, unix.MADV_WILLNEED)
}

func adviseMmapHugepage(data []byte) error {
	if len(data) == 0 {
		return nil
	}
	return unix.Madvise(data, unix.MADV_HUGEPAGE)
}

func isPtrAligned(b []byte, align uintptr) bool {
	if len(b) == 0 {
		return true
	}
	return uintptr(unsafe.Pointer(&b[0]))&(align-1) == 0
}
