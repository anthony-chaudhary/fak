//go:build !linux

package model

import (
	"os"
	"unsafe"
)

const directIOBlockAlign = 4096

func directIOAvailable() bool {
	return false
}

func openDirectIO(path string) (*os.File, int64, bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, false, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, 0, false, err
	}
	return f, st.Size(), false, nil
}

func fadviseWillNeed(f *os.File, offset, length int64) error {
	return nil
}

func adviseMmapWillNeed(data []byte) error {
	return nil
}

func adviseMmapHugepage(data []byte) error {
	return nil
}

func isPtrAligned(b []byte, align uintptr) bool {
	if len(b) == 0 {
		return true
	}
	return uintptr(unsafe.Pointer(&b[0]))&(align-1) == 0
}
