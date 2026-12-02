//go:build linux

package model

import (
	"os"

	"golang.org/x/sys/unix"
)

func adviseEngramFile(f *os.File, off, size int64) {
	if f == nil {
		return
	}
	conn, err := f.SyscallConn()
	if err == nil {
		_ = conn.Control(func(fd uintptr) {
			_ = unix.Fadvise(int(fd), off, size, unix.FADV_WILLNEED)
		})
	}
}
