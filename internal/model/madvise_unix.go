//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package model

import "golang.org/x/sys/unix"

func madviseWillneed(data []byte, off, length int) bool {
	if length <= 0 || off < 0 || off >= len(data) {
		return false
	}
	end := off + length
	if end > len(data) {
		end = len(data)
	}
	if page := unix.Getpagesize(); page > 0 {
		off -= off % page // round the start down to a page boundary (madvise requires it)
	}
	if err := unix.Madvise(data[off:end], unix.MADV_WILLNEED); err != nil {
		return false
	}
	return true
}
