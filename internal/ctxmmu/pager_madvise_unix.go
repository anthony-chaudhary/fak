//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package ctxmmu

import "golang.org/x/sys/unix"

func osMadviseRandom(data []byte) bool {
	if len(data) == 0 {
		return false
	}
	return unix.Madvise(data, unix.MADV_RANDOM) == nil
}

func osMadviseWillneed(data []byte, off, length int) bool {
	if length <= 0 || off < 0 || off >= len(data) {
		return false
	}
	end := off + length
	if end > len(data) {
		end = len(data)
	}
	if page := unix.Getpagesize(); page > 0 {
		off -= off % page
	}
	return unix.Madvise(data[off:end], unix.MADV_WILLNEED) == nil
}
