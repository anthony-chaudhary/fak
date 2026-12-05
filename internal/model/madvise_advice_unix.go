//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package model

import "golang.org/x/sys/unix"

func madviseAdvice(data []byte, off, length int, advice PageAdvice) bool {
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
	var kind int
	switch advice {
	case PageAdviceRandom:
		kind = unix.MADV_RANDOM
	case PageAdviceSequential:
		kind = unix.MADV_SEQUENTIAL
	default:
		kind = unix.MADV_NORMAL
	}
	if err := unix.Madvise(data[off:end], kind); err != nil {
		return false
	}
	return true
}
