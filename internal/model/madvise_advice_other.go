//go:build !darwin && !dragonfly && !freebsd && !linux && !netbsd && !openbsd

package model

func madviseAdvice(data []byte, off, length int, advice PageAdvice) bool { return false }
