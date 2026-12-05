//go:build !darwin && !dragonfly && !freebsd && !linux && !netbsd && !openbsd

package model

func madviseWillneed(data []byte, off, length int) bool { return false }
