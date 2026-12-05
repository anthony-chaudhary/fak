//go:build !arm64 || (fakaccel && darwin && cgo)

package model

import "os"

var q4kInt8Default = envEnabled("FAK_KQ_INT8")

func envEnabled(name string) bool {
	switch os.Getenv(name) {
	case "1", "on", "true":
		return true
	default:
		return false
	}
}

func q4kSDOTEnabled() bool {
	if q4kSDOTForce != 0 {
		return q4kSDOTForce > 0
	}
	return q4kInt8Default
}
