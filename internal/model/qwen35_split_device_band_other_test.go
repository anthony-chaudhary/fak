//go:build !amd64

package model

import "testing"

// pinQwen35SplitBandGEMMForTest is a no-op off amd64: the AVX2-vs-AVX-512 tile drift it pins
// is amd64-only (see qwen35_split_device_band_amd64_test.go).
func pinQwen35SplitBandGEMMForTest(t *testing.T) { t.Helper() }
