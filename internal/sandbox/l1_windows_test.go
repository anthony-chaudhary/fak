//go:build windows

package sandbox

import "testing"

func TestEffectiveWindowsJobMemoryLimit(t *testing.T) {
	if got := effectiveWindowsJobMemoryLimit(0); got != 0 {
		t.Fatalf("effectiveWindowsJobMemoryLimit(0) = %d, want 0", got)
	}
	if got := effectiveWindowsJobMemoryLimit(-1); got != 0 {
		t.Fatalf("effectiveWindowsJobMemoryLimit(-1) = %d, want 0", got)
	}
	low := int64(512 * 1024 * 1024)
	if got := effectiveWindowsJobMemoryLimit(low); got != uintptr(windowsMinJobMemoryLimitBytes) {
		t.Fatalf("effectiveWindowsJobMemoryLimit(%d) = %d, want %d", low, got, windowsMinJobMemoryLimitBytes)
	}
	high := int64(4 * 1024 * 1024 * 1024)
	if got := effectiveWindowsJobMemoryLimit(high); got != uintptr(high) {
		t.Fatalf("effectiveWindowsJobMemoryLimit(%d) = %d, want %d", high, got, high)
	}
}
