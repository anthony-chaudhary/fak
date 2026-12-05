package ctxmmu

import "testing"

func TestPageOutCodecDefaultsToBlob(t *testing.T) {
	if got := pageOutBackendID(); got != "blob" {
		t.Fatalf("default page-out codec id = %q, want \"blob\"", got)
	}
	if got := New().codecID(); got != "blob" {
		t.Fatalf("constructed MMU codec id = %q, want \"blob\"", got)
	}
}

func TestPageOutCodecEnvOverride(t *testing.T) {
	t.Setenv("FAK_PAGEOUT_BACKEND", "blobfs")
	if got := pageOutBackendID(); got != "blobfs" {
		t.Fatalf("env override id = %q, want \"blobfs\"", got)
	}
	if got := New().codecID(); got != "blobfs" {
		t.Fatalf("MMU honored env codec id = %q, want \"blobfs\"", got)
	}
}

func TestZeroValueMMUFallsBackToBlob(t *testing.T) {
	var m MMU
	if got := m.codecID(); got != "blob" {
		t.Fatalf("zero-value MMU codec id = %q, want \"blob\"", got)
	}
}
