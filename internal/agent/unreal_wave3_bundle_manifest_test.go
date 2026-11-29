package agent

import (
	"errors"
	"path/filepath"
	"testing"
)

func TestUnrealWave3BundleManifest(t *testing.T) {
	dir := t.TempDir()
	manifestPath := filepath.Join(dir, "manifest.json")
	files := map[string][]byte{
		"bin/runner": []byte("binary"),
		"config.yml": []byte("k: v\n"),
	}

	m, err := BuildUnrealBundleManifest(manifestPath, "abc123", files)
	if err != nil {
		t.Fatalf("build manifest: %v", err)
	}
	if err := VerifyUnrealBundleManifest(m, files); err != nil {
		t.Fatalf("verify manifest: %v", err)
	}

	// Refuses overwrite.
	if _, err := BuildUnrealBundleManifest(manifestPath, "abc123", files); !errors.Is(err, ErrBundleExists) {
		t.Fatalf("expected ErrBundleExists on overwrite, got %v", err)
	}

	// Detects tampered payload.
	tampered := map[string][]byte{
		"bin/runner": []byte("tampered"),
		"config.yml": []byte("k: v\n"),
	}
	if err := VerifyUnrealBundleManifest(m, tampered); !errors.Is(err, ErrBundleDigestMismatch) {
		t.Fatalf("expected ErrBundleDigestMismatch, got %v", err)
	}
}
