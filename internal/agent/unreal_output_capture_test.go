package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestUnrealOutputCaptureHeadTail(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "out.log")
	content := strings.Repeat("A", 50) + strings.Repeat("M", 100) + strings.Repeat("Z", 50)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write file: %v", err)
	}

	full, truncated, err := CaptureUnrealOutputHeadTail(path, 500)
	if err != nil || truncated || full != content {
		t.Fatalf("expected untruncated read, truncated=%v err=%v", truncated, err)
	}

	sliced, truncated, err := CaptureUnrealOutputHeadTail(path, 100)
	if err != nil || !truncated {
		t.Fatalf("expected truncated read, truncated=%v err=%v", truncated, err)
	}
	if !strings.HasPrefix(sliced, strings.Repeat("A", 50)) {
		t.Fatalf("missing head bytes in %q", sliced)
	}
	if !strings.HasSuffix(sliced, strings.Repeat("Z", 50)) {
		t.Fatalf("missing tail bytes in %q", sliced)
	}
	if !strings.Contains(sliced, path) {
		t.Fatalf("expected truncation marker to name %s", path)
	}
}
