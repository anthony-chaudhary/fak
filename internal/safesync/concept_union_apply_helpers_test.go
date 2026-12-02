package safesync

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func readApplyReceiptForTest(t *testing.T, dir string) conceptApplyReceipt {
	t.Helper()
	b, err := os.ReadFile(filepath.Join(dir, conceptApplyReceiptFile))
	if err != nil {
		t.Fatalf("read receipt: %v", err)
	}
	var rec conceptApplyReceipt
	if err := json.Unmarshal(b, &rec); err != nil {
		t.Fatalf("decode receipt: %v", err)
	}
	return rec
}

func entryApplied(rec conceptApplyReceipt, path string) bool {
	for _, e := range rec.Entries {
		if e.Path == path {
			return e.Applied
		}
	}
	return false
}

func requireFile(t *testing.T, repo, rel, want string) {
	t.Helper()
	got, err := os.ReadFile(filepath.Join(repo, filepath.FromSlash(rel)))
	if err != nil {
		t.Fatalf("read %s: %v", rel, err)
	}
	if string(got) != want {
		t.Fatalf("%s = %q, want %q", rel, got, want)
	}
}
