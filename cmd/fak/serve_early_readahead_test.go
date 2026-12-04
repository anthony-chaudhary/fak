package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestStartServeEarlyReadaheadSafe(t *testing.T) {
	stopEmpty := startServeEarlyReadahead("")
	stopEmpty()

	p := filepath.Join(t.TempDir(), "dummy.gguf")
	if err := os.WriteFile(p, make([]byte, 4096), 0o600); err != nil {
		t.Fatal(err)
	}
	stop := startServeEarlyReadahead(p)
	stop()
	stop()

	t.Setenv("FAK_SERVE_EARLY_READAHEAD", "0")
	stopOff := startServeEarlyReadahead(p)
	stopOff()
}
