package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestModelImatrixCLI(t *testing.T) {
	dir := t.TempDir()
	inPath := filepath.Join(dir, "act.json")
	outPath := filepath.Join(dir, "im.dat")
	if err := os.WriteFile(inPath, []byte(`{"activations":{"blk.0.attn_q.weight":[[1,2,3,4]]}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	if code := runModelImatrix(&out, &errBuf, []string{"--input", inPath, "--output", outPath}); code != 0 {
		t.Fatalf("runModelImatrix failed (%d): %s", code, errBuf.String())
	}
	out.Reset()
	if code := runModelImatrix(&out, &errBuf, []string{"--inspect", outPath}); code != 0 {
		t.Fatalf("inspect failed (%d): %s", code, errBuf.String())
	}
	var res map[string]any
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if res["entries"] != float64(1) {
		t.Fatalf("unexpected entries: %v", res)
	}
}
