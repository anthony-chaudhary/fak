package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/sotamatrix"
)

func TestRunSotaSeams(t *testing.T) {
	var out, errBuf bytes.Buffer
	if code := runSota(&out, &errBuf, []string{"seams"}); code != 0 {
		t.Fatalf("runSota(seams) = %d, stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "G-INF-01") || !strings.Contains(out.String(), "G-INF-17") {
		t.Fatalf("runSota(seams) missing G-INF-01/17:\n%s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := runSota(&out, &errBuf, []string{"seams", "--json"}); code != 0 {
		t.Fatalf("runSota(seams --json) = %d, stderr=%s", code, errBuf.String())
	}
	var all []sotamatrix.GeneralizedSeam
	if err := json.Unmarshal(out.Bytes(), &all); err != nil {
		t.Fatalf("unmarshal seams json: %v\n%s", err, out.String())
	}
	if want := len(sotamatrix.Seams()); len(all) != want {
		t.Fatalf("len(all) = %d, want every registered seam (%d)", len(all), want)
	}

	out.Reset()
	errBuf.Reset()
	if code := runSota(&out, &errBuf, []string{"seams", "G-INF-01"}); code != 0 {
		t.Fatalf("runSota(seams G-INF-01) = %d, stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "CascadeModelSpec") {
		t.Fatalf("expected CascadeModelSpec in G-INF-01 output:\n%s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := runSota(&out, &errBuf, []string{"seams", "cuda", "ptx", "hot", "reload", "--json"}); code != 0 {
		t.Fatalf("runSota(seams cuda ptx hot reload --json) = %d, stderr=%s", code, errBuf.String())
	}
	var hot []sotamatrix.GeneralizedSeam
	if err := json.Unmarshal(out.Bytes(), &hot); err != nil {
		t.Fatalf("unmarshal hot reload json: %v", err)
	}
	if len(hot) == 0 || hot[0].ID != "G-INF-17" {
		t.Fatalf("expected G-INF-17 first for cuda ptx hot reload, got %+v", hot)
	}

	out.Reset()
	errBuf.Reset()
	if code := runSota(&out, &errBuf, []string{"seams", "internal/compute/cascade_attention.go"}); code != 0 {
		t.Fatalf("runSota(seams path) = %d, stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "G-INF-01") {
		t.Fatalf("expected G-INF-01 for cascade_attention.go:\n%s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := runSota(&out, &errBuf, []string{"internal/ggufload/kv_dtype.go"}); code != 0 {
		t.Fatalf("runSota(kv_dtype.go) = %d, stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "G-INF-06") || !strings.Contains(out.String(), "KVDTypeDescriptor") {
		t.Fatalf("expected G-INF-06 for kv_dtype.go:\n%s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := runSota(&out, &errBuf, []string{"seams", "zzzz-nonexistent-seam"}); code != 1 {
		t.Fatalf("runSota(seams unknown) = %d, want 1", code)
	}
}
