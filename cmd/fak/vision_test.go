package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model/visionpin"
)

// fak-test:runtime fast est=100ms lane=default
func TestVisionPinReportsRealFixtureReceipt(t *testing.T) {
	manifest := filepath.Join("..", "..", "internal", "model", "visionpin", "testdata", "vision-pin-v1", "manifest.json")
	var stdout, stderr bytes.Buffer
	code := runVision(&stdout, &stderr, []string{"pin", "--manifest", manifest, "--json"})
	if code != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	var receipt visionpin.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &receipt); err != nil {
		t.Fatalf("decode receipt: %v\n%s", err, stdout.String())
	}
	if !receipt.Match || !strings.HasSuffix(receipt.Schema, ".v1") || len(receipt.PinSHA256) != 64 || receipt.EvalSetID == "" { //boundarylint:ignore CHANGE_DETECTOR_TEST sha256 hex pin width is an algorithm invariant
		t.Fatalf("receipt = %+v", receipt)
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVisionPinInvalidManifestReturnsTypedFailure(t *testing.T) {
	manifest := filepath.Join(t.TempDir(), "manifest.json")
	if err := os.WriteFile(manifest, []byte(`{}`), 0o600); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	code := runVision(&stdout, &stderr, []string{"pin", "--manifest", manifest, "--json"})
	if code != 1 {
		t.Fatalf("code=%d stdout=%s stderr=%s", code, stdout.String(), stderr.String())
	}
	var receipt visionpin.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &receipt); err != nil {
		t.Fatalf("decode refusal: %v\n%s", err, stdout.String())
	}
	if receipt.Match || receipt.PinSHA256 != "" || receipt.Reason == "" || !strings.HasSuffix(receipt.Schema, ".v1") {
		t.Fatalf("failure receipt = %+v", receipt)
	}
	if !strings.Contains(stderr.String(), "fak vision pin:") {
		t.Fatalf("stderr = %q", stderr.String())
	}
}

// fak-test:runtime fast est=100ms lane=default
func TestVisionPinUsage(t *testing.T) {
	for _, argv := range [][]string{nil, {"pin"}, {"unknown"}} {
		var stdout, stderr bytes.Buffer
		if code := runVision(&stdout, &stderr, argv); code != 2 || stdout.Len() != 0 || !strings.Contains(stderr.String(), "usage: fak vision pin") {
			t.Fatalf("argv=%v code=%d stdout=%q stderr=%q", argv, code, stdout.String(), stderr.String())
		}
	}
}
