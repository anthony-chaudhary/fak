package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestStopfailureRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["stopfailure"]
	if !ok {
		t.Fatal("missing runtime proof for lane stopfailure")
	}
	if !proof.DefaultOn {
		t.Fatalf("stopfailure runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatalf("stopfailure runtime proof DefaultReason is empty")
	}
}
