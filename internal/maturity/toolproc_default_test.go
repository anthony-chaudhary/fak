package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestToolprocRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["toolproc"]
	if !ok {
		t.Fatal("missing runtime proof for lane toolproc")
	}
	if !proof.DefaultOn {
		t.Fatalf("toolproc runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatalf("toolproc runtime proof DefaultReason is empty")
	}
}
