package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestMaturityRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["maturity"]
	if !ok {
		t.Fatal("missing runtime proof for lane maturity")
	}
	if !proof.DefaultOn {
		t.Fatalf("maturity runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatalf("maturity runtime proof DefaultReason is empty")
	}
}
