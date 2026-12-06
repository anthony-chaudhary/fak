package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestTerminalbenchRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["terminalbench"]
	if !ok {
		t.Fatal("missing runtime proof for lane terminalbench")
	}
	if !proof.DefaultOn {
		t.Fatalf("terminalbench runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatalf("terminalbench runtime proof DefaultReason is empty")
	}
}
