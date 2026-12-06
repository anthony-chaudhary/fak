package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestSessionRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["session"]
	if !ok {
		t.Fatal("missing runtime proof for lane session")
	}
	if !proof.DefaultOn {
		t.Fatalf("session runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatalf("session runtime proof DefaultReason is empty")
	}
}
