package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestToolcatalogRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["toolcatalog"]
	if !ok {
		t.Fatal("missing runtime proof for lane toolcatalog")
	}
	if !proof.DefaultOn {
		t.Fatalf("toolcatalog runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatalf("toolcatalog runtime proof DefaultReason is empty")
	}
}
