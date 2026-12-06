package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestZaitaskRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["zaitask"]
	if !ok {
		t.Fatal("missing runtime proof for lane zaitask")
	}
	if !proof.DefaultOn {
		t.Fatalf("zaitask runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatalf("zaitask runtime proof DefaultReason is empty")
	}
}
