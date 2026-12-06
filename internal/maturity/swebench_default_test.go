package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestSwebenchRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["swebench"]
	if !ok {
		t.Fatal("missing runtime proof for lane swebench")
	}
	if proof.Command != "fak swebench describe" {
		t.Fatalf("swebench runtime proof Command = %q, want %q", proof.Command, "fak swebench describe")
	}
	if !proof.DefaultOn {
		t.Fatal("swebench runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatal("swebench runtime proof DefaultReason is empty")
	}
}
