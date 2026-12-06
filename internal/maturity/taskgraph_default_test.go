package maturity

import (
	"path/filepath"
	"strings"
	"testing"
)

func TestTaskgraphRuntimeProofDeclaresDefaultOn(t *testing.T) {
	root := filepath.Join("..", "..")
	proofs, err := loadRuntimeProofs(root)
	if err != nil {
		t.Fatalf("loadRuntimeProofs: %v", err)
	}
	proof, ok := proofs["taskgraph"]
	if !ok {
		t.Fatal("missing runtime proof for lane taskgraph")
	}
	if proof.Command != "fak tasks sample --json" {
		t.Fatalf("taskgraph runtime proof Command = %q, want %q", proof.Command, "fak tasks sample --json")
	}
	if !proof.DefaultOn {
		t.Fatal("taskgraph runtime proof DefaultOn = false, want true")
	}
	if strings.TrimSpace(proof.DefaultReason) == "" {
		t.Fatal("taskgraph runtime proof DefaultReason is empty")
	}
}
