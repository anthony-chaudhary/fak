package mcpfootprint

import (
	"encoding/json"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestSimHash256KeyedDeterministicAndHamming(t *testing.T) {
	key1 := []byte("secret-key-1")
	key2 := []byte("secret-key-2")

	toolA := agent.ToolDef{
		Type: "function",
		Function: agent.ToolDefFunction{
			Name:        "search_kb",
			Description: "search the internal knowledge base for articles",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}}}`),
		},
	}
	toolANear := agent.ToolDef{
		Type: "function",
		Function: agent.ToolDefFunction{
			Name:        "search_kb",
			Description: "search the internal knowledge base for documents",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"query":{"type":"string"}}}`),
		},
	}
	toolB := agent.ToolDef{
		Type: "function",
		Function: agent.ToolDefFunction{
			Name:        "delete_cluster",
			Description: "permanently destroy kubernetes cluster nodes",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"force":{"type":"boolean"}}}`),
		},
	}

	hA1 := ToolShapeSimHash(key1, toolA)
	hA1Repeat := ToolShapeSimHash(key1, toolA)
	if hA1 != hA1Repeat {
		t.Fatal("expected deterministic SimHash256 for identical inputs")
	}
	if dist := HammingDistance(hA1, hA1Repeat); dist != 0 {
		t.Fatalf("expected 0 Hamming distance for identical hashes, got %d", dist)
	}
	if sim := SimilarityPermille(hA1, hA1Repeat); sim != 1000 {
		t.Fatalf("expected 1000 permille similarity for identical hashes, got %d", sim)
	}

	hA2 := ToolShapeSimHash(key2, toolA)
	if hA1 == hA2 {
		t.Fatal("expected different HMAC keys to produce different SimHash256")
	}

	hANear := ToolShapeSimHash(key1, toolANear)
	hB := ToolShapeSimHash(key1, toolB)
	if dNear, dFar := HammingDistance(hA1, hANear), HammingDistance(hA1, hB); dNear >= dFar {
		t.Fatalf("expected near tool shape distance (%d) < unrelated tool shape distance (%d)", dNear, dFar)
	}

	setHash := ToolSetSimHash(key1, []agent.ToolDef{toolA, toolB})
	if setHash == (SimHash256{}) {
		t.Fatal("expected non-zero ToolSetSimHash")
	}
}
