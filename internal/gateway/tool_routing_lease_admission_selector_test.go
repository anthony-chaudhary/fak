package gateway

import (
	"encoding/json"
	"testing"
)

// fak-test:runtime fast est=1s
func TestAdjudicateHasWriteLikeArgsSelectorKeysAreNotWriteEvidence(t *testing.T) {
	for _, key := range []string{"mode", "permissions"} {
		raw, _ := json.Marshal(map[string]any{key: "shared"})
		_, _, mutating, known := adjudicateRawWriteTargets("mcp__fak-mcp__dos_arbitrate", string(raw), true)
		if mutating || !known {
			t.Errorf("selector key %q: mutating=%t known=%t, want read-classified", key, mutating, known)
		}
	}
	for _, key := range []string{"content", "data", "text", "patch"} {
		raw, _ := json.Marshal(map[string]any{key: "payload"})
		_, _, mutating, known := adjudicateRawWriteTargets("mcp__fak-mcp__dos_arbitrate", string(raw), true)
		if !mutating || known {
			t.Errorf("content key %q: mutating=%t known=%t, want unknown-footprint mutation", key, mutating, known)
		}
	}
}
