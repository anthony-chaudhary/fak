package harnessartifact

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestArtifactAlgJSON(t *testing.T) {
	a := Artifact{ID: "sha256:" + strings.Repeat("a", 64), Alg: "ed25519"}
	raw, err := json.Marshal(a)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"alg":"ed25519"`) {
		t.Fatalf("missing alg in JSON: %s", raw)
	}
	var decoded Artifact
	if err := json.Unmarshal(raw, &decoded); err != nil {
		t.Fatal(err)
	}
	if decoded.Alg != "ed25519" {
		t.Fatalf("Alg = %q, want ed25519", decoded.Alg)
	}
	legacyRaw, err := json.Marshal(Artifact{ID: a.ID})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(legacyRaw), `"alg"`) {
		t.Fatalf("empty alg should be omitted: %s", legacyRaw)
	}
}
