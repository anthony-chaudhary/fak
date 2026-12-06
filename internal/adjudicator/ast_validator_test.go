package adjudicator

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestValidateSyntaxGoAndJSON(t *testing.T) {
	if err := ValidateSyntax("pkg/ok.go", []byte("package ok\n\nfunc Add(a, b int) int { return a + b }\n")); err != nil {
		t.Fatalf("valid Go rejected: %v", err)
	}
	if err := ValidateSyntax("cfg/ok.json", []byte(`{"enabled":true,"items":[1,2,3]}`)); err != nil {
		t.Fatalf("valid JSON rejected: %v", err)
	}
	if err := ValidateSyntax("README.md", []byte("{{unparsed markdown")); err != nil {
		t.Fatalf("untracked extension must defer cleanly, got %v", err)
	}

	errGo := ValidateSyntax("pkg/broken.go", []byte("package broken\n\nfunc Broken( {\n}\n"))
	if errGo == nil {
		t.Fatal("expected syntax error for malformed Go source")
	}
	var synGo *SyntaxValidationError
	if !errors.As(errGo, &synGo) {
		t.Fatalf("expected *SyntaxValidationError, got %T", errGo)
	}
	if synGo.Path != "pkg/broken.go" || synGo.Line != 3 || synGo.Col <= 0 {
		t.Fatalf("unexpected Go syntax location: %+v", synGo)
	}

	errJSON := ValidateSyntax("cfg/broken.json", []byte("{\n  \"alpha\": 1,\n  \"beta\": }\n"))
	if errJSON == nil {
		t.Fatal("expected syntax error for malformed JSON payload")
	}
	var synJSON *SyntaxValidationError
	if !errors.As(errJSON, &synJSON) {
		t.Fatalf("expected *SyntaxValidationError, got %T", errJSON)
	}
	if synJSON.Path != "cfg/broken.json" || synJSON.Line != 3 || synJSON.Col <= 0 {
		t.Fatalf("unexpected JSON syntax location: %+v", synJSON)
	}
}

func TestAdjudicatorProspectiveEditASTValidationBeforeDiskWrite(t *testing.T) {
	dir := t.TempDir()
	goPath := filepath.Join(dir, "handler.go")
	origGo := "package sample\n\nfunc Compute() int {\n\treturn 42\n}\n"
	if err := os.WriteFile(goPath, []byte(origGo), 0o644); err != nil {
		t.Fatal(err)
	}

	jsonPath := filepath.Join(dir, "config.json")
	origJSON := "{\n  \"mode\": \"safe\",\n  \"retries\": 3\n}\n"
	if err := os.WriteFile(jsonPath, []byte(origJSON), 0o644); err != nil {
		t.Fatal(err)
	}

	adj := New(Policy{
		Allow:      map[string]bool{"Edit": true, "edit_file": true, "Write": true},
		LintWrites: true,
	})
	ctx := context.Background()

	badEditArgs, err := json.Marshal(map[string]any{
		"file_path":  goPath,
		"old_string": "return 42",
		"new_string": "return (42",
	})
	if err != nil {
		t.Fatal(err)
	}
	vBadGo := adj.Adjudicate(ctx, inlineCall("Edit", string(badEditArgs)))
	if vBadGo.Kind != abi.VerdictDeny || vBadGo.Reason != abi.ReasonMalformed {
		t.Fatalf("broken prospective Go edit: got %v/%s, want Deny/MALFORMED", vBadGo.Kind, abi.ReasonName(vBadGo.Reason))
	}
	wpGo, ok := vBadGo.Payload.(abi.WitnessPayload)
	if !ok || !strings.Contains(wpGo.Claim, ":4:") || !strings.Contains(wpGo.Claim, "invalid Go syntax") {
		t.Fatalf("unexpected Go edit witness: %+v", vBadGo.Payload)
	}
	diskAfterDeny, err := os.ReadFile(goPath)
	if err != nil {
		t.Fatal(err)
	}
	if string(diskAfterDeny) != origGo {
		t.Fatal("denied edit unexpectedly mutated on-disk Go file")
	}

	goodEditArgs, err := json.Marshal(map[string]any{
		"file_path":  goPath,
		"old_string": "return 42",
		"new_string": "return 99",
	})
	if err != nil {
		t.Fatal(err)
	}
	vGoodGo := adj.Adjudicate(ctx, inlineCall("Edit", string(goodEditArgs)))
	if vGoodGo.Kind != abi.VerdictAllow {
		t.Fatalf("valid prospective Go edit: got %v/%s, want Allow", vGoodGo.Kind, abi.ReasonName(vGoodGo.Reason))
	}

	badJSONEditArgs, err := json.Marshal(map[string]any{
		"path":       jsonPath,
		"old_string": `"retries": 3`,
		"new_string": `"retries": `,
	})
	if err != nil {
		t.Fatal(err)
	}
	vBadJSON := adj.Adjudicate(ctx, inlineCall("edit_file", string(badJSONEditArgs)))
	if vBadJSON.Kind != abi.VerdictDeny || vBadJSON.Reason != abi.ReasonMalformed {
		t.Fatalf("broken prospective JSON edit: got %v/%s, want Deny/MALFORMED", vBadJSON.Kind, abi.ReasonName(vBadJSON.Reason))
	}
	wpJSON, ok := vBadJSON.Payload.(abi.WitnessPayload)
	if !ok || !strings.Contains(wpJSON.Claim, "invalid JSON syntax") {
		t.Fatalf("unexpected JSON edit witness: %+v", vBadJSON.Payload)
	}

	goodJSONEditArgs, err := json.Marshal(map[string]any{
		"path":       jsonPath,
		"old_string": `"retries": 3`,
		"new_string": `"retries": 5`,
	})
	if err != nil {
		t.Fatal(err)
	}
	vGoodJSON := adj.Adjudicate(ctx, inlineCall("edit_file", string(goodJSONEditArgs)))
	if vGoodJSON.Kind != abi.VerdictAllow {
		t.Fatalf("valid prospective JSON edit: got %v/%s, want Allow", vGoodJSON.Kind, abi.ReasonName(vGoodJSON.Reason))
	}
}
