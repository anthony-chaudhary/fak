package policy

import (
	"strings"
	"testing"
)

func TestSanitizeRepairHintBlocksGrantLeaks(t *testing.T) {
	grants := []string{"search_kb", "read_file", "mcp__docs_"}

	clean, leaked := SanitizeRepairHint("remove the protected path argument", grants)
	if leaked || clean != "remove the protected path argument" {
		t.Fatalf("expected clean hint unchanged, got clean=%q leaked=%v", clean, leaked)
	}

	redacted, leaked := SanitizeRepairHint("use search_kb instead of write_file", grants)
	if !leaked {
		t.Fatal("expected leak detection when hint names granted tool")
	}
	if strings.Contains(strings.ToLower(redacted), "search_kb") {
		t.Fatalf("expected grant to be scrubbed, got %q", redacted)
	}
	if redacted != DefaultSafeRepairHint {
		t.Fatalf("expected DefaultSafeRepairHint, got %q", redacted)
	}
}
