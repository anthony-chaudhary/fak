package main

import (
	"bytes"
	"strings"
	"testing"
)

// Regression (#14090 reviewer nit): a stray --concept-* flag without --concept-union
// must refuse with usage before any execute work, not silently do nothing.
func TestRunSyncExecuteRefusesStrayConceptFlags(t *testing.T) {
	clone := syncCLIFixture(t)
	for _, args := range [][]string{
		{"execute", "--concept-base-ref", "main", "--repo", clone, "--json"},
		{"execute", "--concept-path", "source:docs/x.md", "--repo", clone, "--json"},
		{"execute", "--concept-union=false", "--concept-ours-ref", "main", "--repo", clone, "--json"},
	} {
		var out, errb bytes.Buffer
		code := runSync(&out, &errb, args)
		if code != syncExitUsage {
			t.Fatalf("args %v: exit = %d, want %d; stderr=%s", args, code, syncExitUsage, errb.String())
		}
		if !strings.Contains(errb.String(), "requires --concept-union") {
			t.Fatalf("args %v: stderr %q lacks refusal", args, errb.String())
		}
	}
}
