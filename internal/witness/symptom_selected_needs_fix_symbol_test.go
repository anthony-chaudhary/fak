package witness

import (
	"context"
	"strings"
	"testing"
)

func TestStaticParentUnbuildableEmitsSelectedNeedsFixSymbol(t *testing.T) {
	stubGit := func(_ context.Context, _ string, args ...string) (string, int, error) {
		if len(args) >= 2 && args[0] == "show" && args[1] == "HEAD:pkg/a_test.go" {
			return "package pkg\nimport \"testing\"\nfunc TestNewHelper(t *testing.T) { _ = FixOnlyHelper() }\n", 0, nil
		}
		return "", 1, nil
	}
	selections := []symptomSelection{{Package: "./pkg", Tests: []string{"TestNewHelper"}}}
	predicted := map[string][]string{"pkg/a_test.go": {"FixOnlyHelper"}}
	detail, doomed := staticParentUnbuildable(context.Background(), stubGit, ".", "HEAD", selections, predicted)
	if !doomed {
		t.Fatal("expected staticParentUnbuildable to flag doomed selection")
	}
	for _, want := range []string{"SYMPTOM_SELECTED_NEEDS_FIX_SYMBOL", "FixOnlyHelper", "feat/fix", "sibling witness package"} {
		if !strings.Contains(detail, want) {
			t.Fatalf("detail missing %q: %s", want, detail)
		}
	}
}
