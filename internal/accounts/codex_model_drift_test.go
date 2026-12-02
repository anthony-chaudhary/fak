package accounts

import (
	"errors"
	"strings"
	"testing"
)

// TestCodexDefaultModelDriftIsTypedAgainstFixtureList holds CodexDefaultModel against fixture
// served lists (#14506): drift yields a typed CodexModelDriftError naming the served list, a
// served default passes, and an empty list is unverifiable rather than drifted.
func TestCodexDefaultModelDriftIsTypedAgainstFixtureList(t *testing.T) {
	err := VerifyCodexDefaultModel([]string{"gpt-6.1-sol"})
	var drift *CodexModelDriftError
	if !errors.As(err, &drift) {
		t.Fatalf("VerifyCodexDefaultModel(drifted list) = %v, want *CodexModelDriftError", err)
	}
	if drift.Model != CodexDefaultModel {
		t.Fatalf("drift.Model = %q, want %q", drift.Model, CodexDefaultModel)
	}
	if !strings.Contains(err.Error(), "gpt-6.1-sol") || !strings.Contains(err.Error(), "CODEX_MODEL_DRIFT") {
		t.Fatalf("drift error %q does not name the served list", err)
	}
	if err := VerifyCodexDefaultModel([]string{"gpt-6.1-sol", CodexDefaultModel}); err != nil {
		t.Fatalf("VerifyCodexDefaultModel(served default) = %v, want nil", err)
	}
	if err := VerifyCodexDefaultModel(nil); err != nil {
		t.Fatalf("VerifyCodexDefaultModel(empty list) = %v, want nil (unverifiable)", err)
	}
}
