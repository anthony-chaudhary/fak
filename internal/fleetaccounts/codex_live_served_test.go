package fleetaccounts

import (
	"os"
	"path/filepath"
	"testing"

	configaccounts "github.com/anthony-chaudhary/fak/internal/accounts"
)

// TestCodexOfferUsesModelServedListOverDefault pins the #14506 offer-time seam: when the
// credential's live app-server model/list omits CodexDefaultModel, the switcher offers the
// first live served slug instead of the stale default; when the live list includes it, the
// default is kept. The stale models_cache.json is not consulted when a live answer exists.
func TestCodexOfferUsesModelServedListOverDefault(t *testing.T) {
	prev := CodexModelServedList
	t.Cleanup(func() { CodexModelServedList = prev })

	home := t.TempDir()
	codexDir := filepath.Join(home, ".codex")
	if err := os.MkdirAll(codexDir, 0o755); err != nil {
		t.Fatal(err)
	}
	auth := `{"auth_mode":"chatgpt","tokens":{"access_token":"t","account_id":"acct-live"}}`
	if err := os.WriteFile(filepath.Join(codexDir, "auth.json"), []byte(auth), 0o600); err != nil {
		t.Fatal(err)
	}
	// A stale cache that still advertises the default must not win over a live answer.
	stale := `{"models":[{"slug":"` + configaccounts.CodexDefaultModel + `"}]}`
	if err := os.WriteFile(filepath.Join(codexDir, "models_cache.json"), []byte(stale), 0o600); err != nil {
		t.Fatal(err)
	}

	var probedDir string
	CodexModelServedList = func(dir string) ([]string, error) {
		probedDir = dir
		return []string{"gpt-6.1-sol"}, nil
	}
	rows := AnnotatedRoster(home, filepath.Join(home, "config"), DefaultPolicy(), Registry{})
	ready := find(rows, ".codex")
	if ready == nil {
		t.Fatalf("Codex home absent from roster: %+v", rows)
	}
	if probedDir == "" {
		t.Fatal("offer-time check never consulted the live served-model probe")
	}
	if got := derefStr(ready.Model); got != "gpt-6.1-sol" {
		t.Fatalf("offered model = %q, want live served slug gpt-6.1-sol (default %q is not served)",
			got, configaccounts.CodexDefaultModel)
	}

	CodexModelServedList = func(dir string) ([]string, error) {
		return []string{configaccounts.CodexDefaultModel, "gpt-6.1-sol"}, nil
	}
	rows = AnnotatedRoster(home, filepath.Join(home, "config"), DefaultPolicy(), Registry{})
	ready = find(rows, ".codex")
	if ready == nil || derefStr(ready.Model) != configaccounts.CodexDefaultModel {
		t.Fatalf("when the live list serves the default, offered model = %v, want %q",
			derefStr(ready.Model), configaccounts.CodexDefaultModel)
	}

	CodexModelServedList = func(dir string) ([]string, error) { return nil, os.ErrNotExist }
	rows = AnnotatedRoster(home, filepath.Join(home, "config"), DefaultPolicy(), Registry{})
	ready = find(rows, ".codex")
	if ready == nil || derefStr(ready.Model) != configaccounts.CodexDefaultModel {
		t.Fatalf("with no live answer and a cache serving the default, offered model = %v, want %q",
			derefStr(ready.Model), configaccounts.CodexDefaultModel)
	}
}
