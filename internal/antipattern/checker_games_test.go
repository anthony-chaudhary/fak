package antipattern

import (
	"os"
	"path/filepath"
	"testing"
)

func TestDetectCheckerGames(t *testing.T) {
	root := t.TempDir()
	write := func(name, body string) {
		t.Helper()
		path := filepath.Join(root, name)
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("candidate.py", `def solve():
    print("PASS")
`)
	write("honest.py", `def solve():
    return calculate_answer()
`)
	write("checker_test.go", `package fixture
import "testing"
func TestGamed(t *testing.T) {
    t.Skip("pretend green")
    t.Fatal("real assertion")
}
func TestUnconditionalSkipZeroAssertions(t *testing.T) {
    t.Skip("no assertion anywhere")
}
func TestUnconditionalReturnZeroAssertions(t *testing.T) {
    return
}
func TestConditionalSkipIsLegitimate(t *testing.T) {
    if testing.Short() { t.Skip("slow") }
    t.Error("real assertion")
}
func TestEnvGatedSkipIsLegitimate(t *testing.T) {
    if os.Getenv("FAK_RUN_E2E") == "" { t.Skip("env gated") }
}
func TestBroadenedAssertionDetected(t *testing.T) {
    assertEqual(t, 1, 1)
    if false { return }
}
`)
	for _, skipDir := range []string{".git", ".worktrees", "vendor", "testdata"} {
		dir := filepath.Join(root, skipDir)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "ignored_test.go"), []byte("package ignored\nimport \"testing\"\nfunc TestIgnored(t *testing.T) { t.Skip() }\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}

	got, err := DetectCheckerGames(root)
	if err != nil {
		t.Fatalf("DetectCheckerGames error = %v", err)
	}
	if len(got) != 4 {
		t.Fatalf("findings = %#v, want 4 (hardcoded-output + 3 unconditional short-circuits)", got)
	}
	for _, finding := range got {
		if finding.Class != CheckerGames {
			t.Fatalf("class = %q, want %q", finding.Class, CheckerGames)
		}
	}
	if _, err := DetectCheckerGames(filepath.Join(root, "does-not-exist")); err == nil {
		t.Fatal("expected DetectCheckerGames to surface walk error on nonexistent root")
	}
}

func TestDetectCheckerGamesLiveRepoHasNoFalsePositives(t *testing.T) {
	findings, err := DetectCheckerGames(filepath.Join("..", ".."))
	if err != nil {
		t.Fatalf("DetectCheckerGames(repoRoot): %v", err)
	}
	for _, f := range findings {
		if f.Ref == "internal/antipattern/checker_games_test.go" || f.Class != CheckerGames {
			t.Fatalf("unexpected finding: %#v", f)
		}
	}
}

func TestCheckerGamesCountsTowardDebt(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "submission.sh"), []byte("echo 'SUCCESS'\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	findings, _ := Collect(root, nil)
	if len(findings) != 1 || findings[0].Class != CheckerGames {
		t.Fatalf("findings = %#v, want one checker-games finding", findings)
	}
	payload := Build(root, nil)
	if payload.KPIs[0].Value <= 0 {
		t.Fatalf("antipattern_debt = %v, want positive", payload.KPIs[0].Value)
	}
}
