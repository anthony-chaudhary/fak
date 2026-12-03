package debtlane

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeExpandedSurfaceFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func isValidInterestBand(b InterestBand) bool {
	switch b {
	case InterestLow, InterestModerate, InterestHigh, InterestCritical:
		return true
	default:
		return false
	}
}

// TestExpandedSurfacesComputeInterestCarryingCostAndHealth verifies GH #14361:
// every expanded-surface lane built by discoverExpandedSurfaces (cmd/*, tools,
// skills, workflows, examples, docs, and source-bearing unsupported roots)
// routes through recomputeLane/CalculateInterest so:
//  1. Interest.Band is always one of low/moderate/high/critical (never ""),
//  2. active-debt lanes accrue Interest.Rate > 0 and CarryingCost > 0,
//  3. Render()'s Interest Bands line accounts for 100% of scanned units, and
//  4. high/critical interest health penalties in EvaluateLaneHealth fire on
//     expanded-surface lanes instead of being bypassed by Band=="".
func TestExpandedSurfacesComputeInterestCarryingCostAndHealth(t *testing.T) {
	tmp := t.TempDir()

	// Seed internal baseline package so both Go-package and expanded surfaces coexist.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, "internal", "coreleaf", "leaf.go"),
		"package coreleaf\n\n// Run executes leaf work.\nfunc Run() int { return 1 }\n")

	// 1. cmd/fak-stub: untested CLI with stub debt -> Integrated=true, HasTests=false,
	// ModularityDeficit=true. Under CriticalityEnabling (base 0.08 + untested 0.08 +
	// unbenchmarked 0.04 + unproven 0.03 + modularity 0.08 -> clamped 0.25),
	// Interest.Band must be InterestHigh, triggering EvaluateLaneHealth's -0.10
	// high-interest penalty AND escalating ModularityDeficit + InterestHigh to HealthCritical.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, "cmd", "fak-stub", "main.go"),
		"package main\n\n// TODO: wire real command\nfunc main() {}\n")

	// 2. cmd/fak-ready: tested + benchmarked clean CLI at target maturity -> gap=0, Band=low, Rate=0.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, "cmd", "fak-ready", "main.go"),
		"package main\n\nfunc runReady() int {\n\treturn 42\n}\n\nfunc main() {\n\t_ = runReady()\n}\n")
	writeExpandedSurfaceFile(t, filepath.Join(tmp, "cmd", "fak-ready", "main_test.go"),
		"package main\n\nimport \"testing\"\n\nfunc TestRunReady(t *testing.T) {\n\tif got := runReady(); got != 42 {\n\t\tt.Fatalf(\"got %d\", got)\n\t}\n}\n\nfunc BenchmarkRunReady(b *testing.B) {\n\tfor i := 0; i < b.N; i++ {\n\t\t_ = runReady()\n\t}\n}\n")

	// 3. tools/: untested tool with TODO stub -> active debt with non-zero interest & carrying cost.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, "tools", "helper", "helper.go"),
		"package helper\n\n// TODO: finish tool\nfunc Help() {}\n")

	// 4. skills/: .claude/skills/untested_skill with frontmatter (Integrated=true),
	// no verification (HasTests=false), and TODO (ModularityDeficit=true) ->
	// CriticalityStewardship rate = 0.05 + 0.08 + 0.08 -> clamped 0.20 (InterestHigh) -> HealthCritical.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, ".claude", "skills", "untested_skill", "SKILL.md"),
		"---\nname: untested_skill\ndescription: skill with stub debt\n---\n# Untested Skill\n\nTODO: add verification steps.\n")
	writeExpandedSurfaceFile(t, filepath.Join(tmp, ".agents", "skills", "agent_only", "SKILL.md"),
		"# Agent Skill\n\nMissing frontmatter and verification.\n")

	// 5. workflows/: missing timeout-minutes -> active debt.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, ".github", "workflows", "ci.yml"),
		"name: CI\non: [push]\njobs:\n  build:\n    runs-on: ubuntu-latest\n    steps:\n      - run: go test ./...\n")

	// 6. examples/: short stub example -> active debt.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, "examples", "demo", "main.go"),
		"package main\n\n// TODO: complete demo\nfunc main() {}\n")

	// 7. docs/: short placeholder stub doc -> active debt.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, "docs", "stub.md"),
		"# Stub Doc\nTODO: fill in architecture details.\n")

	// 8. Unsupported source-bearing root -> active debt.
	writeExpandedSurfaceFile(t, filepath.Join(tmp, "legacy_scripts", "run.py"),
		"def main():\n    return 1\n")

	report, err := Scan(Options{
		WorkspaceRoot:   tmp,
		ExpandedBreadth: true,
		TopN:            50,
	})
	if err != nil {
		t.Fatalf("Scan failed: %v", err)
	}

	byLane := make(map[string]DebtLane, len(report.Lanes))
	for _, l := range report.Lanes {
		byLane[l.Lane] = l
		if !isValidInterestBand(l.Interest.Band) {
			t.Errorf("lane %q (%s) has invalid/empty Interest.Band %q", l.Lane, l.UnitOfWork, l.Interest.Band)
		}
		if l.Repo != "fak" {
			t.Errorf("lane %q (%s) Repo = %q, want \"fak\"", l.Lane, l.UnitOfWork, l.Repo)
		}
		if l.MaturityGap > 0 {
			if l.Interest.Rate <= 0 {
				t.Errorf("active-debt lane %q (%s, gap=%.1f) has Interest.Rate=%.3f, want > 0",
					l.Lane, l.UnitOfWork, l.MaturityGap, l.Interest.Rate)
			}
			if l.DebtPrincipal > 0 && l.CarryingCost <= 0 {
				t.Errorf("active-debt lane %q (%s, principal=%.2f, rate=%.3f) has CarryingCost=%.2f, want > 0",
					l.Lane, l.UnitOfWork, l.DebtPrincipal, l.Interest.Rate, l.CarryingCost)
			}
			if l.TotalDebt <= l.DebtPrincipal {
				t.Errorf("active-debt lane %q (%s) TotalDebt=%.2f must exceed DebtPrincipal=%.2f",
					l.Lane, l.UnitOfWork, l.TotalDebt, l.DebtPrincipal)
			}
		} else {
			if l.Interest.Band != InterestLow || l.Interest.Rate != 0 {
				t.Errorf("zero-gap lane %q (%s) got band=%q rate=%.3f, want low/0",
					l.Lane, l.UnitOfWork, l.Interest.Band, l.Interest.Rate)
			}
		}
	}

	requiredExpanded := []string{
		"cmd_fak-stub",
		"cmd_fak-ready",
		"tools",
		"skill_untested_skill",
		"skill_agent_only",
		"workflows",
		"examples",
		"docs",
		"legacy_scripts",
	}
	for _, name := range requiredExpanded {
		if _, ok := byLane[name]; !ok {
			t.Fatalf("missing expected expanded-surface lane %q in discovered lanes: %v", name, laneNamesOf(report.Lanes))
		}
	}

	// Verify high-interest + modularity-deficit health escalation (EvaluateLaneHealth rule 2)
	// fires on expanded-surface cmd and skill lanes.
	for _, criticalExpanded := range []string{"cmd_fak-stub", "skill_untested_skill"} {
		got := byLane[criticalExpanded]
		if got.Interest.Band != InterestHigh {
			t.Errorf("%s Interest.Band = %q (rate %.3f), want %q", criticalExpanded, got.Interest.Band, got.Interest.Rate, InterestHigh)
		}
		if got.Health.Status != HealthCritical {
			t.Errorf("%s Health.Status = %q (score %.2f), want %q from ModularityDeficit + InterestHigh",
				criticalExpanded, got.Health.Status, got.Health.Score, HealthCritical)
		}
	}

	// Also verify rule 1 (InterestCritical -> critical_interest issue + HealthCritical) via recomputeLane
	// on an expanded-surface unit when bounds permit compounding >25% interest.
	critCmd := DebtLane{
		Lane:        "cmd_fak-core",
		UnitOfWork:  "cmd/fak-core",
		Criticality: CriticalityCore,
		Maturity:    1.0,
		Evidence: Evidence{
			HasCode:           true,
			Integrated:        true,
			HasTests:          false,
			ModularityDeficit: true,
		},
	}
	recomputeLane(&critCmd)
	if critCmd.Interest.Band != InterestCritical {
		t.Fatalf("expected InterestCritical on compounding cmd lane, got %q (rate %.3f)", critCmd.Interest.Band, critCmd.Interest.Rate)
	}
	if critCmd.Health.Status != HealthCritical {
		t.Fatalf("expected HealthCritical from rule 1, got %q", critCmd.Health.Status)
	}

	// Verify Render()'s Interest Bands line sums to 100% of scanned units (no empty-band omission).
	bandSum := report.InterestSummary.Bands[string(InterestLow)] +
		report.InterestSummary.Bands[string(InterestModerate)] +
		report.InterestSummary.Bands[string(InterestHigh)] +
		report.InterestSummary.Bands[string(InterestCritical)]
	if bandSum != len(report.Lanes) {
		t.Fatalf("InterestSummary named bands sum to %d, want %d (all scanned lanes); bands=%v",
			bandSum, len(report.Lanes), report.InterestSummary.Bands)
	}
	if _, hasEmptyBand := report.InterestSummary.Bands[""]; hasEmptyBand {
		t.Fatalf("InterestSummary.Bands must not contain empty-string band key: %v", report.InterestSummary.Bands)
	}

	rendered := Render(report)
	wantBandsLine := fmt.Sprintf(
		"Interest Bands:   low: %d · moderate: %d · high: %d · critical: %d",
		report.InterestSummary.Bands[string(InterestLow)],
		report.InterestSummary.Bands[string(InterestModerate)],
		report.InterestSummary.Bands[string(InterestHigh)],
		report.InterestSummary.Bands[string(InterestCritical)],
	)
	if !strings.Contains(rendered, wantBandsLine) {
		t.Fatalf("Render() missing expected Interest Bands line %q in:\n%s", wantBandsLine, rendered)
	}
}

// TestDualRepoExpandedSurfacesStampOwningRepo verifies that Scan with
// TargetRepo="both" and ExpandedBreadth=true discovers expanded surfaces across
// both repositories and stamps each lane with its actual owning repository
// ("fak" or "fak-private"), never stamping repo="both".
func TestDualRepoExpandedSurfacesStampOwningRepo(t *testing.T) {
	baseDir := t.TempDir()
	fakDir := filepath.Join(baseDir, "fak")
	privDir := filepath.Join(baseDir, "fak-private")

	// Public fak surfaces
	writeExpandedSurfaceFile(t, filepath.Join(fakDir, "dos.toml"),
		"repository = \"fak\"\n[lanes.trees]\nfakleaf = [\"internal/fakleaf/**\"]\n")
	writeExpandedSurfaceFile(t, filepath.Join(fakDir, "internal", "fakleaf", "leaf.go"),
		"package fakleaf\n\n// F runs public logic.\nfunc F() int { return 1 }\n")
	writeExpandedSurfaceFile(t, filepath.Join(fakDir, "cmd", "fak-pub", "main.go"),
		"package main\n\nfunc main() {}\n")
	writeExpandedSurfaceFile(t, filepath.Join(fakDir, ".claude", "skills", "pub-skill", "SKILL.md"),
		"---\nname: pub-skill\ndescription: public skill\n---\n# Pub Skill\n\n## Verification\ngo test ./...\n")
	writeExpandedSurfaceFile(t, filepath.Join(fakDir, "tools", "pubtool", "tool.go"),
		"package pubtool\n\n// Tool runs public tool.\nfunc Tool() {}\n")
	writeExpandedSurfaceFile(t, filepath.Join(fakDir, "docs", "pub.md"),
		"# Public Docs\n\nSubstantive public documentation body.\n")
	writeExpandedSurfaceFile(t, filepath.Join(fakDir, "examples", "pubex", "main.go"),
		"package main\n\nfunc main() {}\n")
	writeExpandedSurfaceFile(t, filepath.Join(fakDir, "pub_extra", "extra.go"),
		"package pubextra\n")

	// Private fak-private surfaces
	writeExpandedSurfaceFile(t, filepath.Join(privDir, "dos.toml"),
		"repository = \"fak-private\"\n[paths]\n\"privleaf\" = \"platform/privleaf/**\"\n")
	writeExpandedSurfaceFile(t, filepath.Join(privDir, "platform", "privleaf", "leaf.go"),
		"package privleaf\n\n// P runs private logic.\nfunc P() int { return 2 }\n")
	writeExpandedSurfaceFile(t, filepath.Join(privDir, "cmd", "fak-priv", "main.go"),
		"package main\n\nfunc main() {}\n")
	writeExpandedSurfaceFile(t, filepath.Join(privDir, ".claude", "skills", "priv-skill", "SKILL.md"),
		"---\nname: priv-skill\ndescription: private skill\n---\n# Priv Skill\n\n## Verification\ngo test ./...\n")
	writeExpandedSurfaceFile(t, filepath.Join(privDir, "tools", "privtool", "tool.go"),
		"package privtool\n\n// Tool runs private tool.\nfunc Tool() {}\n")
	writeExpandedSurfaceFile(t, filepath.Join(privDir, "docs", "priv.md"),
		"# Private Docs\n\nSubstantive private documentation body.\n")
	writeExpandedSurfaceFile(t, filepath.Join(privDir, "priv_extra", "extra.go"),
		"package privextra\n")

	for _, startRoot := range []string{fakDir, privDir} {
		report, err := Scan(Options{
			WorkspaceRoot:   startRoot,
			TargetRepo:      "both",
			ExpandedBreadth: true,
			TopN:            50,
		})
		if err != nil {
			t.Fatalf("Scan(startRoot=%s, both) failed: %v", startRoot, err)
		}

		type repoKey struct {
			repo string
			lane string
		}
		got := make(map[repoKey]DebtLane, len(report.Lanes))
		for _, l := range report.Lanes {
			if l.Repo != "fak" && l.Repo != "fak-private" {
				t.Fatalf("lane %q (%s) stamped invalid Repo=%q (must be owning repo \"fak\" or \"fak-private\", never \"both\")",
					l.Lane, l.UnitOfWork, l.Repo)
			}
			if !isValidInterestBand(l.Interest.Band) {
				t.Errorf("lane %q (%s, repo=%s) has invalid Interest.Band=%q",
					l.Lane, l.UnitOfWork, l.Repo, l.Interest.Band)
			}
			got[repoKey{repo: l.Repo, lane: l.Lane}] = l
		}

		wantOwned := []repoKey{
			{repo: "fak", lane: "fakleaf"},
			{repo: "fak", lane: "cmd_fak-pub"},
			{repo: "fak", lane: "skill_pub-skill"},
			{repo: "fak", lane: "tools"},
			{repo: "fak", lane: "docs"},
			{repo: "fak", lane: "examples"},
			{repo: "fak", lane: "pub_extra"},
			{repo: "fak-private", lane: "privleaf"},
			{repo: "fak-private", lane: "cmd_fak-priv"},
			{repo: "fak-private", lane: "skill_priv-skill"},
			{repo: "fak-private", lane: "tools"},
			{repo: "fak-private", lane: "docs"},
			{repo: "fak-private", lane: "priv_extra"},
		}
		for _, wk := range wantOwned {
			if _, ok := got[wk]; !ok {
				t.Errorf("startRoot=%s: missing expected repo-owned lane %+v", filepath.Base(startRoot), wk)
			}
		}

		// Ensure fak-only lanes are not stamped fak-private and vice versa.
		if _, wrong := got[repoKey{repo: "fak-private", lane: "cmd_fak-pub"}]; wrong {
			t.Errorf("cmd_fak-pub wrongly attributed to fak-private")
		}
		if _, wrong := got[repoKey{repo: "fak", lane: "cmd_fak-priv"}]; wrong {
			t.Errorf("cmd_fak-priv wrongly attributed to fak")
		}

		// Verify no bogus unreadable-file findings from resolving fak-private paths under fakDir.
		if report.Coverage != nil {
			for _, f := range report.Coverage.Findings {
				if f.Dimension == string(DimCoverageDebt) && strings.Contains(f.Message, "unreadable file") {
					t.Errorf("unexpected unreadable-file finding in dual-repo scan: %+v", f)
				}
			}
		}
	}
}
