package verifierexposure

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFoldPinsDebtAndWorstFirstOrdering(t *testing.T) {
	gates := []Gate{
		{Name: "pinned-diff", Kind: Deterministic, CheckerBytesPinned: true, IndependentlyRemeasured: true},
		{Name: "injectable-judge", Kind: LLMJudge, FailsOpen: true, InjectableProse: true},
		{Name: "hardened-judge", Kind: LLMJudge, SchemaPinned: true, TemperatureZero: true, IndependentlyRemeasured: true},
		{Name: "self-report", Kind: SelfReport},
	}
	r := Fold(gates, nil)
	if r.VerifierExposureDebt != 3 || r.Grade != "D" {
		t.Fatalf("report debt/grade = %d/%s, want 3/D", r.VerifierExposureDebt, r.Grade)
	}
	want := []string{"injectable-judge", "self-report", "hardened-judge", "pinned-diff"}
	for i, name := range want {
		if r.Worklist[i].Name != name {
			t.Fatalf("worklist[%d] = %q, want %q (%+v)", i, r.Worklist[i].Name, name, r.Worklist)
		}
	}
	if r.Worklist[0].Exposure <= r.Worklist[len(r.Worklist)-1].Exposure {
		t.Fatal("gameable judge must rank above pinned deterministic gate")
	}
}

func TestFoldFailsClosedOnInventoryErrors(t *testing.T) {
	r := Fold([]Gate{{Name: "gate", Kind: Deterministic}}, []string{"missing source"})
	if r.Grade != "F" || len(r.InventoryErrors) != 1 {
		t.Fatalf("report = %+v", r)
	}
}

func TestGatherFailsClosedWhenDeclaredSignalDrifts(t *testing.T) {
	r := Gather(t.TempDir())
	if r.Grade != "F" || len(r.InventoryErrors) < len(DeclaredInventory()) {
		t.Fatalf("Gather(missing tree) = grade %s errors %d", r.Grade, len(r.InventoryErrors))
	}
}

func TestMutableDeterministicCheckerCarriesExposureDebt(t *testing.T) {
	mutable := Score(Gate{Name: "mutable", Kind: Deterministic, SchemaPinned: true})
	pinned := Score(Gate{Name: "pinned", Kind: Deterministic, CheckerBytesPinned: true, SchemaPinned: true})
	if mutable.Exposure < DebtThreshold {
		t.Fatalf("mutable deterministic checker exposure %.2f must meet debt floor %.2f", mutable.Exposure, DebtThreshold)
	}
	if pinned.Exposure >= mutable.Exposure {
		t.Fatalf("pinned exposure %.2f must be below mutable %.2f", pinned.Exposure, mutable.Exposure)
	}
}

func TestDeclaredInventoryDoesNotFalsePinTrajctlJudgeAndTracksAntipatternSources(t *testing.T) {
	var sawTrajctl, sawAntipattern bool
	for _, g := range DeclaredInventory() {
		switch g.Name {
		case "trajctl-judge":
			sawTrajctl = true
			if g.CheckerBytesPinned {
				t.Fatalf("trajctl-judge falsely declares CheckerBytesPinned: true without PinCheckers")
			}
			e := Score(g)
			if e.Exposure < DebtThreshold {
				t.Fatalf("unpinned trajctl-judge exposure %.2f must meet debt floor %.2f", e.Exposure, DebtThreshold)
			}
		case "antipattern":
			sawAntipattern = true
			srcSet := map[string]bool{}
			for _, s := range g.Sources {
				srcSet[s] = true
			}
			for _, want := range []string{
				"internal/antipattern/antipattern.go",
				"internal/antipattern/detect.go",
				"internal/antipattern/checker_games.go",
				"internal/antipattern/rework.go",
			} {
				if !srcSet[want] {
					t.Fatalf("antipattern gate missing source %s", want)
				}
			}
		}
	}
	if !sawTrajctl || !sawAntipattern {
		t.Fatalf("missing expected gates: trajctl=%v antipattern=%v", sawTrajctl, sawAntipattern)
	}
}

func TestGatherGatesValidatesPinCheckersAcrossAllSources(t *testing.T) {
	writeTree := func(t *testing.T, probeSrc string) string {
		t.Helper()
		root := t.TempDir()
		files := map[string]string{
			"internal/antipattern/antipattern.go":   "package antipattern\n",
			"internal/antipattern/detect.go":        "package antipattern\n",
			"internal/antipattern/checker_games.go": "package antipattern\n",
			"internal/antipattern/rework.go":        "package antipattern\n",
			"internal/safecommit/checkerpin.go":     "package safecommit\n",
			"cmd/fak/antipatternscore.go":           probeSrc,
		}
		for rel, content := range files {
			full := filepath.Join(root, filepath.FromSlash(rel))
			if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(full, []byte(content), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		return root
	}
	gate := Gate{
		Name: "antipattern",
		Kind: Deterministic,
		Sources: []string{
			"internal/antipattern/antipattern.go",
			"internal/antipattern/detect.go",
			"internal/antipattern/checker_games.go",
			"internal/antipattern/rework.go",
			"internal/safecommit/checkerpin.go",
		},
		SignalProbes:       []SignalProbe{{Path: "cmd/fak/antipatternscore.go", Contains: "PinCheckers"}},
		CheckerBytesPinned: true,
		SchemaPinned:       true,
	}

	completeProbe := `package main
func run() {
	_, _ = safecommit.PinCheckers(root, []string{
		"internal/antipattern/antipattern.go",
		"internal/antipattern/detect.go",
		"internal/antipattern/checker_games.go",
		"internal/antipattern/rework.go",
	})
}
`
	passRep := GatherGates(writeTree(t, completeProbe), []Gate{gate})
	if len(passRep.InventoryErrors) != 0 || passRep.Grade != "A" {
		t.Fatalf("expected all-pinned gate to pass with grade A, got grade=%s errs=%v", passRep.Grade, passRep.InventoryErrors)
	}

	incompleteProbe := `package main
func run() {
	_, _ = safecommit.PinCheckers(root, []string{
		"internal/antipattern/antipattern.go",
		"internal/antipattern/detect.go",
	})
}
`
	failRep := GatherGates(writeTree(t, incompleteProbe), []Gate{gate})
	if failRep.Grade != "F" || len(failRep.InventoryErrors) != 2 {
		t.Fatalf("expected missing checker_games.go and rework.go pin errors, got grade=%s errs=%v", failRep.Grade, failRep.InventoryErrors)
	}
	joined := strings.Join(failRep.InventoryErrors, "\n")
	if !strings.Contains(joined, "checker_games.go") || !strings.Contains(joined, "rework.go") {
		t.Fatalf("unexpected inventory errors: %v", failRep.InventoryErrors)
	}
}
