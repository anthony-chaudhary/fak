package slopscore

import (
	"strings"
	"testing"
)

func TestSlopScoreCleanCorpusAndRatchet(t *testing.T) {
	prod := map[string]string{
		"pkg/a.go": "package pkg\n\nfunc Exported() int { return helper() }\nfunc helper() int { return 42 }\n",
	}
	tests := map[string]string{
		"pkg/a_test.go": "package pkg\n\nimport \"testing\"\n\nfunc TestExported(t *testing.T) {\n\tif Exported() != 42 {\n\t\tt.Fatal(\"bad\")\n\t}\n}\n",
	}
	rep := ScoreFiles("clean", prod, tests)
	if !rep.OK || rep.Corpus.SlopDebt != 0 {
		t.Fatalf("expected clean corpus, got %+v", rep)
	}
	if err := rep.CheckRatchet(0); err != nil {
		t.Fatalf("CheckRatchet(0) failed on clean corpus: %v", err)
	}
}

func TestSlopScoreDetectsVacuousTestAndDeadCodeAndTripsRatchet(t *testing.T) {
	prod := map[string]string{
		"pkg/a.go": "package pkg\n\nfunc Exported() int { return 1 }\nfunc unusedHelper() int { return 2 }\n",
	}
	tests := map[string]string{
		"pkg/a_test.go": "package pkg\n\nimport \"testing\"\n\nfunc TestVacuous(t *testing.T) {\n\t_ = Exported()\n}\n",
	}
	rep := ScoreFiles("dirty", prod, tests)
	if rep.OK || rep.Corpus.SlopDebt != 2 {
		t.Fatalf("expected SlopDebt=2, got %+v", rep)
	}
	if rep.Corpus.DebtByKPI["vacuous_tests"] != 1 {
		t.Fatalf("vacuous_tests debt = %d, want 1", rep.Corpus.DebtByKPI["vacuous_tests"])
	}
	if rep.Corpus.DebtByKPI["dead_code"] != 1 {
		t.Fatalf("dead_code debt = %d, want 1", rep.Corpus.DebtByKPI["dead_code"])
	}
	if err := rep.CheckRatchet(0); err == nil || !strings.Contains(err.Error(), "slop_debt=2") {
		t.Fatalf("expected CheckRatchet(0) to fail with slop_debt=2, got %v", err)
	}
}
