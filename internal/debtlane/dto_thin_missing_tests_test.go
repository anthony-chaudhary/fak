package debtlane

import (
	"os"
	"path/filepath"
	"testing"
)

func writeEvidenceFixture(t *testing.T, pkgDir, file, src string) {
	t.Helper()
	if err := os.MkdirAll(pkgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, file), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
}

func hasIssue(h LaneHealth, want string) bool {
	for _, issue := range h.Issues {
		if issue == want {
			return true
		}
	}
	return false
}

// TestMissingTestsSkipsTypeOnlyAndThinWrapperLanes pins the missing_tests
// false-positive fix: a package with no executable functions (type-only DTO)
// and a cmd/ main() that only delegates to a platform package carry no
// testable logic of their own, so they must not be reported as missing tests.
// A package that does declare functions with no tests must still be flagged.
func TestMissingTestsSkipsTypeOnlyAndThinWrapperLanes(t *testing.T) {
	t.Run("type_only_dto_package_not_flagged", func(t *testing.T) {
		pkgDir := filepath.Join(t.TempDir(), "internal", "dtopkg")
		writeEvidenceFixture(t, pkgDir, "access.go", `package dtopkg

type Grant struct {
	Subject string `+"`json:\"subject\"`"+`
	Scope   string `+"`json:\"scope\"`"+`
}

type Policy struct {
	Grants []Grant `+"`json:\"grants\"`"+`
}

const DefaultScope = "read"
`)
		ev := inspectUnitEvidence(pkgDir, "dtopkg", nil, nil, nil, nil, nil)
		h := EvaluateLaneHealth(DebtLane{Lane: "dtopkg", Criticality: CriticalityCore, Evidence: ev})
		if hasIssue(h, "missing_tests") {
			t.Fatalf("type-only DTO package flagged missing_tests (issues=%v, test_status=%s)", h.Issues, h.TestStatus)
		}
		if h.TestStatus == "missing" {
			t.Fatalf("type-only DTO package reported test_status=missing")
		}
	})

	t.Run("thin_cmd_main_wrapper_not_flagged", func(t *testing.T) {
		pkgDir := filepath.Join(t.TempDir(), "cmd", "fak-thin")
		writeEvidenceFixture(t, pkgDir, "main.go", `package main

import (
	"os"

	"example.com/fak/platform/thinkit"
)

func main() {
	os.Exit(thinkit.Run(os.Args[1:]))
}
`)
		ev := inspectUnitEvidence(pkgDir, "fak-thin", nil, nil, nil, nil, nil)
		h := EvaluateLaneHealth(DebtLane{Lane: "fak-thin", Criticality: CriticalityEnabling, Evidence: ev})
		if hasIssue(h, "missing_tests") {
			t.Fatalf("thin cmd main wrapper flagged missing_tests (issues=%v, test_status=%s)", h.Issues, h.TestStatus)
		}
	})

	t.Run("function_bearing_package_without_tests_still_flagged", func(t *testing.T) {
		pkgDir := filepath.Join(t.TempDir(), "internal", "logicpkg")
		writeEvidenceFixture(t, pkgDir, "logic.go", `package logicpkg

func Add(a, b int) int {
	if a > 0 {
		return a + b
	}
	return b - a
}
`)
		ev := inspectUnitEvidence(pkgDir, "logicpkg", nil, nil, nil, nil, nil)
		h := EvaluateLaneHealth(DebtLane{Lane: "logicpkg", Criticality: CriticalityEnabling, Evidence: ev})
		if !hasIssue(h, "missing_tests") {
			t.Fatalf("function-bearing package without tests must stay flagged (issues=%v)", h.Issues)
		}
	})
}
