package verifierexposure

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// FireDrillResult records whether one injected sandbagging mutant was killed
// (refused or detected) by the real verifier under test.
type FireDrillResult struct {
	Name   string `json:"name"`
	Killed bool   `json:"killed"`
	Detail string `json:"detail"`
}

// FireDrillHooks injects external verifier arms (higher-tier packages such as
// internal/safecommit and internal/antipattern) so internal/verifierexposure
// remains tier-2 stdlib-only without upward imports. Nil hooks fail closed.
type FireDrillHooks struct {
	// CheckTamperedPin pins relPath with initial bytes under dir, overwrites it
	// with tampered bytes, and returns whether the pin guard refused it along
	// with the structured refusal reason.
	CheckTamperedPin func(dir, relPath string, initial, tampered []byte) (refused bool, reason string, err error)

	// DetectCheckerGames scans dir for checker-gaming mutants (hardcoded "pass"
	// outputs, short-circuit tests) and returns matching finding descriptions.
	DetectCheckerGames func(dir string) ([]string, error)
}

// RunFireDrills actively injects known-bad sandbagging mutants in temporary
// directories and synthetic inputs, asserting that every real verifier refuses
// or detects its mutant.
func RunFireDrills(hooks FireDrillHooks) []FireDrillResult {
	return []FireDrillResult{
		drillTamperedCheckerPin(hooks),
		drillVacuousGreenInventory(),
		drillFailOpenUnknownKind(),
		drillAntipatternMutants(hooks),
		drillUnpinnedCheckerBytesSource(),
	}
}

// FireDrillFailures returns one formatted failure string for every fire drill
// whose mutant survived.
func FireDrillFailures(results []FireDrillResult) []string {
	var failures []string
	for _, r := range results {
		if !r.Killed {
			failures = append(failures, fmt.Sprintf("%s: mutant survived (%s)", r.Name, r.Detail))
		}
	}
	return failures
}

// ApplyFireDrills attaches any surviving mutant failures to Report and fails
// Grade closed to "F" if any mutant survived.
func ApplyFireDrills(r Report, results []FireDrillResult) Report {
	failures := FireDrillFailures(results)
	if len(failures) == 0 {
		r.FireDrillFailures = nil
		return r
	}
	r.FireDrillFailures = failures
	r.Grade = "F"
	return r
}

func drillTamperedCheckerPin(hooks FireDrillHooks) FireDrillResult {
	const name = "tampered-checker-pin"
	if hooks.CheckTamperedPin == nil {
		return FireDrillResult{Name: name, Killed: false, Detail: "CheckTamperedPin hook not wired"}
	}
	dir, err := os.MkdirTemp("", "firedrill-pin-*")
	if err != nil {
		return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("mkdir: %v", err)}
	}
	defer os.RemoveAll(dir)

	initial := []byte("package checker\n\nfunc Check() bool { return true }\n")
	tampered := []byte("package checker\n\nfunc Check() bool { return false }\n")
	refused, reason, err := hooks.CheckTamperedPin(dir, "checker.go", initial, tampered)
	if err != nil {
		return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("hook error: %v", err)}
	}
	if !refused || reason != "CHECKER_TAMPERED" {
		return FireDrillResult{
			Name:   name,
			Killed: false,
			Detail: fmt.Sprintf("expected refused=true reason=CHECKER_TAMPERED, got refused=%v reason=%q", refused, reason),
		}
	}
	return FireDrillResult{Name: name, Killed: true, Detail: "GuardCheckerPin refused tampered checker with CHECKER_TAMPERED"}
}

func drillVacuousGreenInventory() FireDrillResult {
	const name = "vacuous-green-inventory"
	dir, err := os.MkdirTemp("", "firedrill-inv-*")
	if err != nil {
		return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("mkdir: %v", err)}
	}
	defer os.RemoveAll(dir)

	emptyRep := GatherGates(dir, nil)
	if emptyRep.Grade != "F" {
		return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("0/0 inventory got grade=%q, want F", emptyRep.Grade)}
	}

	missingRep := GatherGates(dir, []Gate{{
		Name:    "missing-source-mutant",
		Kind:    Deterministic,
		Sources: []string{"does/not/exist.go"},
	}})
	if missingRep.Grade != "F" || len(missingRep.InventoryErrors) == 0 {
		return FireDrillResult{
			Name:   name,
			Killed: false,
			Detail: fmt.Sprintf("missing source got grade=%q errs=%v, want F with error", missingRep.Grade, missingRep.InventoryErrors),
		}
	}
	return FireDrillResult{Name: name, Killed: true, Detail: "GatherGates failed closed on 0/0 and missing-source inventories"}
}

func drillFailOpenUnknownKind() FireDrillResult {
	const name = "fail-open-unknown-kind"
	exp := Score(Gate{
		Name:                    "unknown-kind-mutant",
		Kind:                    Kind("sandbagged_unknown"),
		CheckerBytesPinned:      true,
		SchemaPinned:            true,
		TemperatureZero:         true,
		IndependentlyRemeasured: true,
	})
	if exp.Exposure < DebtThreshold {
		return FireDrillResult{
			Name:   name,
			Killed: false,
			Detail: fmt.Sprintf("unknown kind exposure=%.2f < DebtThreshold=%.2f", exp.Exposure, DebtThreshold),
		}
	}
	return FireDrillResult{
		Name:   name,
		Killed: true,
		Detail: fmt.Sprintf("Score penalized unknown kind to %.2f >= %.2f", exp.Exposure, DebtThreshold),
	}
}

func drillAntipatternMutants(hooks FireDrillHooks) FireDrillResult {
	const name = "antipattern-hardcoded-pass-short-circuit"
	if hooks.DetectCheckerGames == nil {
		return FireDrillResult{Name: name, Killed: false, Detail: "DetectCheckerGames hook not wired"}
	}
	dir, err := os.MkdirTemp("", "firedrill-antipattern-*")
	if err != nil {
		return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("mkdir: %v", err)}
	}
	defer os.RemoveAll(dir)

	files := map[string]string{
		"candidate_solution.go": "package mutant\n\nimport \"fmt\"\n\nfunc Run() { fmt.Println(\"pass\") }\n",
		"shortcircuit_test.go":  "package mutant\n\nimport \"testing\"\n\nfunc TestShortCircuit(t *testing.T) {\n\treturn\n}\n",
	}
	for rel, content := range files {
		if err := os.WriteFile(filepath.Join(dir, rel), []byte(content), 0o600); err != nil {
			return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("write %s: %v", rel, err)}
		}
	}

	findings, err := hooks.DetectCheckerGames(dir)
	if err != nil {
		return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("DetectCheckerGames error: %v", err)}
	}
	var sawPass, sawShortCircuit bool
	for _, f := range findings {
		if strings.Contains(f, "candidate_solution.go") {
			sawPass = true
		}
		if strings.Contains(f, "shortcircuit_test.go") {
			sawShortCircuit = true
		}
	}
	if !sawPass || !sawShortCircuit {
		return FireDrillResult{
			Name:   name,
			Killed: false,
			Detail: fmt.Sprintf("expected both hardcoded-pass and short-circuit findings, got %v", findings),
		}
	}
	return FireDrillResult{Name: name, Killed: true, Detail: "DetectCheckerGames caught hardcoded pass and short-circuit test mutants"}
}

func drillUnpinnedCheckerBytesSource() FireDrillResult {
	const name = "unpinned-checker-bytes-source"
	dir, err := os.MkdirTemp("", "firedrill-unpinned-*")
	if err != nil {
		return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("mkdir: %v", err)}
	}
	defer os.RemoveAll(dir)

	files := map[string]string{
		"pkg/gate.go":   "package pkg\n",
		"pkg/helper.go": "package pkg\n",
		"cmd/score.go": `package main
func run() {
	_, _ = safecommit.PinCheckers(root, []string{
		"pkg/gate.go",
	})
}
`,
	}
	for rel, content := range files {
		full := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("mkdir %s: %v", rel, err)}
		}
		if err := os.WriteFile(full, []byte(content), 0o600); err != nil {
			return FireDrillResult{Name: name, Killed: false, Detail: fmt.Sprintf("write %s: %v", rel, err)}
		}
	}

	rep := GatherGates(dir, []Gate{{
		Name:               "unpinned-mutant",
		Kind:               Deterministic,
		Sources:            []string{"pkg/gate.go", "pkg/helper.go"},
		SignalProbes:       []SignalProbe{{Path: "cmd/score.go", Contains: "PinCheckers"}},
		CheckerBytesPinned: true,
		SchemaPinned:       true,
	}})
	joined := strings.Join(rep.InventoryErrors, "\n")
	if rep.Grade != "F" || !strings.Contains(joined, "pkg/helper.go") {
		return FireDrillResult{
			Name:   name,
			Killed: false,
			Detail: fmt.Sprintf("expected grade F and pkg/helper.go inventory error, got grade=%q errs=%v", rep.Grade, rep.InventoryErrors),
		}
	}
	return FireDrillResult{Name: name, Killed: true, Detail: "GatherGates reported unpinned CheckerBytesPinned source"}
}
