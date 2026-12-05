package verifierexposure

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// DeclaredInventory is the reviewed seed set. Sources are checked on every run:
// the declaration cannot silently outlive the gate it purports to measure.
func DeclaredInventory() []Gate {
	return []Gate{
		{Name: "dos-commit-audit", Kind: Deterministic, Sources: []string{"dos.toml"}, CheckerBytesPinned: true, SchemaPinned: true, IndependentlyRemeasured: true},
		{Name: "dos-verify", Kind: Deterministic, Sources: []string{"dos.toml"}, CheckerBytesPinned: true, SchemaPinned: true, IndependentlyRemeasured: true},
		{Name: "witness-rungs-w1-w3", Kind: Deterministic, Sources: []string{"internal/witness/witness.go"}, SignalProbes: []SignalProbe{{Path: "internal/witness/witness.go", Contains: "WitnessConfirmed"}}, CheckerBytesPinned: true, SchemaPinned: true, IndependentlyRemeasured: true},
		{Name: "trajctl-judge", Kind: LLMJudge, Sources: []string{"internal/trajctl/judgeclient.go", "internal/trajctl/rubric.go", "internal/checkerpin/checkerpin.go"}, SignalProbes: []SignalProbe{{Path: "internal/trajctl/judgeclient.go", Contains: "Temperature: 0"}, {Path: "internal/trajctl/judgeclient.go", Contains: "PinCheckers"}}, CheckerBytesPinned: true, SchemaPinned: true, TemperatureZero: true},
		{Name: "policy-smart-approval", Kind: Deterministic, Sources: []string{"internal/egressfloor/approval.go", "internal/checkerpin/checkerpin.go"}, SignalProbes: []SignalProbe{{Path: "internal/egressfloor/approval.go", Contains: "AdjudicateApproval"}, {Path: "internal/egressfloor/approval.go", Contains: "PinCheckers"}}, CheckerBytesPinned: true, SchemaPinned: true, IndependentlyRemeasured: true},
		{Name: "safecommit", Kind: Deterministic, Sources: []string{"internal/safecommit/safecommit.go", "internal/safecommit/checkerpin.go"}, SignalProbes: []SignalProbe{{Path: "internal/safecommit/safecommit.go", Contains: "GuardCheckerPin(opts.Dir, opts.CheckerBaseline)"}}, CheckerBytesPinned: true, SchemaPinned: true},
		{Name: "antipattern", Kind: Deterministic, Sources: []string{"internal/antipattern/antipattern.go", "internal/antipattern/detect.go", "internal/antipattern/checker_games.go", "internal/antipattern/rework.go", "internal/safecommit/checkerpin.go"}, SignalProbes: []SignalProbe{{Path: "cmd/fak/antipatternscore.go", Contains: "PinCheckers"}}, CheckerBytesPinned: true, SchemaPinned: true},
		{Name: "ship-integrity", Kind: Deterministic, Sources: []string{"internal/shipgate/shipgate.go", "internal/checkerpin/checkerpin.go"}, SignalProbes: []SignalProbe{{Path: "internal/shipgate/shipgate.go", Contains: "PinCheckers"}}, CheckerBytesPinned: true, SchemaPinned: true, IndependentlyRemeasured: true},
		{Name: "kpi-tests", Kind: Deterministic, Sources: []string{"tools/code_quality_scorecard.py", "tools/code_quality_scorecard_test.py", "cmd/fak/codequalityscore.go"}, SignalProbes: []SignalProbe{{Path: "tools/code_quality_scorecard.py", Contains: "def kpi_tests("}, {Path: "cmd/fak/codequalityscore.go", Contains: "GuardCheckerPin(root, baseline)"}}, CheckerBytesPinned: true, SchemaPinned: true},
	}
}

// Gather verifies that each declared gate still has a tracked source-shaped file.
// Missing declarations fail closed through Report.InventoryErrors.
func Gather(root string) Report {
	return GatherGates(root, DeclaredInventory())
}

// GatherGates runs inventory and PinCheckers source-coverage verification for an
// explicit slice of gates against root.
func GatherGates(root string, gates []Gate) Report {
	var errs []string
	for _, g := range gates {
		for _, source := range g.Sources {
			info, err := os.Stat(filepath.Join(root, filepath.FromSlash(source)))
			if err != nil || info.IsDir() {
				errs = append(errs, fmt.Sprintf("%s: source %s unavailable", g.Name, source))
			}
		}
		probeContents := make(map[string]string, len(g.SignalProbes))
		for _, probe := range g.SignalProbes {
			data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(probe.Path)))
			if err != nil || !strings.Contains(string(data), probe.Contains) {
				errs = append(errs, fmt.Sprintf("%s: signal %q absent from %s", g.Name, probe.Contains, probe.Path))
				continue
			}
			probeContents[probe.Path] = string(data)
		}
		if g.CheckerBytesPinned {
			errs = append(errs, validatePinnedCheckerSources(g, probeContents)...)
		}
	}
	return Fold(gates, errs)
}

func validatePinnedCheckerSources(g Gate, probeContents map[string]string) []string {
	probePaths := make(map[string]bool, len(g.SignalProbes))
	for _, p := range g.SignalProbes {
		probePaths[filepath.ToSlash(p.Path)] = true
	}
	var errs []string
	for probePath, srcText := range probeContents {
		if !strings.HasSuffix(probePath, ".go") || !strings.Contains(srcText, "PinCheckers(") {
			continue
		}
		pinned, err := extractPinCheckersLiterals(srcText)
		if err != nil {
			errs = append(errs, fmt.Sprintf("%s: parse %s for PinCheckers: %v", g.Name, probePath, err))
			continue
		}
		for _, source := range g.Sources {
			norm := filepath.ToSlash(source)
			if norm == "internal/safecommit/checkerpin.go" || norm == "internal/checkerpin/checkerpin.go" || probePaths[norm] || isTestSourcePath(norm) {
				continue
			}
			if !pinned[norm] {
				errs = append(errs, fmt.Sprintf("%s: source %s not pinned by PinCheckers in %s", g.Name, norm, probePath))
			}
		}
	}
	return errs
}

func isTestSourcePath(path string) bool {
	return strings.HasSuffix(path, "_test.go") || strings.HasSuffix(path, "_test.py")
}

func extractPinCheckersLiterals(srcText string) (map[string]bool, error) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "", srcText, 0)
	if err != nil {
		return nil, err
	}
	sliceVars := map[string][]string{}
	ast.Inspect(file, func(n ast.Node) bool {
		switch node := n.(type) {
		case *ast.ValueSpec:
			for i, name := range node.Names {
				if i < len(node.Values) {
					if items := stringSliceLiterals(node.Values[i]); len(items) > 0 {
						sliceVars[name.Name] = items
					}
				}
			}
		case *ast.AssignStmt:
			for i, lhs := range node.Lhs {
				if id, ok := lhs.(*ast.Ident); ok && i < len(node.Rhs) {
					if items := stringSliceLiterals(node.Rhs[i]); len(items) > 0 {
						sliceVars[id.Name] = items
					}
				}
			}
		}
		return true
	})

	pinned := map[string]bool{}
	ast.Inspect(file, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok || len(call.Args) < 2 {
			return true
		}
		isPinCall := false
		switch fun := call.Fun.(type) {
		case *ast.SelectorExpr:
			isPinCall = fun.Sel.Name == "PinCheckers"
		case *ast.Ident:
			isPinCall = fun.Name == "PinCheckers"
		}
		if !isPinCall {
			return true
		}
		var items []string
		switch arg := call.Args[1].(type) {
		case *ast.CompositeLit:
			items = stringSliceLiterals(arg)
		case *ast.Ident:
			items = sliceVars[arg.Name]
		}
		for _, item := range items {
			pinned[filepath.ToSlash(strings.TrimSpace(item))] = true
		}
		return true
	})
	return pinned, nil
}

func stringSliceLiterals(expr ast.Expr) []string {
	lit, ok := expr.(*ast.CompositeLit)
	if !ok {
		return nil
	}
	var out []string
	for _, elt := range lit.Elts {
		bl, ok := elt.(*ast.BasicLit)
		if !ok || bl.Kind != token.STRING {
			continue
		}
		unquoted, err := strconv.Unquote(bl.Value)
		if err == nil {
			out = append(out, unquoted)
		}
	}
	return out
}

func Markdown(r Report) string {
	var b strings.Builder
	fmt.Fprintln(&b, "# Verifier exposure scorecard")
	fmt.Fprintln(&b)
	fmt.Fprintf(&b, "Schema: `%s`  \n", r.Schema)
	fmt.Fprintf(&b, "Baseline: `verifier_exposure_debt = %d` of %d gates at threshold `%.2f` (grade `%s`).\n\n", r.VerifierExposureDebt, r.GateCount, r.DebtThreshold, r.Grade)
	fmt.Fprintln(&b, "| Rank | Gate | Kind | Exposure | Above debt floor |")
	fmt.Fprintln(&b, "|---:|---|---|---:|:---:|")
	for i, g := range r.Worklist {
		fmt.Fprintf(&b, "| %d | `%s` | `%s` | %.2f | %v |\n", i+1, g.Name, g.Kind, g.Exposure, g.Exposure >= r.DebtThreshold)
	}
	fmt.Fprintln(&b, "\nExposure is a declared-signal heuristic, not an empirical exploit probability. Higher is hardened first; missing inventory sources or surviving fire-drill mutants fail the grade closed.")
	if len(r.FireDrillFailures) > 0 {
		fmt.Fprintln(&b, "\n## Fire-drill failures")
		for _, f := range r.FireDrillFailures {
			fmt.Fprintf(&b, "- %s\n", f)
		}
	}
	return b.String()
}
