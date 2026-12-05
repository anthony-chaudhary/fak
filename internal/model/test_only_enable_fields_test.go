package model

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
)

func enableBudgetField(name string) bool {
	return strings.Contains(name, "Budget") || strings.Contains(name, "Enable")
}

func collectGuardNames(node ast.Node, into map[string]bool) {
	if node == nil {
		return
	}
	ast.Inspect(node, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.SelectorExpr:
			into[x.Sel.Name] = true
		case *ast.Ident:
			into[x.Name] = true
		}
		return true
	})
}

func scanTestOnlyEnableFields(dir string) ([]string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, err
	}
	candidates := map[string]bool{}
	written := map[string]bool{}
	guardRead := map[string]bool{}
	fset := token.NewFileSet()
	for _, e := range entries {
		name := e.Name()
		if e.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			return nil, err
		}
		ast.Inspect(file, func(n ast.Node) bool {
			ts, ok := n.(*ast.TypeSpec)
			if !ok {
				return true
			}
			st, ok := ts.Type.(*ast.StructType)
			if !ok || st.Fields == nil {
				return true
			}
			for _, fld := range st.Fields.List {
				for _, nm := range fld.Names {
					if enableBudgetField(nm.Name) {
						candidates[nm.Name] = true
					}
				}
			}
			return true
		})
		ast.Inspect(file, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.AssignStmt:
				for _, lhs := range x.Lhs {
					if sel, ok := lhs.(*ast.SelectorExpr); ok {
						written[sel.Sel.Name] = true
					}
				}
			case *ast.IncDecStmt:
				if sel, ok := x.X.(*ast.SelectorExpr); ok {
					written[sel.Sel.Name] = true
				}
			case *ast.KeyValueExpr:
				if id, ok := x.Key.(*ast.Ident); ok {
					written[id.Name] = true
				}
			}
			return true
		})
		ast.Inspect(file, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.IfStmt:
				collectGuardNames(x.Init, guardRead)
				collectGuardNames(x.Cond, guardRead)
			case *ast.ForStmt:
				collectGuardNames(x.Init, guardRead)
				collectGuardNames(x.Cond, guardRead)
				collectGuardNames(x.Post, guardRead)
			case *ast.RangeStmt:
				collectGuardNames(x.X, guardRead)
			}
			return true
		})
	}
	var flagged []string
	for name := range candidates {
		if guardRead[name] && !written[name] && enableBudgetField(name) {
			flagged = append(flagged, name)
		}
	}
	sort.Strings(flagged)
	return flagged, nil
}

var testOnlyEnableAllowlist = map[string]string{
	"EnableResidualHook":    "public model.Config seam: production writer is the embedding caller, which materializes the field off-package; consumed by rawdecode/executor.go and the model residual seam",
	"HostCPUEnabled":        "caller-supplied MoEBandwidthProfile measurement field: the production writer is the profile probe outside this package's AST",
	"MemoryBudgetBytes":     "CohortEngineConfig caller-supplied KV budget (cohortbatch #14558): no production CohortEngine caller yet; serve wiring that derives it is the follow-up",
	"IndexerBudget":         "Qwen4ExpFlashNextConfig JSON field: production writer is internal/metalgemm (qwen4exp_plan.go), a cross-package struct literal invisible to this scan",
	"indexerKeyBudgetBytes": "Ref #12640/TICKET-01: production writer added by 8e664ed4d; kept to document the swept class and re-exempt on regression",
	// DSpineCheckpointContract.TerminalEnabled is a fail-closed contract gate: the
	// supported dspine bridge is terminal-disabled, so Validate() refuses any
	// terminal-enabled checkpoint (ErrDSpineContractTerminalEnabled). Production
	// therefore never sets it true; the guard-read is the refusal itself, not a knob
	// awaiting a writer.
	"TerminalEnabled":     "DSpine checkpoint contract gate: the supported bridge is terminal-disabled, so Validate() refuses TerminalEnabled=true; production never enables it",
	"EnableTier3Overflow": "MoEExpertBinderConfig public caller-supplied field (81543642c5): production callers configure Tier3RAMSlots or EnableTier3Overflow off-package",
}

// fak-test:runtime fast est=1s
func TestOnlyEnableFieldsHaveProductionWriters(t *testing.T) {
	flagged, err := scanTestOnlyEnableFields(".")
	if err != nil {
		t.Fatalf("scan failed: %v", err)
	}
	for _, name := range flagged {
		if reason, ok := testOnlyEnableAllowlist[name]; !ok || strings.TrimSpace(reason) == "" {
			t.Errorf("%s is read in a guard but has no non-test writer: production never enables it. "+
				"Either wire a production writer or add it to testOnlyEnableAllowlist with a reason naming the ticket", name)
		}
	}
}

// fak-test:runtime fast est=1s
func TestOnlyEnableDetectorFlagsSeededTestOnlyField(t *testing.T) {
	dir := t.TempDir()
	src := "package seed\n\n" +
		"type seeded struct {\n" +
		"\tseededOnlyBudget int\n" +
		"\tseededProdBudget int\n" +
		"\tplainField       int\n" +
		"}\n\n" +
		"func readIt(x *seeded) {\n" +
		"\tif x.seededOnlyBudget > 1 {\n\t\treturn\n\t}\n" +
		"\tif x.seededProdBudget > 1 {\n\t\treturn\n\t}\n" +
		"}\n\n" +
		"func writeIt(x *seeded) { x.seededProdBudget = 3 }\n"
	if err := os.WriteFile(filepath.Join(dir, "seed.go"), []byte(src), 0o644); err != nil {
		t.Fatal(err)
	}
	flagged, err := scanTestOnlyEnableFields(dir)
	if err != nil {
		t.Fatalf("scan failed: %v", err)
	}
	if len(flagged) != 1 || flagged[0] != "seededOnlyBudget" {
		t.Fatalf("seeded scan = %v, want [seededOnlyBudget]: a test-only knob must be flagged and a "+
			"production-written sibling must not", flagged)
	}
}
