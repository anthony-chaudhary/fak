package architest

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
)

type constructorDecl struct {
	pkg       string // "compute" or "model"
	name      string
	relFile   string
	line      int
	absFile   string
	declIdent *ast.Ident
}

var productionCallerSuffixes = []string{
	"Binder",
	"Coordinator",
	"HALAdapter",
	"RefillSource",
}

func matchesProductionCallerPattern(pkg, name string) bool {
	if pkg == "ctxmmu" || pkg == "layoutcontract" {
		return ast.IsExported(name)
	}
	if !strings.HasPrefix(name, "New") {
		return false
	}
	for _, suffix := range productionCallerSuffixes {
		if strings.HasSuffix(name, suffix) {
			return true
		}
	}
	return false
}

func findUncalledConstructors(root string) ([]string, error) {
	targetDirs := []struct {
		rel string
		pkg string
	}{
		{rel: filepath.Join("internal", "compute"), pkg: "compute"},
		{rel: filepath.Join("internal", "model"), pkg: "model"},
		{rel: filepath.Join("internal", "ctxmmu"), pkg: "ctxmmu"},
		{rel: filepath.Join("internal", "compute", "layoutcontract"), pkg: "layoutcontract"},
	}

	fset := token.NewFileSet()
	var ctors []*constructorDecl
	byPkg := map[string]map[string]*constructorDecl{
		"compute":        {},
		"model":          {},
		"ctxmmu":         {},
		"layoutcontract": {},
	}

	for _, td := range targetDirs {
		dir := filepath.Join(root, td.rel)
		entries, err := os.ReadDir(dir)
		if err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return nil, err
		}
		for _, entry := range entries {
			name := entry.Name()
			if entry.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
				continue
			}
			absPath := filepath.Join(dir, name)
			file, err := parser.ParseFile(fset, absPath, nil, parser.SkipObjectResolution)
			if err != nil {
				return nil, fmt.Errorf("parse %s: %w", absPath, err)
			}
			relPath := filepath.ToSlash(filepath.Join(td.rel, name))
			for _, decl := range file.Decls {
				fn, ok := decl.(*ast.FuncDecl)
				if !ok || fn.Recv != nil || !fn.Name.IsExported() {
					continue
				}
				if !matchesProductionCallerPattern(td.pkg, fn.Name.Name) {
					continue
				}
				pos := fset.Position(fn.Pos())
				c := &constructorDecl{
					pkg:       td.pkg,
					name:      fn.Name.Name,
					relFile:   relPath,
					line:      pos.Line,
					absFile:   filepath.Clean(absPath),
					declIdent: fn.Name,
				}
				ctors = append(ctors, c)
				byPkg[td.pkg][c.name] = c
			}
		}
	}

	if len(ctors) == 0 {
		return nil, nil
	}

	callers := make(map[string]int, len(ctors))
	computeDir := filepath.Clean(filepath.Join(root, "internal", "compute"))
	modelDir := filepath.Clean(filepath.Join(root, "internal", "model"))
	ctxmmuDir := filepath.Clean(filepath.Join(root, "internal", "ctxmmu"))
	layoutcontractDir := filepath.Clean(filepath.Join(root, "internal", "compute", "layoutcontract"))

	err := filepath.WalkDir(root, func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() {
			base := entry.Name()
			if path != root && (strings.HasPrefix(base, ".") || base == "vendor" || base == "testdata") {
				return filepath.SkipDir
			}
			return nil
		}
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			return nil
		}

		absPath := filepath.Clean(path)
		file, err := parser.ParseFile(fset, absPath, nil, parser.SkipObjectResolution)
		if err != nil {
			return fmt.Errorf("parse %s: %w", absPath, err)
		}

		dir := filepath.Dir(absPath)
		samePkg := ""
		switch dir {
		case computeDir:
			samePkg = "compute"
		case modelDir:
			samePkg = "model"
		case ctxmmuDir:
			samePkg = "ctxmmu"
		case layoutcontractDir:
			samePkg = "layoutcontract"
		}

		importedAliases := make(map[string]string) // local ident -> target pkg
		for _, imp := range file.Imports {
			importPath, err := strconv.Unquote(imp.Path.Value)
			if err != nil {
				continue
			}
			var targetPkg string
			switch {
			case importPath == "github.com/anthony-chaudhary/fak/internal/compute" || strings.HasSuffix(importPath, "/internal/compute"):
				targetPkg = "compute"
			case importPath == "github.com/anthony-chaudhary/fak/internal/model" || strings.HasSuffix(importPath, "/internal/model"):
				targetPkg = "model"
			case importPath == "github.com/anthony-chaudhary/fak/internal/ctxmmu" || strings.HasSuffix(importPath, "/internal/ctxmmu"):
				targetPkg = "ctxmmu"
			case importPath == "github.com/anthony-chaudhary/fak/internal/compute/layoutcontract" || strings.HasSuffix(importPath, "/internal/compute/layoutcontract"):
				targetPkg = "layoutcontract"
			default:
				continue
			}
			localName := targetPkg
			if imp.Name != nil && imp.Name.Name != "" && imp.Name.Name != "_" && imp.Name.Name != "." {
				localName = imp.Name.Name
			}
			importedAliases[localName] = targetPkg
		}

		if samePkg == "" && len(importedAliases) == 0 {
			return nil
		}

		var skipDeclIdent *ast.Ident
		if samePkg != "" {
			for _, decl := range file.Decls {
				fn, ok := decl.(*ast.FuncDecl)
				if !ok || fn.Recv != nil {
					continue
				}
				if c, exists := byPkg[samePkg][fn.Name.Name]; exists && absPath == c.absFile {
					c.declIdent = fn.Name
					skipDeclIdent = fn.Name
					_ = skipDeclIdent
				}
			}
		}

		ast.Inspect(file, func(n ast.Node) bool {
			switch node := n.(type) {
			case *ast.SelectorExpr:
				pkgIdent, ok := node.X.(*ast.Ident)
				if !ok {
					return true
				}
				targetPkg, ok := importedAliases[pkgIdent.Name]
				if !ok {
					return true
				}
				if c, exists := byPkg[targetPkg][node.Sel.Name]; exists {
					callers[c.pkg+"."+c.name]++
				}
			case *ast.Ident:
				if samePkg == "" {
					return true
				}
				c, exists := byPkg[samePkg][node.Name]
				if !exists {
					return true
				}
				if node == c.declIdent {
					return true
				}
				callers[c.pkg+"."+c.name]++
			}
			return true
		})

		return nil
	})
	if err != nil {
		return nil, err
	}

	var uncalled []string
	for _, c := range ctors {
		key := c.pkg + "." + c.name
		if callers[key] == 0 {
			uncalled = append(uncalled, fmt.Sprintf("%s:%d: %s has 0 non-test callers", c.relFile, c.line, key))
		}
	}
	sort.Strings(uncalled)
	return uncalled, nil
}

// legacyUncalledConstructors is a shrinking ratchet for pre-existing exported
// constructors/functions in internal/compute, internal/model, internal/ctxmmu, and
// internal/compute/layoutcontract that predated this gate.
// Never add new entries; remove entries as soon as they gain a production caller.
var legacyUncalledConstructors = map[string]string{
	"compute.NewPrefillDecodeKVTransferCoordinator": "pre-existing AMD GPUDirect disagg coordinator awaiting production wiring",
	"compute.NewBaMKVPagingCoordinator":             "pre-existing AMD GPUDirect BaM KV paging coordinator awaiting production wiring",

	// Pre-existing internal/compute/layoutcontract exports awaiting production wiring.
	"layoutcontract.ContiguousStrides": "pre-existing layoutcontract export awaiting production wiring",
	"layoutcontract.EncodeF32LE":       "pre-existing layoutcontract export awaiting production wiring",
	"layoutcontract.Must":              "pre-existing layoutcontract export awaiting production wiring",
	"layoutcontract.SHA256Hex":         "pre-existing layoutcontract export awaiting production wiring",

	// Pre-existing internal/ctxmmu exports awaiting production wiring (or test-only helpers).
	"ctxmmu.AppendCOWTokens":                       "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.CanonicalizeHeader":                    "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.CanonicalizeToolOutput":                "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.CompareLocal":                          "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.DefaultCASStore":                       "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.DefaultGatherOptions":                  "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.DefaultHeadroomPolicy":                 "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.DefaultTieredPromptCache":              "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.ForkCOWCandidate":                      "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.ForkCOWSession":                        "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.GateDisposition":                       "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.GenerateRulerTask":                     "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.IsOpenCodeTarget":                      "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.LCPPreservationRatio":                  "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewCASStoreWithDisk":                   "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewContigKVCache":                      "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewEngramPager":                        "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewLazyTensorGather":                   "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewLazyTensorGatherFromData":           "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewPeerContext":                        "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewSharedTokenPool":                    "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewSharedTokenPoolFromDevice":          "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewSharedTokenPoolWithConfig":          "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewTieredPromptCacheWithMaxTokens":     "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewTokenReconciler":                    "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewVirtualContext":                     "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.NewWithHeldLimit":                      "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.ParseHiCacheWritePolicy":               "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.ParseTombstone":                        "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.PlanPromptBoundaryCompressLayout":      "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.PrefixPreservingByteSplice":            "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.PreserveCurrentTurnReasoning":          "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.PromoteCOWCandidate":                   "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.RecoverTieredPromptCacheFromDisk":      "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.RecoverVirtualContextFromDisk":         "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.ReleaseCOWSession":                     "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.ResetActiveMMUsForTest":                "pre-existing ctxmmu test helper",
	"ctxmmu.ResetPagedStoreForTest":                "pre-existing ctxmmu test helper",
	"ctxmmu.ResetQuarantineLedgerForTest":          "pre-existing ctxmmu test helper",
	"ctxmmu.ScoreRulerResidency":                   "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.ScreenSkillBody":                       "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SearchPeerContext":                     "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SetDefaultCheckpointManager":           "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SetDefaultMetalKVRestorer":             "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SetDefaultQuarantineLedger":            "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SetDefaultQuarantineLedgerPathForTest": "pre-existing ctxmmu test helper",
	"ctxmmu.SkeletonizeGo":                         "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SnapshotPaging":                        "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SnapshotPagingStore":                   "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SquashCOWCandidate":                    "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SubagentSharingReportSummary":          "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SubstituteCommittedReasoning":          "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.SurrogateImageTokenIds":                "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.WithBlockCapacity":                     "pre-existing ctxmmu export awaiting production wiring",
	"ctxmmu.WithBytesPerToken":                     "pre-existing ctxmmu export awaiting production wiring",
}

// TestProductionCallerGate ensures every exported New*Binder, New*Coordinator,
// New*HALAdapter, and New*RefillSource constructor in internal/compute and
// internal/model has at least one non-test production caller in the repository.
func TestProductionCallerGate(t *testing.T) {
	t.Run("RepoConstructorsHaveProductionCallers", func(t *testing.T) {
		root := filepath.Dir(internalDir(t))
		uncalled, err := findUncalledConstructors(root)
		if err != nil {
			t.Fatalf("findUncalledConstructors: %v", err)
		}
		var unexpected []string
		for _, entry := range uncalled {
			allowed := false
			for key := range legacyUncalledConstructors {
				if strings.Contains(entry, " "+key+" ") {
					allowed = true
					break
				}
			}
			if !allowed {
				unexpected = append(unexpected, entry)
			}
		}
		if len(unexpected) > 0 {
			t.Fatalf("exported constructors with 0 non-test callers:\n%s", strings.Join(unexpected, "\n"))
		}
	})

	t.Run("NegativeUncalledFakeCoordinator", func(t *testing.T) {
		tmpRoot := t.TempDir()
		computeDir := filepath.Join(tmpRoot, "internal", "compute")
		if err := os.MkdirAll(computeDir, 0o755); err != nil {
			t.Fatalf("MkdirAll: %v", err)
		}

		prodSrc := `package compute

type FakeCoordinator struct{}

func NewFakeCoordinator() *FakeCoordinator {
	return &FakeCoordinator{}
}
`
		if err := os.WriteFile(filepath.Join(computeDir, "fake_coord.go"), []byte(prodSrc), 0o644); err != nil {
			t.Fatalf("WriteFile prod: %v", err)
		}

		// A test-only caller must NOT satisfy the production-caller gate.
		testSrc := `package compute

import "testing"

func TestFakeCoordinator(t *testing.T) {
	_ = NewFakeCoordinator()
}
`
		if err := os.WriteFile(filepath.Join(computeDir, "fake_coord_test.go"), []byte(testSrc), 0o644); err != nil {
			t.Fatalf("WriteFile test: %v", err)
		}

		uncalled, err := findUncalledConstructors(tmpRoot)
		if err != nil {
			t.Fatalf("findUncalledConstructors(tmpRoot): %v", err)
		}
		if len(uncalled) != 1 || !strings.Contains(uncalled[0], "compute.NewFakeCoordinator") {
			t.Fatalf("expected compute.NewFakeCoordinator to fail gate, got %v", uncalled)
		}
	})

	t.Run("NegativeUncalledCtxmmuExport", func(t *testing.T) {
		tmpRoot := t.TempDir()
		ctxmmuDir := filepath.Join(tmpRoot, "internal", "ctxmmu")
		if err := os.MkdirAll(ctxmmuDir, 0o755); err != nil {
			t.Fatalf("MkdirAll: %v", err)
		}

		prodSrc := `package ctxmmu

func FakeCtxHelper() int { return 42 }
`
		if err := os.WriteFile(filepath.Join(ctxmmuDir, "fake_helper.go"), []byte(prodSrc), 0o644); err != nil {
			t.Fatalf("WriteFile prod: %v", err)
		}

		testSrc := `package ctxmmu

import "testing"

func TestFakeCtxHelper(t *testing.T) {
	_ = FakeCtxHelper()
}
`
		if err := os.WriteFile(filepath.Join(ctxmmuDir, "fake_helper_test.go"), []byte(testSrc), 0o644); err != nil {
			t.Fatalf("WriteFile test: %v", err)
		}

		uncalled, err := findUncalledConstructors(tmpRoot)
		if err != nil {
			t.Fatalf("findUncalledConstructors(tmpRoot): %v", err)
		}
		if len(uncalled) != 1 || !strings.Contains(uncalled[0], "ctxmmu.FakeCtxHelper") {
			t.Fatalf("expected ctxmmu.FakeCtxHelper to fail gate, got %v", uncalled)
		}
	})
}
