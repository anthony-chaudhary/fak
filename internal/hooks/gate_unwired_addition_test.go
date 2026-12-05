package hooks

import (
	"os"
	"path/filepath"
	"testing"
)

func TestGateUnwiredAddition_BlocksStandaloneDeadFile(t *testing.T) {
	root := t.TempDir()
	d := &StagedDiff{
		Root:        root,
		Treeish:     ":",
		AddedPaths:  []string{"internal/radixkv/fused_append.go", "internal/radixkv/fused_append_test.go"},
		StagedPaths: []string{"internal/radixkv/fused_append.go", "internal/radixkv/fused_append_test.go"},
		AddedByFile: map[string][]AddedLine{},
		fileCache: map[string]fileEntry{
			"internal/radixkv/fused_append.go": {
				exists: true,
				data: []byte(`package radixkv

type FusedKVLayout struct{ NumLayers int }

func ApplyFusedKVAppend() error { return nil }
`),
			},
			"internal/radixkv/fused_append_test.go": {
				exists: true,
				data:   []byte("package radixkv\nimport \"testing\"\nfunc TestFused(t *testing.T) { _ = ApplyFusedKVAppend() }\n"),
			},
		},
	}

	findings, err := gateUnwiredAddition(d)
	if err != nil {
		t.Fatalf("gateUnwiredAddition: %v", err)
	}
	if !hasFindingFor(findings, unwiredAdditionGate, "ApplyFusedKVAppend") {
		t.Fatalf("expected UNWIRED_ADDITION blocking finding, got %+v", findings)
	}
	if n, _, ok := d.Candidates(unwiredAdditionGate); !ok || n != 1 {
		t.Fatalf("expected Candidates=(1, true), got (%d, %v)", n, ok)
	}
}

func TestGateUnwiredAddition_AllowsWhenWiredBySiblingOrStagedCaller(t *testing.T) {
	root := t.TempDir()
	pkgDir := filepath.Join(root, "internal", "radixkv")
	if err := os.MkdirAll(pkgDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(pkgDir, "cache.go"), []byte("package radixkv\nfunc wire() { _ = ApplyFusedKVAppend() }\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	d := &StagedDiff{
		Root:        root,
		Treeish:     ":",
		AddedPaths:  []string{"internal/radixkv/fused_append.go"},
		StagedPaths: []string{"internal/radixkv/fused_append.go"},
		IndexPaths:  []string{"internal/radixkv/cache.go"},
		AddedByFile: map[string][]AddedLine{},
		fileCache: map[string]fileEntry{
			"internal/radixkv/fused_append.go": {
				exists: true,
				data:   []byte("package radixkv\nfunc ApplyFusedKVAppend() error { return nil }\n"),
			},
		},
	}
	findings, err := gateUnwiredAddition(d)
	if err != nil {
		t.Fatalf("gateUnwiredAddition: %v", err)
	}
	if len(findings) != 0 {
		t.Fatalf("expected 0 findings when sibling cache.go calls ApplyFusedKVAppend, got %+v", findings)
	}

	// Also verify cross-package staged caller (e.g. cmd/fak/serve.go) satisfies the check.
	d2 := &StagedDiff{
		Root:        t.TempDir(),
		Treeish:     ":",
		AddedPaths:  []string{"internal/mtptune/verify_cost.go"},
		StagedPaths: []string{"internal/mtptune/verify_cost.go", "cmd/fak/serve.go"},
		AddedByFile: map[string][]AddedLine{},
		fileCache: map[string]fileEntry{
			"internal/mtptune/verify_cost.go": {
				exists: true,
				data:   []byte("package mtptune\ntype VerifyCostTable struct{}\n"),
			},
			"cmd/fak/serve.go": {
				exists: true,
				data:   []byte("package main\nimport \"github.com/anthony-chaudhary/fak/internal/mtptune\"\nvar _ mtptune.VerifyCostTable\n"),
			},
		},
	}
	findings2, err := gateUnwiredAddition(d2)
	if err != nil {
		t.Fatalf("gateUnwiredAddition cross-pkg: %v", err)
	}
	if len(findings2) != 0 {
		t.Fatalf("expected 0 findings when staged cmd/fak/serve.go references VerifyCostTable, got %+v", findings2)
	}
}

func TestGateUnwiredAddition_AllowsWIPBuildTagAndInit(t *testing.T) {
	d := &StagedDiff{
		Root:        t.TempDir(),
		Treeish:     ":",
		AddedPaths:  []string{"internal/radixkv/wip_stub.go", "internal/radixkv/init_reg.go"},
		StagedPaths: []string{"internal/radixkv/wip_stub.go", "internal/radixkv/init_reg.go"},
		AddedByFile: map[string][]AddedLine{},
		fileCache: map[string]fileEntry{
			"internal/radixkv/wip_stub.go": {
				exists: true,
				data:   []byte("//go:build wip_fused_kv\n\npackage radixkv\nfunc UnwiredWIP() {}\n"),
			},
			"internal/radixkv/init_reg.go": {
				exists: true,
				data:   []byte("package radixkv\nfunc init() {}\nfunc RegisteredByInit() {}\n"),
			},
		},
	}
	findings, err := gateUnwiredAddition(d)
	if err != nil {
		t.Fatalf("gateUnwiredAddition: %v", err)
	}
	if len(findings) != 0 {
		t.Fatalf("expected WIP build tag and init() files to pass, got %+v", findings)
	}
}

func TestGateUnwiredAddition_RegisteredBlockingInPreCommitGates(t *testing.T) {
	for _, g := range PreCommitGates() {
		if g.Name == unwiredAdditionGate {
			if g.DefaultMode != "" && g.DefaultMode != "block" {
				t.Fatalf("%s DefaultMode = %q, want blocking", unwiredAdditionGate, g.DefaultMode)
			}
			return
		}
	}
	t.Fatalf("%s is not registered in PreCommitGates()", unwiredAdditionGate)
}
