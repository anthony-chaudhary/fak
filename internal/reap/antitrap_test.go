package reap

import (
	"os"
	"path/filepath"
	"testing"
)

func writeTestFile(t *testing.T, root, rel, content string) {
	t.Helper()
	full := filepath.Join(root, filepath.FromSlash(rel))
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func hasTrap(res CheckResult, kind TrapKind) bool {
	for _, tr := range res.Traps {
		if tr.Kind == kind {
			return true
		}
	}
	return false
}

func hasCompanion(res CheckResult, kind string) bool {
	for _, c := range res.Companions {
		if c.Kind == kind {
			return true
		}
	}
	return false
}

func TestCheckTargetsAllTrapsAndVerdicts(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "fak")
	peer := filepath.Join(base, "fak-private")

	writeTestFile(t, root, "go.mod", "module github.com/anthony-chaudhary/fak\n\ngo 1.26\n")
	writeTestFile(t, peer, "go.mod", "module github.com/anthony-chaudhary/fak-private\n\ngo 1.26\n")

	writeTestFile(t, root, "internal/abi/v1.go", "package abi\n")
	writeTestFile(t, root, "pkg/sdk/client.go", "package sdk\n")
	writeTestFile(t, peer, "cmd/priv/main.go", "package main\nimport _ \"github.com/anthony-chaudhary/fak/pkg/sdk\"\nfunc main() {}\n")

	writeTestFile(t, root, "internal/gpu/kernel.go", "package gpu\n")
	writeTestFile(t, root, "cmd/runner/cuda_linux.go", "//go:build cuda\npackage main\nimport _ \"github.com/anthony-chaudhary/fak/internal/gpu\"\n")

	writeTestFile(t, root, "internal/assets/blob.txt", "hello\n")
	writeTestFile(t, root, "internal/loader/load.go", "package loader\nimport _ \"embed\"\n//go:embed ../assets/blob.txt\nvar blob string\n")

	writeTestFile(t, root, "internal/initpkg/reg.go", "package initpkg\nfunc init() {}\n")
	writeTestFile(t, root, "internal/dynpkg/dyn.go", "package dynpkg\n")
	writeTestFile(t, root, "cmd/dyn/main.go", "package main\nfunc main() { _ = MethodByName(\"internal/dynpkg\") }\nfunc MethodByName(s string) string { return s }\n")

	writeTestFile(t, root, "internal/surf/s.go", "package surf\n")
	writeTestFile(t, root, "Makefile", "test:\n\tgo test ./internal/surf/...\n")

	writeTestFile(t, root, "internal/dead/dead.go", "package dead\n")
	writeTestFile(t, root, "internal/dead/dead_test.go", "package dead\n")
	writeTestFile(t, root, "internal/architest/architest_test.go", "package architest\nvar tier = map[string]int{\n\t\"dead\": 1,\n}\n")
	writeTestFile(t, root, ".github/ci-fast-package-weights.json", "{\"packages\":{\"github.com/anthony-chaudhary/fak/internal/dead\":0.1}}\n")
	writeTestFile(t, root, "docs/old.md", "# Old\n")
	writeTestFile(t, root, "README.md", "See [old](docs/old.md).\n")

	t.Run("frozen_abi_blocked", func(t *testing.T) {
		res, err := CheckTargets(CheckOptions{Root: root}, []string{"internal/abi/v1.go"})
		if err != nil {
			t.Fatal(err)
		}
		if res[0].Verdict != VerdictBlocked || res[0].Tier != R2 || !hasTrap(res[0], TrapFrozenABI) {
			t.Fatalf("got %+v", res[0])
		}
	})

	t.Run("public_pkg_hold_with_auto_peer", func(t *testing.T) {
		res, err := CheckTargets(CheckOptions{Root: root}, []string{"pkg/sdk"})
		if err != nil {
			t.Fatal(err)
		}
		if res[0].Verdict != VerdictHold || !hasTrap(res[0], TrapPublicPkg) || len(res[0].Refs) == 0 {
			t.Fatalf("got %+v", res[0])
		}
	})

	t.Run("build_tag_import_hold", func(t *testing.T) {
		res, err := CheckTargets(CheckOptions{Root: root}, []string{"internal/gpu"})
		if err != nil {
			t.Fatal(err)
		}
		if res[0].Verdict != VerdictHold || !hasTrap(res[0], TrapBuildTag) {
			t.Fatalf("got %+v", res[0])
		}
	})

	t.Run("go_embed_hold", func(t *testing.T) {
		res, err := CheckTargets(CheckOptions{Root: root}, []string{"internal/assets/blob.txt"})
		if err != nil {
			t.Fatal(err)
		}
		if res[0].Verdict != VerdictHold || !hasTrap(res[0], TrapGoEmbed) {
			t.Fatalf("got %+v", res[0])
		}
	})

	t.Run("reflect_dispatch_init_and_method", func(t *testing.T) {
		res, err := CheckTargets(CheckOptions{Root: root}, []string{"internal/initpkg", "internal/dynpkg"})
		if err != nil {
			t.Fatal(err)
		}
		if res[0].Verdict != VerdictHold || !hasTrap(res[0], TrapReflectDispatch) {
			t.Fatalf("initpkg got %+v", res[0])
		}
		if res[1].Verdict != VerdictHold || !hasTrap(res[1], TrapReflectDispatch) {
			t.Fatalf("dynpkg got %+v", res[1])
		}
	})

	t.Run("surface_ref_hold", func(t *testing.T) {
		res, err := CheckTargets(CheckOptions{Root: root}, []string{"internal/surf"})
		if err != nil {
			t.Fatal(err)
		}
		if res[0].Verdict != VerdictHold || !hasTrap(res[0], TrapSurfaceRef) {
			t.Fatalf("got %+v", res[0])
		}
	})

	t.Run("allow_r1_with_companions", func(t *testing.T) {
		res, err := CheckTargets(CheckOptions{Root: root}, []string{"internal/dead"})
		if err != nil {
			t.Fatal(err)
		}
		if res[0].Verdict != VerdictAllowR1 || res[0].Tier != R1 {
			t.Fatalf("got %+v", res[0])
		}
		for _, ck := range []string{"architest_tier", "package_weight", "paired_test"} {
			if !hasCompanion(res[0], ck) {
				t.Fatalf("missing companion %s in %+v", ck, res[0].Companions)
			}
		}
	})

	t.Run("allow_r0_doc_with_markdown_companion", func(t *testing.T) {
		res, err := CheckTargets(CheckOptions{Root: root}, []string{"docs/old.md"})
		if err != nil {
			t.Fatal(err)
		}
		if res[0].Verdict != VerdictAllowR0 || res[0].Tier != R0 {
			t.Fatalf("got %+v", res[0])
		}
		if !hasCompanion(res[0], "markdown_link") {
			t.Fatalf("missing markdown_link companion in %+v", res[0].Companions)
		}
	})
}
