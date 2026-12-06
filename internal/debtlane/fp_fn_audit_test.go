package debtlane

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestModelHardcodingFalsePositivesAndTruePositives(t *testing.T) {
	t.Run("coherence_identifiers_and_messages_not_flagged", func(t *testing.T) {
		tmp := t.TempDir()
		pkgDir := filepath.Join(tmp, "internal", "ctxmmu")
		if err := os.MkdirAll(pkgDir, 0o755); err != nil {
			t.Fatal(err)
		}
		src := `package ctxmmu

import "errors"

var ErrBlockIncoherent = errors.New("ctxmmu: physical block coherence check failed")

type CoherentUMA struct {
	CoherentUMA bool ` + "`json:\"coherent_uma\"`" + `
}

func VerifyCoherence() error {
	msg := "incoherent physical block state"
	if msg == "coherent uma" {
		return nil
	}
	return ErrBlockIncoherent
}
`
		if err := os.WriteFile(filepath.Join(pkgDir, "checkpoint.go"), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		ev := inspectUnitEvidence(pkgDir, "ctxmmu", nil, nil, nil, nil, nil)
		if ev.ModelHardcodingCount != 0 || ev.HasModelHardcoding {
			t.Fatalf("expected 0 model hardcoding hits for coherence identifiers/messages, got %d (%v)", ev.ModelHardcodingCount, ev.ModularityIssues)
		}
	})

	t.Run("llama_timings_qwen_helpers_and_comments_not_flagged", func(t *testing.T) {
		tmp := t.TempDir()
		pkgDir := filepath.Join(tmp, "internal", "gateway")
		if err := os.MkdirAll(pkgDir, 0o755); err != nil {
			t.Fatal(err)
		}
		src := `package gateway

// qwen-3.8 deepseek-r1 llama-3.1 cohere mistral falcon glm-4 in comment
type llamaTimings struct {
	PromptN int ` + "`json:\"prompt_n\"`" + `
}

func parseLlamaTimings(b []byte) (llamaTimings, bool) {
	return llamaTimings{PromptN: len(b)}, len(b) > 0
}

type QwenAmplificationPolicy struct {
	Enabled bool
}

func CanonicalizeQwenFragments(items []string) []string {
	return items
}

func AssessQwenEmptyUsage(n int) bool {
	return n == 0
}
`
		if err := os.WriteFile(filepath.Join(pkgDir, "timings.go"), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		ev := inspectUnitEvidence(pkgDir, "gateway", nil, nil, nil, nil, nil)
		if ev.ModelHardcodingCount != 0 || ev.HasModelHardcoding {
			t.Fatalf("expected 0 model hardcoding hits for llamaTimings/Qwen helpers/comments, got %d (%v)", ev.ModelHardcodingCount, ev.ModularityIssues)
		}
	})

	t.Run("hardcoded_model_literals_and_routing_checks_flagged", func(t *testing.T) {
		tmp := t.TempDir()
		pkgDir := filepath.Join(tmp, "internal", "router")
		if err := os.MkdirAll(pkgDir, 0o755); err != nil {
			t.Fatal(err)
		}
		src := `package router

import "strings"

func pickBackend(model string) string {
	switch {
	case strings.Contains(model, "qwen3.8-32b"):
		return "a"
	case strings.Contains(model, "deepseek-r1"):
		return "b"
	case strings.Contains(model, "llama-3.1-8b"):
		return "c"
	case strings.Contains(model, "glm-4"):
		return "d"
	case strings.Contains(model, "cohere-command-r"):
		return "e"
	case strings.Contains(model, "mistral-7b"):
		return "f"
	case strings.Contains(model, "falcon-40b"):
		return "g"
	case model == "qwen-2.5-7b":
		return "h"
	default:
		return "z"
	}
}
`
		if err := os.WriteFile(filepath.Join(pkgDir, "route.go"), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
		ev := inspectUnitEvidence(pkgDir, "router", nil, nil, nil, nil, nil)
		if ev.ModelHardcodingCount != 8 || !ev.HasModelHardcoding || !ev.ModularityDeficit {
			t.Fatalf("expected 8 model hardcoding hits, got %d (has=%v deficit=%v issues=%v)",
				ev.ModelHardcodingCount, ev.HasModelHardcoding, ev.ModularityDeficit, ev.ModularityIssues)
		}
	})
}

func TestCmdAndToolsGodFileGodFuncAndModelHardcoding(t *testing.T) {
	buildHeavyGo := func(pkg string) string {
		var b strings.Builder
		b.WriteString("package " + pkg + "\n\n")
		b.WriteString("const pinned = \"qwen3.8-32b\"\n\n")
		b.WriteString("func GiantEntry() int {\n\tx := 0\n")
		for i := 0; i < 210; i++ {
			b.WriteString("\tx++\n")
		}
		b.WriteString("\treturn x\n}\n\n")
		for i := 0; i < 1350; i++ {
			b.WriteString("var _ = 1\n")
		}
		return b.String()
	}

	tmp := t.TempDir()
	cmdDir := filepath.Join(tmp, "cmd", "bigcmd")
	if err := os.MkdirAll(cmdDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cmdDir, "main.go"), []byte(buildHeavyGo("main")), 0o644); err != nil {
		t.Fatal(err)
	}
	cmdEv, _ := inspectCmdEvidence(cmdDir, filepath.Join("cmd", "bigcmd"), "cmd_bigcmd")
	if cmdEv.GodFilesCount != 1 || cmdEv.GodFuncsCount != 1 || cmdEv.ModelHardcodingCount != 1 || !cmdEv.ModularityDeficit {
		t.Fatalf("expected cmd god_file/god_func/model_hardcoding, got files=%d funcs=%d model=%d deficit=%v issues=%v",
			cmdEv.GodFilesCount, cmdEv.GodFuncsCount, cmdEv.ModelHardcodingCount, cmdEv.ModularityDeficit, cmdEv.ModularityIssues)
	}

	toolsDir := filepath.Join(tmp, "tools")
	toolSub := filepath.Join(toolsDir, "bigtool")
	if err := os.MkdirAll(toolSub, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(toolSub, "tool.go"), []byte(buildHeavyGo("bigtool")), 0o644); err != nil {
		t.Fatal(err)
	}
	toolEv, _ := inspectToolEvidence(toolsDir, "tools", "tools")
	if toolEv.GodFilesCount != 1 || toolEv.GodFuncsCount != 1 || toolEv.ModelHardcodingCount != 1 || !toolEv.ModularityDeficit {
		t.Fatalf("expected tools god_file/god_func/model_hardcoding, got files=%d funcs=%d model=%d deficit=%v issues=%v",
			toolEv.GodFilesCount, toolEv.GodFuncsCount, toolEv.ModelHardcodingCount, toolEv.ModularityDeficit, toolEv.ModularityIssues)
	}
}

func TestInspectGoASTDetectorsWalksSubdirsAndFlagsParseErrors(t *testing.T) {
	tmp := t.TempDir()
	unitDir := filepath.Join(tmp, "internal", "myunit")
	subDir := filepath.Join(unitDir, "sub")
	if err := os.MkdirAll(subDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(unitDir, "root.go"), []byte("package myunit\n\nfunc Root() int { return 1 }\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(subDir, "stub.go"), []byte("package sub\n\nfunc Todo() {\n\tpanic(\"not implemented\")\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(subDir, "sub_test.go"), []byte("package sub\n\nimport \"testing\"\n\nfunc TestEmpty(t *testing.T) {\n\t_ = 1\n}\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	var broken strings.Builder
	broken.WriteString("package sub\nfunc Broken( {\n")
	for i := 0; i < 1510; i++ {
		broken.WriteString("\n")
	}
	if err := os.WriteFile(filepath.Join(subDir, "broken.go"), []byte(broken.String()), 0o644); err != nil {
		t.Fatal(err)
	}

	ev := inspectUnitEvidence(unitDir, "myunit", nil, nil, nil, nil, nil)
	if ev.GodFilesCount != 1 {
		t.Fatalf("expected GodFilesCount == 1 even on unparseable >1500-line file, got %d", ev.GodFilesCount)
	}

	lane := &DebtLane{
		Lane:        "myunit",
		UnitOfWork:  filepath.Join("internal", "myunit"),
		Criticality: CriticalityEnabling,
		Evidence:    ev,
	}
	findings := inspectGoASTDetectors(lane, unitDir, SurfaceInternal)
	var sawStub, sawThin, sawParseErr bool
	for _, f := range findings {
		switch f.Dimension {
		case string(DimStubDebt):
			if strings.Contains(filepath.ToSlash(f.Path), "sub/stub.go") {
				sawStub = true
			}
		case string(DimThinTests):
			if strings.Contains(filepath.ToSlash(f.Path), "sub/sub_test.go") {
				sawThin = true
			}
		case string(DimCoverageDebt):
			if strings.Contains(filepath.ToSlash(f.Path), "sub/broken.go") && strings.Contains(f.Message, "unparseable Go file") {
				sawParseErr = true
			}
		}
	}
	if !sawStub || !sawThin || !sawParseErr {
		t.Fatalf("expected subdir stub=%v, thin=%v, parseErr=%v; got findings: %+v", sawStub, sawThin, sawParseErr, findings)
	}
}

func TestScanCoverageReceiptTracksExecutedDimensions(t *testing.T) {
	t.Run("on_disk_clean_scan_reports_all_standard_dimensions_executed", func(t *testing.T) {
		tmp := t.TempDir()
		pkgDir := filepath.Join(tmp, "internal", "cleanpkg")
		if err := os.MkdirAll(pkgDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(pkgDir, "clean.go"), []byte("package cleanpkg\n\nfunc Add(a, b int) int { return a + b }\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(pkgDir, "clean_test.go"), []byte("package cleanpkg\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) {\n\tif Add(1, 2) != 3 {\n\t\tt.Fatal(\"bad\")\n\t}\n}\n"), 0o644); err != nil {
			t.Fatal(err)
		}

		report, err := Scan(Options{WorkspaceRoot: tmp})
		if err != nil {
			t.Fatalf("Scan failed: %v", err)
		}
		if report.Coverage == nil {
			t.Fatal("expected non-nil Coverage")
		}
		if report.Coverage.ObservedDepth != len(StandardDetectorDimensions) {
			t.Fatalf("expected ObservedDepth == %d, got %d (gaps=%v)",
				len(StandardDetectorDimensions), report.Coverage.ObservedDepth, report.Coverage.Gaps)
		}
		if len(report.Coverage.Gaps) != 0 {
			t.Fatalf("expected 0 gaps on disk scan, got %v", report.Coverage.Gaps)
		}
	})

	t.Run("facts_only_scan_marks_ast_dimensions_skipped", func(t *testing.T) {
		report, err := Scan(Options{
			Facts: []DebtLane{
				{
					Lane:        "factlane",
					UnitOfWork:  "internal/factlane",
					Criticality: CriticalityStewardship,
					Maturity:    7.0,
					Evidence: Evidence{
						HasCode:        true,
						HasTests:       true,
						TestFilesCount: 1,
						Integrated:     true,
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("Scan failed: %v", err)
		}
		if report.Coverage == nil {
			t.Fatal("expected non-nil Coverage")
		}
		if report.Coverage.ObservedDepth != 9 {
			t.Fatalf("expected 9 evidence dimensions executed for facts-only scan, got %d (executed=%v)",
				report.Coverage.ObservedDepth, report.Coverage.ExecutedDimensions)
		}
		if len(report.Coverage.SkippedDimensions) != len(StandardDetectorDimensions)-9 {
			t.Fatalf("expected %d skipped AST dimensions, got %d (%v)",
				len(StandardDetectorDimensions)-9, len(report.Coverage.SkippedDimensions), report.Coverage.SkippedDimensions)
		}
	})
}
