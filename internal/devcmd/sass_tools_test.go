package devcmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/sassaudit"
	"github.com/anthony-chaudhary/fak/internal/computebuild"
)

func TestSASSCommandsHelpAndStubDispatch(t *testing.T) {
	for _, tc := range []struct {
		name   string
		fn     func(stdout, stderr *bytes.Buffer, argv []string) int
		ticket string
	}{
		{
			name: "sass-audit",
			fn: func(out, errB *bytes.Buffer, argv []string) int {
				return RunSASSAudit(out, errB, argv)
			},
		},
		{
			name: "sass-gen-tables",
			fn: func(out, errB *bytes.Buffer, argv []string) int {
				return RunSASSGenTables(out, errB, argv)
			},
			ticket: "TICKET-10",
		},
		{
			name: "sass-probe",
			fn: func(out, errB *bytes.Buffer, argv []string) int {
				return RunSASSProbe(out, errB, argv)
			},
			ticket: "TICKET-03",
		},
	} {
		t.Run(tc.name+"-help", func(t *testing.T) {
			var out, errB bytes.Buffer
			if code := tc.fn(&out, &errB, []string{"--help"}); code != 0 {
				t.Fatalf("code = %d, want 0", code)
			}
		})
		t.Run(tc.name+"-no-args-usage", func(t *testing.T) {
			var out, errB bytes.Buffer
			if code := tc.fn(&out, &errB, nil); code != 2 {
				t.Fatalf("code = %d, want 2", code)
			}
		})
		if tc.ticket != "" {
			t.Run(tc.name+"-json-stub", func(t *testing.T) {
				var out, errB bytes.Buffer
				if code := tc.fn(&out, &errB, []string{"--arch", "sm_120", "--json"}); code != 0 {
					t.Fatalf("code = %d, stderr=%q", code, errB.String())
				}
				var got sassStubResult
				if err := json.Unmarshal(out.Bytes(), &got); err != nil {
					t.Fatalf("unmarshal: %v", err)
				}
				if got.Command != tc.name || got.Arch != "sm_120" || got.Ticket != tc.ticket {
					t.Fatalf("got = %+v", got)
				}
			})
		}
	}
}

func TestSASSAuditPTXASLogAndToolCheck(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "ptxas.log")
	const sample = "ptxas info    : Compiling entry function '_Z3fooi' for 'sm_120'\n" +
		"ptxas info    : Function properties for _Z3fooi\n" +
		"    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n" +
		"ptxas info    : Used 32 registers, 4096 bytes smem, 352 bytes cmem[0]\n"
	if err := os.WriteFile(logPath, []byte(sample), 0644); err != nil {
		t.Fatal(err)
	}

	var out, errB bytes.Buffer
	if code := RunSASSAudit(&out, &errB, []string{"--ptxas-log", logPath, "--json"}); code != 0 {
		t.Fatalf("code = %d, stderr=%q", code, errB.String())
	}
	var report computebuild.PTXASLogReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if report.Counts.Entries != 1 || len(report.Entries) != 1 || report.Entries[0].Registers != 32 {
		t.Fatalf("report = %+v", report)
	}

	binDir := filepath.Join(dir, "bin")
	if err := os.MkdirAll(binDir, 0755); err != nil {
		t.Fatal(err)
	}
	suffix := ""
	if runtime.GOOS == "windows" {
		suffix = ".exe"
	}
	for _, name := range []string{"cuobjdump", "nvdisasm", "ptxas"} {
		if err := os.WriteFile(filepath.Join(binDir, name+suffix), []byte("stub"), 0755); err != nil {
			t.Fatal(err)
		}
	}
	orig := sassDiscoverToolchain
	t.Cleanup(func() { sassDiscoverToolchain = orig })
	sassDiscoverToolchain = func() (*computebuild.Toolchain, error) {
		return &computebuild.Toolchain{CUDAHome: dir}, nil
	}

	out.Reset()
	errB.Reset()
	if code := RunSASSGenTables(&out, &errB, []string{"--check-tools", "--json"}); code != 0 {
		t.Fatalf("check-tools code = %d, stderr=%q", code, errB.String())
	}
	if !strings.Contains(out.String(), "nvdisasm") || !strings.Contains(out.String(), "ptxas") {
		t.Fatalf("unexpected tool check output: %s", out.String())
	}
}

func TestRunSASSAuditCLI(t *testing.T) {
	dir := t.TempDir()

	cleanPath := filepath.Join(dir, "clean.sass")
	cleanBody := "Function : k_clean\n/*0000*/ LDG.E.128 R4, [R2.64] ;\n/*0010*/ FFMA R8, R4, R5, R8 ;\n/*0020*/ EXIT ;\n"
	if err := os.WriteFile(cleanPath, []byte(cleanBody), 0o644); err != nil {
		t.Fatal(err)
	}

	badPath := filepath.Join(dir, "bad.sass")
	badBody := "Function : k_hot\n/*0000*/ I2F.U64.RP R4, R2 ;\n/*0010*/ DADD R6, R4, R2 ;\n/*0020*/ STL [R1+0x0], R6 ;\n/*0030*/ EXIT ;\n"
	if err := os.WriteFile(badPath, []byte(badBody), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("clean_disasm_exit_0", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", cleanPath, "--json"})
		if code != 0 {
			t.Fatalf("code=%d stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}
		var rep sassaudit.AuditReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if rep.SchemaVersion != sassaudit.ReportSchemaVersion || !rep.Passed || rep.ErrorCount != 0 {
			t.Fatalf("unexpected report: %+v", rep)
		}
	})

	t.Run("defects_disasm_exit_1", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", badPath, "--json"})
		if code != 1 {
			t.Fatalf("code=%d want 1 stderr=%q", code, stderr.String())
		}
		var rep sassaudit.AuditReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if rep.Passed || rep.ErrorCount != 3 {
			t.Fatalf("expected 3 errors, got %+v", rep)
		}
	})

	t.Run("waivers_and_baseline_ratchet", func(t *testing.T) {
		basePath := filepath.Join(dir, "baseline.json")
		var stdout, stderr bytes.Buffer
		if code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", cleanPath, "--write-baseline", basePath}); code != 0 {
			t.Fatalf("write-baseline code=%d stderr=%q", code, stderr.String())
		}
		stdout.Reset()
		stderr.Reset()
		if code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", cleanPath, "--baseline", basePath}); code != 0 {
			t.Fatalf("baseline pass code=%d stderr=%q", code, stderr.String())
		}

		tightPath := filepath.Join(dir, "tight.json")
		if err := os.WriteFile(tightPath, []byte(`{"k_clean":{"kernel":"k_clean","max_regs":4,"max_insns":3}}`), 0o644); err != nil {
			t.Fatal(err)
		}
		stdout.Reset()
		stderr.Reset()
		if code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", cleanPath, "--baseline", tightPath}); code != 1 {
			t.Fatalf("tight baseline code=%d want 1 stdout=%q", code, stdout.String())
		}
		stdout.Reset()
		stderr.Reset()
		if code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", cleanPath, "--baseline", tightPath, "--max-reg-delta", "8"}); code != 0 {
			t.Fatalf("baseline with delta code=%d want 0 stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}

		waiversPath := filepath.Join(dir, "waivers.json")
		waivers := `[
			{"kernel":"k_hot","rule_id":"NO_I2F_U64_IN_HOT_DECODE","justification":"test-only waiver"},
			{"kernel":"k_hot","rule_id":"NO_FP64_PROMOTION","justification":"test-only waiver"},
			{"kernel":"k_hot","rule_id":"ZERO_LOCAL_SPILL_LDL_STL","justification":"test-only waiver"}
		]`
		if err := os.WriteFile(waiversPath, []byte(waivers), 0o644); err != nil {
			t.Fatal(err)
		}
		stdout.Reset()
		stderr.Reset()
		if code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", badPath, "--waivers", waiversPath}); code != 0 {
			t.Fatalf("waived bad disasm code=%d stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}
	})

	t.Run("hot_kernels_manifest", func(t *testing.T) {
		hotPath := filepath.Join(dir, "hot.txt")
		if err := os.WriteFile(hotPath, []byte("# comment\nk_clean\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		var stdout, stderr bytes.Buffer
		if code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", badPath, "--hot-kernels", hotPath, "--json"}); code != 0 {
			t.Fatalf("hot-kernels filtered code=%d stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}
		var rep sassaudit.AuditReport
		if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal: %v", err)
		}
		if len(rep.Kernels) != 0 || !rep.Passed {
			t.Fatalf("expected 0 kernels audited, got %+v", rep)
		}
	})

	t.Run("cubin_and_archive_mode_via_hook", func(t *testing.T) {
		orig := sassAuditDisassemble
		t.Cleanup(func() { sassAuditDisassemble = orig })
		var gotPath, gotArch string
		sassAuditDisassemble = func(path, arch string) (string, error) {
			gotPath = path
			gotArch = arch
			return cleanBody, nil
		}
		var stdout, stderr bytes.Buffer
		code := RunSASSAudit(&stdout, &stderr, []string{"--cubin", "kernel.cubin", "--arch", "sm_120"})
		if code != 0 || gotPath != "kernel.cubin" || gotArch != "sm_120" || !strings.Contains(stdout.String(), "sassaudit PASS:") {
			t.Fatalf("cubin mode failed: code=%d path=%q arch=%q stdout=%q stderr=%q", code, gotPath, gotArch, stdout.String(), stderr.String())
		}

		stdout.Reset()
		stderr.Reset()
		code = RunSASSAudit(&stdout, &stderr, []string{"--archive", "libfakcuda.a"})
		if code != 0 || gotPath != "libfakcuda.a" || !strings.Contains(stdout.String(), "sassaudit PASS:") {
			t.Fatalf("archive mode failed: code=%d path=%q stdout=%q stderr=%q", code, gotPath, stdout.String(), stderr.String())
		}
	})

	t.Run("corpus_baselines_flag", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		if code := RunSASSAudit(&stdout, &stderr, []string{"--disasm", cleanPath, "--corpus-baselines", "--arch", "sm_120"}); code != 0 {
			t.Fatalf("corpus baselines code=%d stderr=%q stdout=%q", code, stderr.String(), stdout.String())
		}
	})

	t.Run("usage_errors_exit_2", func(t *testing.T) {
		for _, argv := range [][]string{
			{"--arch", "sm_120"},
			{"--disasm", cleanPath, "--cubin", "kernel.cubin"},
			{"--disasm", cleanPath, "extra-arg"},
		} {
			var stdout, stderr bytes.Buffer
			if code := RunSASSAudit(&stdout, &stderr, argv); code != 2 {
				t.Fatalf("argv=%v code=%d want 2", argv, code)
			}
		}
	})
}
