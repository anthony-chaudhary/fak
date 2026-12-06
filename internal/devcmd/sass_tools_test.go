package devcmd

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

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
			ticket: "TICKET-05",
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
