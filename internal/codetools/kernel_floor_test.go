package codetools

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func TestFileAdmissionRefusesScriptExtensions(t *testing.T) {
	ts, root := newTestToolset(t)
	for i, ext := range []string{".bat", ".cmd", ".ps1", ".py", ".sh", ".PS1", ".PY"} {
		name := fmt.Sprintf("run_check_%d%s", i, ext)
		t.Run("Write_"+ext, func(t *testing.T) {
			out, bad := ts.write(context.Background(), argsOf(t, WriteArgs{
				FilePath: name,
				Content:  "echo hi\n",
				Mode:     "create",
			}))
			if !bad || errCode(t, out) != CodeFileAdmission {
				t.Fatalf("Write(%s) = %s (bad=%v), want %s", name, out, bad, CodeFileAdmission)
			}
			if _, err := os.Stat(filepath.Join(root, name)); !os.IsNotExist(err) {
				t.Fatalf("Write(%s) created file despite refusal", name)
			}
		})
		t.Run("Edit_"+ext, func(t *testing.T) {
			mustWrite(t, filepath.Join(root, name), "echo old\n")
			ver := observedVersion(t, ts, name)
			out, bad := ts.edit(context.Background(), argsOf(t, EditArgs{
				FilePath:        name,
				OldString:       "old",
				NewString:       "new",
				ExpectedVersion: ver,
			}))
			if !bad || errCode(t, out) != CodeFileAdmission {
				t.Fatalf("Edit(%s) = %s (bad=%v), want %s", name, out, bad, CodeFileAdmission)
			}
		})
	}
	if got := reasonFor(CodeFileAdmission); got != abi.ReasonPolicyBlock {
		t.Fatalf("reasonFor(CodeFileAdmission) = %v, want %v", got, abi.ReasonPolicyBlock)
	}
}

func TestNormalizeWindowsGoTestRunQuotes(t *testing.T) {
	cases := []struct {
		name     string
		in       string
		want     string
		wantWarn bool
	}{
		{
			name:     "space_sep",
			in:       "go test -run '^TestFoo$' ./...",
			want:     `go test -run "^TestFoo$" ./...`,
			wantWarn: true,
		},
		{
			name:     "equals_sep",
			in:       "go.exe test -v -run='^TestBar|TestBaz$' ./internal/codetools",
			want:     `go.exe test -v -run="^TestBar|TestBaz$" ./internal/codetools`,
			wantWarn: true,
		},
		{
			name:     "already_double_quoted",
			in:       `go test -run "^TestFoo$" ./...`,
			want:     `go test -run "^TestFoo$" ./...`,
			wantWarn: false,
		},
		{
			name:     "non_go_test",
			in:       "git log -n 1 --grep='^fix'",
			want:     "git log -n 1 --grep='^fix'",
			wantWarn: false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, warned := normalizeWindowsGoTestRunQuotes(tc.in)
			if got != tc.want || warned != tc.wantWarn {
				t.Fatalf("normalizeWindowsGoTestRunQuotes(%q) = (%q, %v), want (%q, %v)", tc.in, got, warned, tc.want, tc.wantWarn)
			}
		})
	}
}

func TestBashNormalizesSingleQuotedGoTestRunOnWindows(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows cmd.exe quoting only")
	}
	ts, _ := newTestToolset(t)
	out, bad := ts.bash(context.Background(), argsOf(t, BashArgs{
		Command: "go test -run '^TestDoesNotExist$' -h",
	}))
	if bad {
		t.Fatalf("bash failed: %s", out)
	}
	got := decodeResult(t, out)
	stderr, _ := got["stderr"].(string)
	if !strings.Contains(stderr, "normalized single-quoted go test -run") {
		t.Fatalf("stderr = %q, want normalization note", stderr)
	}
}

func TestCommentHygieneWarningsOnTestFiles(t *testing.T) {
	ts, root := newTestToolset(t)

	t.Run("Write_test_with_prose_comment_warns_non_blocking", func(t *testing.T) {
		out, bad := ts.write(context.Background(), argsOf(t, WriteArgs{
			FilePath: "sample_test.go",
			Content:  "package p\n\nimport \"testing\"\n\nfunc TestX(t *testing.T) {\n\t// explanatory prose\n}\n",
			Mode:     "create",
		}))
		if bad {
			t.Fatalf("Write failed: %s", out)
		}
		got := decodeResult(t, out)
		warnings, _ := got["warnings"].([]any)
		if !hasWarningPrefix(warnings, "comment_hygiene:") {
			t.Fatalf("warnings = %v, want comment_hygiene warning", warnings)
		}
	})

	t.Run("Write_test_with_directive_only_has_no_hygiene_warning", func(t *testing.T) {
		out, bad := ts.write(context.Background(), argsOf(t, WriteArgs{
			FilePath: "directive_test.go",
			Content:  "//go:build unit\n\npackage p\n\nimport \"testing\"\n\n// fak-test:runtime unit est=1s\nfunc TestY(t *testing.T) {}\n",
			Mode:     "create",
		}))
		if bad {
			t.Fatalf("Write failed: %s", out)
		}
		got := decodeResult(t, out)
		warnings, _ := got["warnings"].([]any)
		if hasWarningPrefix(warnings, "comment_hygiene:") {
			t.Fatalf("warnings = %v, unexpected comment_hygiene warning", warnings)
		}
	})

	t.Run("Edit_test_adding_prose_comment_warns", func(t *testing.T) {
		p := filepath.Join(root, "edit_test.go")
		mustWrite(t, p, "package p\n\nimport \"testing\"\n\nfunc TestZ(t *testing.T) {}\n")
		ver := observedVersion(t, ts, "edit_test.go")
		out, bad := ts.edit(context.Background(), argsOf(t, EditArgs{
			FilePath:        "edit_test.go",
			OldString:       "func TestZ(t *testing.T) {}",
			NewString:       "func TestZ(t *testing.T) {\n\t// added prose\n}",
			ExpectedVersion: ver,
		}))
		if bad {
			t.Fatalf("Edit failed: %s", out)
		}
		got := decodeResult(t, out)
		warnings, _ := got["warnings"].([]any)
		if !hasWarningPrefix(warnings, "comment_hygiene:") {
			t.Fatalf("warnings = %v, want comment_hygiene warning", warnings)
		}
	})

	t.Run("Write_non_test_go_with_comment_has_no_hygiene_warning", func(t *testing.T) {
		out, bad := ts.write(context.Background(), argsOf(t, WriteArgs{
			FilePath: "prod.go",
			Content:  "package p\n\n// normal doc comment\nfunc F() {}\n",
			Mode:     "create",
		}))
		if bad {
			t.Fatalf("Write failed: %s", out)
		}
		got := decodeResult(t, out)
		warnings, _ := got["warnings"].([]any)
		if hasWarningPrefix(warnings, "comment_hygiene:") {
			t.Fatalf("warnings = %v, unexpected comment_hygiene warning on non-test file", warnings)
		}
	})
}

func hasWarningPrefix(warnings []any, prefix string) bool {
	for _, w := range warnings {
		if s, ok := w.(string); ok && strings.HasPrefix(s, prefix) {
			return true
		}
	}
	return false
}
