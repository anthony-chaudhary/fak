package main

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"
)

func TestApplyLeadingChdir(t *testing.T) {
	t.Run("space_form", func(t *testing.T) {
		var dirs []string
		got, err := applyLeadingChdir([]string{"fak", "-C", "/tmp/a", "status", "--json"}, func(d string) error {
			dirs = append(dirs, d)
			return nil
		})
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if !reflect.DeepEqual(dirs, []string{"/tmp/a"}) {
			t.Fatalf("dirs = %v, want [/tmp/a]", dirs)
		}
		if !reflect.DeepEqual(got, []string{"fak", "status", "--json"}) {
			t.Fatalf("args = %v", got)
		}
	})

	t.Run("equals_form_multiple", func(t *testing.T) {
		var dirs []string
		got, err := applyLeadingChdir([]string{"fak", "-C=/tmp/a", "-C", "/tmp/b", "help"}, func(d string) error {
			dirs = append(dirs, d)
			return nil
		})
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if !reflect.DeepEqual(dirs, []string{"/tmp/a", "/tmp/b"}) {
			t.Fatalf("dirs = %v", dirs)
		}
		if !reflect.DeepEqual(got, []string{"fak", "help"}) {
			t.Fatalf("args = %v", got)
		}
	})

	t.Run("no_trailing_verb", func(t *testing.T) {
		var dirs []string
		got, err := applyLeadingChdir([]string{"fak", "-C", "/tmp/a"}, func(d string) error {
			dirs = append(dirs, d)
			return nil
		})
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if !reflect.DeepEqual(dirs, []string{"/tmp/a"}) {
			t.Fatalf("dirs = %v, want [/tmp/a]", dirs)
		}
		if !reflect.DeepEqual(got, []string{"fak"}) {
			t.Fatalf("args = %v, want [fak]", got)
		}
	})

	t.Run("non_leading_preserved", func(t *testing.T) {
		var dirs []string
		got, err := applyLeadingChdir([]string{"fak", "status", "-C", "/tmp/a"}, func(d string) error {
			dirs = append(dirs, d)
			return nil
		})
		if err != nil {
			t.Fatalf("unexpected err: %v", err)
		}
		if len(dirs) != 0 {
			t.Fatalf("dirs = %v, want empty", dirs)
		}
		if !reflect.DeepEqual(got, []string{"fak", "status", "-C", "/tmp/a"}) {
			t.Fatalf("args = %v", got)
		}
	})

	t.Run("missing_and_invalid", func(t *testing.T) {
		for _, argv := range [][]string{
			{"fak", "-C"},
			{"fak", "-C", ""},
			{"fak", "-C="},
		} {
			if _, err := applyLeadingChdir(argv, func(string) error { return nil }); err == nil {
				t.Fatalf("expected error for %v", argv)
			}
		}
		wantErr := errors.New("no such dir")
		if _, err := applyLeadingChdir([]string{"fak", "-C", "/missing", "help"}, func(string) error { return wantErr }); !errors.Is(err, wantErr) {
			t.Fatalf("err = %v, want %v", err, wantErr)
		}
	})
}

func TestMainLeadingChdirSubprocess(t *testing.T) {
	binName := "fak-test-bin"
	if runtime.GOOS == "windows" {
		binName += ".exe"
	}
	binPath := filepath.Join(t.TempDir(), binName)
	build := exec.Command("go", "build", "-o", binPath, ".")
	if out, err := build.CombinedOutput(); err != nil {
		t.Fatalf("go build failed: %v\n%s", err, out)
	}

	targetDir := t.TempDir()
	subDir := filepath.Join(targetDir, "nested")
	if err := os.Mkdir(subDir, 0o755); err != nil {
		t.Fatalf("mkdir nested: %v", err)
	}
	for _, tc := range []struct {
		name string
		args []string
		want int
	}{
		{name: "space_form", args: []string{"-C", targetDir, "help"}, want: 0},
		{name: "equals_form", args: []string{"-C=" + targetDir, "help"}, want: 0},
		{name: "chained_relative", args: []string{"-C", targetDir, "-C", "nested", "help"}, want: 0},
		{name: "missing_dir", args: []string{"-C", filepath.Join(targetDir, "does-not-exist"), "help"}, want: 2},
		{name: "missing_arg", args: []string{"-C"}, want: 2},
		{name: "empty_equals", args: []string{"-C="}, want: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cmd := exec.Command(binPath, tc.args...)
			var stdout, stderr bytes.Buffer
			cmd.Stdout = &stdout
			cmd.Stderr = &stderr
			err := cmd.Run()
			code := 0
			if err != nil {
				var exitErr *exec.ExitError
				if !errors.As(err, &exitErr) {
					t.Fatalf("exec error: %v", err)
				}
				code = exitErr.ExitCode()
			}
			if code != tc.want {
				t.Fatalf("exit = %d, want %d; stdout=%q stderr=%q", code, tc.want, stdout.String(), stderr.String())
			}
			if tc.want == 2 && strings.TrimSpace(stderr.String()) == "" {
				t.Fatalf("expected stderr error message for exit 2")
			}
		})
	}
}
