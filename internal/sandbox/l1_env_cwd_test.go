package sandbox

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestL1ResolveWorkingDir(t *testing.T) {
	ws := t.TempDir()
	sub := filepath.Join(ws, "internal", "engine")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}

	cases := []struct {
		name string
		raw  string
		want string
	}{
		{name: "empty", raw: "", want: filepath.Clean(ws)},
		{name: "dot", raw: ".", want: filepath.Clean(ws)},
		{name: "container_root", raw: "/workspace", want: filepath.Clean(ws)},
		{name: "container_root_slash", raw: "/workspace/", want: filepath.Clean(ws)},
		{name: "container_sub", raw: "/workspace/internal/engine", want: filepath.Clean(sub)},
		{name: "relative_sub", raw: "internal/engine", want: filepath.Clean(sub)},
		{name: "absolute_sub", raw: sub, want: filepath.Clean(sub)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := resolveL1WorkingDir(ws, tc.raw)
			if got != tc.want {
				t.Fatalf("resolveL1WorkingDir(%q, %q) = %q, want %q", ws, tc.raw, got, tc.want)
			}
		})
	}
}

func TestL1ExecuteResolvesWorkspaceRelativeCWDAndBlocksEscape(t *testing.T) {
	ws := t.TempDir()
	sub := filepath.Join(ws, "internal", "engine")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}

	inst, err := NewL1Provider().Create(context.Background(), Spec{
		Tier:         TierL1NativeOS,
		WorkspaceDir: ws,
		EgressPolicy: EgressBlocked,
		TimeoutMS:    10000,
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	defer inst.Close()

	pwdCmd := "pwd"
	if runtime.GOOS == "windows" {
		pwdCmd = "cmd.exe /c cd"
	}

	for _, tc := range []struct {
		name string
		cwd  string
		want string
	}{
		{name: "container_root", cwd: "/workspace", want: filepath.Clean(ws)},
		{name: "container_sub", cwd: "/workspace/internal/engine", want: filepath.Clean(sub)},
		{name: "relative_sub", cwd: "internal/engine", want: filepath.Clean(sub)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res, err := inst.Execute(context.Background(), ExecutionRequest{
				Command:    pwdCmd,
				WorkingDir: tc.cwd,
			})
			if err != nil {
				t.Fatalf("Execute(%q) failed: %v (stderr=%s)", tc.cwd, err, res.Stderr)
			}
			got := filepath.Clean(strings.TrimSpace(string(res.Stdout)))
			if !strings.EqualFold(got, tc.want) {
				t.Fatalf("cwd = %q, want %q", got, tc.want)
			}
		})
	}

	t.Run("relative_escape_denied", func(t *testing.T) {
		_, err := inst.Execute(context.Background(), ExecutionRequest{
			Command:    pwdCmd,
			WorkingDir: "../outside",
		})
		if err == nil || !IsSandboxError(err, ErrLanePathEscape) {
			t.Fatalf("expected ErrLanePathEscape, got %v", err)
		}
	})
}

func TestL1ChildEnvPropagatesAbsoluteGoCache(t *testing.T) {
	sharedCache := filepath.Join(t.TempDir(), "shared-gocache")
	t.Setenv("FAK_SHARED_GOCACHE", sharedCache)

	ws := t.TempDir()
	inst, err := NewL1Provider().Create(context.Background(), Spec{
		Tier:         TierL1NativeOS,
		WorkspaceDir: ws,
		EgressPolicy: EgressBlocked,
		TimeoutMS:    10000,
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	defer inst.Close()

	var req ExecutionRequest
	if runtime.GOOS == "windows" {
		req = ExecutionRequest{Command: "cmd.exe", Argv: []string{"/d", "/s", "/c", "set"}}
	} else {
		req = ExecutionRequest{Command: "env"}
	}

	t.Run("inherits_shared_gocache", func(t *testing.T) {
		res, err := inst.Execute(context.Background(), req)
		if err != nil {
			t.Fatalf("Execute failed: %v (stderr=%s)", err, res.Stderr)
		}
		envMap := parseEnvLines(string(res.Stdout))
		gotCache := envMap["GOCACHE"]
		if !filepath.IsAbs(gotCache) || !strings.EqualFold(filepath.Clean(gotCache), filepath.Clean(sharedCache)) {
			t.Fatalf("GOCACHE = %q, want %q", gotCache, sharedCache)
		}
		if runtime.GOOS == "windows" {
			if !filepath.IsAbs(envMap["LOCALAPPDATA"]) {
				t.Fatalf("LOCALAPPDATA = %q, want absolute path", envMap["LOCALAPPDATA"])
			}
			if !filepath.IsAbs(envMap["TEMP"]) {
				t.Fatalf("TEMP = %q, want absolute path", envMap["TEMP"])
			}
		}
	})

	t.Run("normalizes_relative_gocache", func(t *testing.T) {
		relReq := req
		relReq.Env = []string{"GOCACHE=.gocache"}
		res, err := inst.Execute(context.Background(), relReq)
		if err != nil {
			t.Fatalf("Execute failed: %v (stderr=%s)", err, res.Stderr)
		}
		envMap := parseEnvLines(string(res.Stdout))
		want := filepath.Join(ws, ".gocache")
		if !strings.EqualFold(filepath.Clean(envMap["GOCACHE"]), filepath.Clean(want)) {
			t.Fatalf("GOCACHE = %q, want %q", envMap["GOCACHE"], want)
		}
	})
}

func TestL1ExecuteGoTestInWorkspace(t *testing.T) {
	ws := t.TempDir()
	mod := "module example.com/sandboxprobe\n\ngo 1.22\n"
	src := "package sandboxprobe\n\nimport \"testing\"\n\nfunc TestOK(t *testing.T) {}\n"
	if err := os.WriteFile(filepath.Join(ws, "go.mod"), []byte(mod), 0o644); err != nil {
		t.Fatalf("WriteFile go.mod: %v", err)
	}
	if err := os.WriteFile(filepath.Join(ws, "probe_test.go"), []byte(src), 0o644); err != nil {
		t.Fatalf("WriteFile probe_test.go: %v", err)
	}

	inst, err := NewL1Provider().Create(context.Background(), Spec{
		Tier:             TierL1NativeOS,
		WorkspaceDir:     ws,
		EgressPolicy:     EgressBlocked,
		MemoryLimitBytes: 512 * 1024 * 1024,
		TimeoutMS:        60000,
	})
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	defer inst.Close()

	res, err := inst.Execute(context.Background(), ExecutionRequest{
		Command:    "go",
		Argv:       []string{"test", "-count=1", "./..."},
		WorkingDir: "/workspace",
	})
	if err != nil || res.ExitCode != 0 {
		t.Fatalf("go test inside L1 failed: err=%v exit=%d stdout=%s stderr=%s", err, res.ExitCode, res.Stdout, res.Stderr)
	}
}

func parseEnvLines(out string) map[string]string {
	m := make(map[string]string)
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		k, v, ok := strings.Cut(line, "=")
		if !ok || k == "" {
			continue
		}
		m[strings.ToUpper(k)] = v
	}
	return m
}
