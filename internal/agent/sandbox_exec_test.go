package agent

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestGetSandboxWorkspaceFallsBackToArmedCodeToolsAndEnv(t *testing.T) {
	SetActiveSandbox(nil)
	SetSandboxWorkspace("")
	DisarmCodeTools()
	t.Cleanup(func() {
		SetActiveSandbox(nil)
		SetSandboxWorkspace("")
		DisarmCodeTools()
	})

	envRoot := t.TempDir()
	t.Setenv("FAK_WORKSPACE", "")
	t.Setenv("FAK_WORKSPACE_ROOT", envRoot)
	if got := GetSandboxWorkspace(); filepath.Clean(got) != filepath.Clean(envRoot) {
		t.Fatalf("GetSandboxWorkspace() = %q, want %q", got, envRoot)
	}

	codeRoot := t.TempDir()
	if _, err := ArmCodeTools(codeRoot); err != nil {
		t.Fatalf("ArmCodeTools: %v", err)
	}
	if got := GetSandboxWorkspace(); filepath.Clean(got) != filepath.Clean(codeRoot) {
		t.Fatalf("GetSandboxWorkspace() with armed codetools = %q, want %q", got, codeRoot)
	}
}

func TestHandleSandboxExecResolvesWorkspaceCWD(t *testing.T) {
	SetActiveSandbox(nil)
	ws := t.TempDir()
	sub := filepath.Join(ws, "internal", "engine")
	if err := os.MkdirAll(sub, 0o755); err != nil {
		t.Fatalf("MkdirAll: %v", err)
	}
	SetSandboxWorkspace(ws)
	t.Cleanup(func() {
		SetActiveSandbox(nil)
		SetSandboxWorkspace("")
	})
	t.Setenv("FAK_SANDBOX_TIER", "l1")

	pwdCmd := "pwd"
	if runtime.GOOS == "windows" {
		pwdCmd = "cmd.exe /c cd"
	}

	for _, tc := range []struct {
		name string
		cwd  string
		want string
	}{
		{name: "default_empty", cwd: "", want: filepath.Clean(ws)},
		{name: "workspace_alias", cwd: "/workspace", want: filepath.Clean(ws)},
		{name: "workspace_sub_alias", cwd: "/workspace/internal/engine", want: filepath.Clean(sub)},
		{name: "relative_sub", cwd: "internal/engine", want: filepath.Clean(sub)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res, err := handleSandboxExec(context.Background(), map[string]any{
				"command": pwdCmd,
				"cwd":     tc.cwd,
			})
			if err != nil {
				t.Fatalf("handleSandboxExec(%q) err = %v", tc.cwd, err)
			}
			stdout, _ := res["stdout"].(string)
			got := filepath.Clean(strings.TrimSpace(stdout))
			if !strings.EqualFold(got, tc.want) {
				t.Fatalf("stdout cwd = %q, want %q", got, tc.want)
			}
		})
	}
}
