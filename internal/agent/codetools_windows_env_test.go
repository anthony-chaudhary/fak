//go:build windows

package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/codetools"
)

func TestArmedBashPreservesAndFallsBackWindowsGoCacheAndLocalAppData(t *testing.T) {
	t.Run("preserves_localappdata_and_sets_gocache_for_chained_commands", func(t *testing.T) {
		root := t.TempDir()
		localAppData := filepath.Join(t.TempDir(), "localappdata")
		t.Setenv("LOCALAPPDATA", localAppData)
		t.Setenv("GOCACHE", "")

		command := "cd . && echo %GOCACHE%^|%LOCALAPPDATA%>env.txt"
		runCodeToolLoop(t, root, []codeToolScript{
			{tool: codetools.ToolBash, args: `{"command":` + mustJSON(t, command) + `,"cwd":"."}`},
		})

		raw, err := os.ReadFile(filepath.Join(root, "env.txt"))
		if err != nil {
			t.Fatalf("read env.txt: %v", err)
		}
		parts := strings.SplitN(strings.TrimSpace(string(raw)), "|", 2)
		if len(parts) != 2 {
			t.Fatalf("unexpected env.txt %q", string(raw))
		}
		wantCache := filepath.Join(localAppData, "go-build")
		if !strings.EqualFold(filepath.Clean(parts[0]), filepath.Clean(wantCache)) {
			t.Fatalf("GOCACHE = %q, want %q", parts[0], wantCache)
		}
		if !strings.EqualFold(filepath.Clean(parts[1]), filepath.Clean(localAppData)) {
			t.Fatalf("LOCALAPPDATA = %q, want %q", parts[1], localAppData)
		}
	})

	t.Run("falls_back_to_writable_workspace_dirs_when_unset", func(t *testing.T) {
		root := t.TempDir()
		t.Setenv("LOCALAPPDATA", "")
		t.Setenv("GOCACHE", "")
		t.Setenv("USERPROFILE", "")

		command := "cd . && echo %GOCACHE%^|%LOCALAPPDATA%>env.txt && go env GOCACHE>gocache.txt"
		runCodeToolLoop(t, root, []codeToolScript{
			{tool: codetools.ToolBash, args: `{"command":` + mustJSON(t, command) + `,"cwd":"."}`},
		})

		raw, err := os.ReadFile(filepath.Join(root, "env.txt"))
		if err != nil {
			t.Fatalf("read env.txt: %v", err)
		}
		parts := strings.SplitN(strings.TrimSpace(string(raw)), "|", 2)
		if len(parts) != 2 {
			t.Fatalf("unexpected env.txt %q", string(raw))
		}
		wantCache := filepath.Join(root, "_scratch", "gocache")
		wantLocal := filepath.Join(root, "_scratch", "localappdata")
		if !strings.EqualFold(filepath.Clean(parts[0]), filepath.Clean(wantCache)) {
			t.Fatalf("GOCACHE = %q, want %q", parts[0], wantCache)
		}
		if !strings.EqualFold(filepath.Clean(parts[1]), filepath.Clean(wantLocal)) {
			t.Fatalf("LOCALAPPDATA = %q, want %q", parts[1], wantLocal)
		}
		goEnvOut, err := os.ReadFile(filepath.Join(root, "gocache.txt"))
		if err != nil {
			t.Fatalf("read gocache.txt: %v", err)
		}
		if !strings.EqualFold(filepath.Clean(strings.TrimSpace(string(goEnvOut))), filepath.Clean(wantCache)) {
			t.Fatalf("go env GOCACHE = %q, want %q", strings.TrimSpace(string(goEnvOut)), wantCache)
		}
	})
}
