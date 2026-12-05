package gateway

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestMemoryRun_codexBackendRendersFixture(t *testing.T) {
	home := t.TempDir()
	dir := filepath.Join(home, "memories")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "note.md"), []byte("# codex memory\nremember the cache prefix\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	res, err := (&Server{logf: func(string, ...any) {}}).memoryRun(context.Background(), MemoryRequest{
		Driver: "render", Intent: "codex memory", Backend: "codex", CodexHome: home,
	})
	if err != nil {
		t.Fatalf("memoryRun(codex): %v", err)
	}
	if res.Stats.Rendered == 0 {
		t.Fatalf("expected the codex fixture cell to render via the MCP path; got %d rendered", res.Stats.Rendered)
	}
}

func TestMemoryRun_codexEmptyHomeIsEmptyNotError(t *testing.T) {
	t.Setenv("CODEX_HOME", "")
	res, err := (&Server{logf: func(string, ...any) {}}).memoryRun(context.Background(), MemoryRequest{
		Driver: "render", Backend: "codex", CodexHome: "",
	})
	if err != nil {
		t.Fatalf("an unresolved codex home must not error: %v", err)
	}
	if res.Stats.Rendered != 0 {
		t.Fatalf("an empty codex corpus should render nothing; got %d", res.Stats.Rendered)
	}
}
