package projectassets

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func guidanceFixture(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	write := func(rel, body string) {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("AGENTS.md", "# canonical\nSHARED-SEMANTIC-BODY\n")
	write(ManifestPath, `{"schema":"fak-project-assets/1","guidance":{"canonical":"AGENTS.md","adapters":{"gemini":{"path":"GEMINI.md","title":"Gemini","text":["## Gemini-only","- host rule"]}}}}`)
	return root
}

func guidanceStatus(t *testing.T, root string) string {
	t.Helper()
	rs, err := ParityGuidance(root)
	if err != nil || len(rs) != 1 {
		t.Fatalf("parity: %v %v", rs, err)
	}
	return rs[0].Status
}

func TestGuidanceGeminiAdapter(t *testing.T) {
	root := guidanceFixture(t)
	if s := guidanceStatus(t, root); s != "missing" {
		t.Fatalf("want missing, got %s", s)
	}
	if ch, err := SyncGuidance(root, false); err != nil || !ch {
		t.Fatalf("first sync: %v %v", ch, err)
	}
	path := filepath.Join(root, "GEMINI.md")
	first, _ := os.ReadFile(path)
	body := string(first)
	if !strings.HasPrefix(body, GuidanceMarker) || !strings.Contains(body, "sha256=") || !strings.Contains(body, "host rule") {
		t.Fatalf("adapter lacks marker/digest/host text:\n%s", body)
	}
	if strings.Contains(body, "SHARED-SEMANTIC-BODY") || !strings.Contains(body, "(AGENTS.md)") {
		t.Fatal("semantic body must be linked, not copied")
	}
	if ch, err := SyncGuidance(root, false); err != nil || ch {
		t.Fatalf("second sync must be a no-op: %v %v", ch, err)
	}
	if again, _ := os.ReadFile(path); string(again) != body {
		t.Fatal("second sync not byte-stable")
	}
	if s := guidanceStatus(t, root); s != "ok" {
		t.Fatalf("want ok, got %s", s)
	}

	// Mutation: parity is non-vacuous.
	if err := os.WriteFile(path, []byte(strings.Replace(body, "host rule", "tampered", 1)), 0o644); err != nil {
		t.Fatal(err)
	}
	if s := guidanceStatus(t, root); s != "drift" {
		t.Fatalf("mutation undetected: %s", s)
	}
	// Canonical change moves the digest, so the adapter drifts too.
	if _, err := SyncGuidance(root, false); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "AGENTS.md"), []byte("changed\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if s := guidanceStatus(t, root); s != "drift" {
		t.Fatalf("canonical change undetected: %s", s)
	}

	// Ownership: an unmarked user file is preserved.
	user := "my own gemini notes\n"
	if err := os.WriteFile(path, []byte(user), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := SyncGuidance(root, false); err == nil {
		t.Fatal("unmarked file must be refused")
	}
	if got, _ := os.ReadFile(path); string(got) != user {
		t.Fatal("unmarked file was modified")
	}
	if s := guidanceStatus(t, root); s != "unowned" {
		t.Fatalf("want unowned, got %s", s)
	}
}

// The repository's real GEMINI.md must be the projection of the real manifest.
func TestGuidanceRepoGeminiParity(t *testing.T) {
	root := filepath.Join("..", "..")
	rs, err := ParityGuidance(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, r := range rs {
		if r.Status != "ok" {
			t.Errorf("%s (%s): %s; run SyncGuidance", r.Path, r.Host, r.Status)
		}
	}
}
