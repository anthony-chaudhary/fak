package skillenv

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestFrontmatterLintClassification(t *testing.T) {
	root := t.TempDir()
	writeSkill := func(name, content string) {
		dir := filepath.Join(root, ".claude", "skills", name)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "SKILL.md"), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	writeSkill("safe-rw", "---\nname: safe-rw\ndescription: rw\nallowed-tools: Read, Edit, Bash\n---\nbody\n")
	writeSkill("acked-ro", "---\nname: acked-ro\ndescription: ro\nallowed-tools: Read, Grep\nmetadata:\n  opencode: claude-only\n---\nbody\n")
	writeSkill("unacked-gated", "---\nname: unacked-gated\ndescription: gated\ndisable-model-invocation: true\n---\nbody\n")

	var stdout, stderr bytes.Buffer
	code := RunFrontmatterLint(&stdout, &stderr, []string{"--workspace", root, "--check", "--json"}, root)
	if code != 1 {
		t.Fatalf("code = %d, want 1", code)
	}
	var rep FrontmatterReport
	if err := json.Unmarshal(stdout.Bytes(), &rep); err != nil {
		t.Fatalf("json decode: %v", err)
	}
	if rep.NSkills != 3 || rep.NLoadBearing != 2 || rep.NAcknowledged != 1 || rep.NFlagged != 1 {
		t.Fatalf("unexpected counts: %+v", rep)
	}
	if len(rep.Flagged) != 1 || rep.Flagged[0].Name != "unacked-gated" {
		t.Fatalf("unexpected flagged: %+v", rep.Flagged)
	}
}
