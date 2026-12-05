package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/codetools"
	"github.com/anthony-chaudhary/fak/internal/vdso"
)

func TestToolErrorsTelemetryOnFakArm(t *testing.T) {
	t.Run("engine_error_and_kernel_deny_increment_tool_errors", func(t *testing.T) {
		root, _ := seedCodeToolFixture(t)
		vdso.Default.BumpWorld()
		catalog, err := ArmCodeTools(root)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(DisarmCodeTools)

		escape := filepath.Join(filepath.Dir(root), "outside.txt")
		p := &literalCASPlanner{script: []codeToolScript{
			{codetools.ToolRead, `{"file_path":"does-not-exist.txt"}`},
			{codetools.ToolRead, `{"file_path":` + mustJSON(t, escape) + `}`},
		}}
		metrics, err := RunArm(context.Background(), p, "read missing and escaping", true, 5, nil, WithToolCatalog(catalog))
		if err != nil {
			t.Fatal(err)
		}
		if metrics.ToolErrors != 2 {
			t.Fatalf("ToolErrors = %d, want 2 (1 engine NOT_FOUND + 1 kernel PATH_ESCAPE deny)", metrics.ToolErrors)
		}
		if metrics.Denies != 1 {
			t.Fatalf("Denies = %d, want 1", metrics.Denies)
		}
	})

	t.Run("batch_read_binds_cas_and_edit_conflict_increments_tool_errors", func(t *testing.T) {
		root := t.TempDir()
		if err := os.WriteFile(filepath.Join(root, "a.txt"), []byte("alpha\nbeta\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, "b.txt"), []byte("one\ntwo\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		vdso.Default.BumpWorld()
		catalog, err := ArmCodeTools(root)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(DisarmCodeTools)

		p := &literalCASPlanner{script: []codeToolScript{
			{codetools.ToolRead, `{"file_paths":["a.txt","b.txt"]}`},
			{codetools.ToolEdit, `{"file_path":"b.txt","old_string":"nonexistent","new_string":"two"}`},
			{codetools.ToolEdit, `{"file_path":"b.txt","old_string":"two","new_string":"TWO"}`},
		}}
		metrics, err := RunArm(context.Background(), p, "batch read then edit", true, 6, nil, WithToolCatalog(catalog))
		if err != nil {
			t.Fatal(err)
		}
		if metrics.ToolErrors != 1 {
			t.Fatalf("ToolErrors = %d, want 1 (EDIT_CONFLICT)", metrics.ToolErrors)
		}
		got, err := os.ReadFile(filepath.Join(root, "b.txt"))
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != "one\nTWO\n" {
			t.Fatalf("b.txt = %q, want %q", string(got), "one\\nTWO\\n")
		}
		var sawConflict bool
		for _, m := range p.messages {
			if m.Role == RoleTool && m.Name == codetools.ToolEdit {
				var payload struct {
					Error struct {
						Code string `json:"code"`
					} `json:"error"`
				}
				if json.Unmarshal([]byte(m.Content), &payload) == nil && payload.Error.Code == codetools.CodeEditConflict {
					sawConflict = true
				}
			}
		}
		if !sawConflict {
			t.Fatalf("expected EDIT_CONFLICT tool_result in messages")
		}
	})

	t.Run("predispatch_unknown_tool_increments_tool_errors", func(t *testing.T) {
		root, _ := seedCodeToolFixture(t)
		vdso.Default.BumpWorld()
		catalog, err := ArmCodeTools(root)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(DisarmCodeTools)

		p := &literalCASPlanner{script: []codeToolScript{
			{"InventedTool", `{"x":1}`},
		}}
		metrics, err := RunArm(context.Background(), p, "call unknown tool", true, 4, nil, WithToolCatalog(catalog))
		if err != nil {
			t.Fatal(err)
		}
		if metrics.ToolErrors < 1 {
			t.Fatalf("ToolErrors = %d, want >= 1 for pre-dispatch unknown-tool refusal", metrics.ToolErrors)
		}
	})
}
