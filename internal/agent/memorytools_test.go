package agent

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/refutil"
)

func TestMemoryToolsArmDisarm(t *testing.T) {
	DisarmMemoryTools()
	if cat := MemoryToolCatalog(); cat != nil {
		t.Fatalf("expected nil catalog when unarmed, got %v", cat)
	}
	if allow := memoryToolAllow(); allow != nil {
		t.Fatalf("expected nil allow when unarmed, got %v", allow)
	}
	if _, ok := memoryToolMeta(ToolMemoryList); ok {
		t.Fatalf("expected memoryToolMeta ok=false when unarmed")
	}

	gate := memoryToolGate{}
	if v := gate.Adjudicate(context.Background(), &abi.ToolCall{Tool: ToolMemoryList}); v.Kind != abi.VerdictDefer {
		t.Fatalf("expected VerdictDefer when unarmed, got %v", v.Kind)
	}

	root := t.TempDir()
	cat, err := ArmMemoryTools(root, "")
	if err != nil {
		t.Fatalf("ArmMemoryTools: %v", err)
	}
	t.Cleanup(DisarmMemoryTools)

	if len(cat) != 3 {
		t.Fatalf("catalog len = %d, want 3", len(cat))
	}
	allow := memoryToolAllow()
	if len(allow) != 3 {
		t.Fatalf("allow len = %d, want 3", len(allow))
	}
	for _, name := range allow {
		meta, ok := memoryToolMeta(name)
		if !ok || meta["readOnlyHint"] != "true" || meta["idempotentHint"] != "true" {
			t.Fatalf("unexpected meta for %s: %v (ok=%v)", name, meta, ok)
		}
		tc := &abi.ToolCall{Tool: name}
		v := gate.Adjudicate(context.Background(), tc)
		if v.Kind != abi.VerdictAllow || v.By != RungNameMemory || tc.Engine != EngineMemory {
			t.Fatalf("gate(%s) = (%v, %q, engine=%q)", name, v.Kind, v.By, tc.Engine)
		}
	}

	if v := gate.Adjudicate(context.Background(), &abi.ToolCall{Tool: "other_tool"}); v.Kind != abi.VerdictDefer {
		t.Fatalf("expected VerdictDefer for unknown tool, got %v", v.Kind)
	}
}

func TestMemoryToolsSyscall(t *testing.T) {
	root := t.TempDir()
	memDir := filepath.Join(root, ".fak", "memory")
	if err := os.MkdirAll(memDir, 0o755); err != nil {
		t.Fatal(err)
	}

	indexContent := `# Memory Index

- [Architecture Notes](arch.md)
- [Runbook](runbook.md)
`
	if err := os.WriteFile(filepath.Join(memDir, "MEMORY.md"), []byte(indexContent), 0o644); err != nil {
		t.Fatal(err)
	}

	archContent := `---
name: arch
description: Kernel and MMU design notes
metadata:
  type: reference
---

# Kernel Architecture
## Memory Subsystem
Line 3
Line 4
Line 5
Line 6
`
	if err := os.WriteFile(filepath.Join(memDir, "arch.md"), []byte(archContent), 0o644); err != nil {
		t.Fatal(err)
	}

	runbookContent := `---
name: runbook
description: Deployment and verification steps
metadata:
  type: project
---

# Verification Runbook
Run fak validate before landing changes to main.
`
	if err := os.WriteFile(filepath.Join(memDir, "runbook.md"), []byte(runbookContent), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Cleanup(func() {
		DisarmMemoryTools()
		SetConfiguredPosture(adjudicator.PostureDefaultOpen)
		Configure()
	})

	if _, err := ArmMemoryTools(root, ""); err != nil {
		t.Fatalf("ArmMemoryTools: %v", err)
	}
	SetConfiguredPosture(adjudicator.PostureDefaultOpen)
	Configure()

	ctx := context.Background()
	k := kernel.New("localtools")

	callTool := func(tool, argsJSON string) (*abi.Result, abi.Verdict, map[string]any) {
		t.Helper()
		ref := putBytes(ctx, []byte(argsJSON))
		tc := &abi.ToolCall{Tool: tool, Args: ref}
		res, verdict := k.Syscall(ctx, tc)
		body := refutil.Bytes(ctx, res.Payload)
		var out map[string]any
		if err := json.Unmarshal(body, &out); err != nil {
			t.Fatalf("unmarshal %s output (%s): %v", tool, string(body), err)
		}
		return res, verdict, out
	}

	resList, vList, outList := callTool(ToolMemoryList, `{}`)
	if vList.Kind != abi.VerdictAllow || vList.By != RungNameMemory {
		t.Fatalf("memory_list verdict = (%v, %q)", vList.Kind, vList.By)
	}
	if resList.Status != abi.StatusOK {
		t.Fatalf("memory_list status = %v, out=%v", resList.Status, outList)
	}
	if int(outList["count"].(float64)) != 2 {
		t.Fatalf("memory_list count = %v, want 2", outList["count"])
	}
	notesRaw, _ := json.Marshal(outList["notes"])
	if !strings.Contains(string(notesRaw), "arch.md") || !strings.Contains(string(notesRaw), "# Kernel Architecture") {
		t.Fatalf("memory_list missing expected note/heading: %s", string(notesRaw))
	}

	resSearch, vSearch, outSearch := callTool(ToolMemorySearch, `{"query":"Kernel Subsystem","limit":1}`)
	if vSearch.Kind != abi.VerdictAllow || resSearch.Status != abi.StatusOK {
		t.Fatalf("memory_search failed: verdict=%v status=%v out=%v", vSearch.Kind, resSearch.Status, outSearch)
	}
	if int(outSearch["count"].(float64)) != 1 {
		t.Fatalf("memory_search count = %v, want 1", outSearch["count"])
	}
	matchesRaw, _ := json.Marshal(outSearch["matches"])
	if !strings.Contains(string(matchesRaw), "arch.md") {
		t.Fatalf("memory_search expected arch.md match, got %s", string(matchesRaw))
	}

	resEmptySearch, _, _ := callTool(ToolMemorySearch, `{"query":""}`)
	if resEmptySearch.Status != abi.StatusError {
		t.Fatalf("expected error status on empty search query, got %v", resEmptySearch.Status)
	}

	resRead, vRead, outRead := callTool(ToolMemoryRead, `{"name":"arch.md","offset":2,"limit":2}`)
	if vRead.Kind != abi.VerdictAllow || resRead.Status != abi.StatusOK {
		t.Fatalf("memory_read failed: verdict=%v status=%v out=%v", vRead.Kind, resRead.Status, outRead)
	}
	if outRead["truncated"] != true {
		t.Fatalf("expected truncated=true, got %v", outRead["truncated"])
	}
	content, _ := outRead["content"].(string)
	if !strings.Contains(content, "## Memory Subsystem") || !strings.Contains(content, "Line 3") || strings.Contains(content, "Line 4") {
		t.Fatalf("unexpected bounded content: %q", content)
	}

	resReadMissing, _, _ := callTool(ToolMemoryRead, `{"name":"../escape.md"}`)
	if resReadMissing.Status != abi.StatusError {
		t.Fatalf("expected error status on path traversal, got %v", resReadMissing.Status)
	}
}
