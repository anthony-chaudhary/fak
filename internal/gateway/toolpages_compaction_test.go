package gateway

import (
	"context"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func toolReq(defs ...[2]string) *agent.AnthropicMessagesRequest {
	req := &agent.AnthropicMessagesRequest{}
	for _, d := range defs {
		req.Tools = append(req.Tools, agent.ToolDef{
			Type: "function",
			Function: agent.ToolDefFunction{
				Name:        d[0],
				Description: d[0] + " tool",
				Parameters:  []byte(d[1]),
			},
		})
	}
	return req
}

func TestToolPages_ByteIdenticalAfterCompaction(t *testing.T) {
	ctx := context.Background()
	s := &Server{toolPages: ctxmmu.NewToolPageTable(ctxmmu.New())}

	readSchema := `{"type":"object","properties":{"path":{"type":"string"}}}`
	grepSchema := `{"type":"object","properties":{"pattern":{"type":"string"}}}`
	req := toolReq([2]string{"fak_read", readSchema}, [2]string{"grep_search", grepSchema})

	s.registerToolSchemaPages(req)
	if got := s.toolPages.Len(); got != 2 {
		t.Fatalf("catalog size after turn 1 = %d, want 2", got)
	}
	if hits := s.toolPages.DedupHits(); hits != 0 {
		t.Fatalf("DedupHits after first turn = %d, want 0", hits)
	}

	s.registerToolSchemaPages(req)
	if got := s.toolPages.Len(); got != 2 {
		t.Fatalf("re-advertising identical schemas grew the catalog to %d, want 2", got)
	}
	if hits := s.toolPages.DedupHits(); hits != 2 {
		t.Fatalf("DedupHits after re-advertising 2 tools = %d, want 2", hits)
	}

	hash := ctxmmu.ToolSchemaHash(canonicalToolSchemaBytes(req.Tools[0]))
	if !s.toolPages.Evict(ctx, hash) {
		t.Fatal("evict of the fak_read schema page must succeed with the blob CAS registered")
	}
	if s.toolPages.Resident(hash) {
		t.Fatal("an evicted schema page must not be resident")
	}
	if s.toolPages.Len() != 2 {
		t.Fatalf("eviction changed catalog membership (size %d, want 2): compaction must EVICT, never LOSE", s.toolPages.Len())
	}

	got, err := s.toolPages.Fault(ctx, hash)
	if err != nil {
		t.Fatalf("re-fault after compaction: %v", err)
	}
	want := canonicalToolSchemaBytes(req.Tools[0])
	if !strings.Contains(string(got), readSchema) || len(got) != len(want) {
		t.Fatalf("re-faulted schema not byte-identical:\n got %q\nwant %q", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("re-faulted schema differs at byte %d: %q vs %q", i, got, want)
		}
	}

	var b strings.Builder
	s.writeToolPageMetrics(&b)
	out := b.String()
	if !strings.Contains(out, "tool_schema_resident_bytes") {
		t.Errorf("/metrics missing tool_schema_resident_bytes row:\n%s", out)
	}
	if !strings.Contains(out, "fak_gateway_tool_page_dedup_hits_total 2") {
		t.Errorf("/metrics tool_page_dedup_hits_total row wrong (want 2):\n%s", out)
	}
}

func TestToolPages_CanonicalSchemaBytesStable(t *testing.T) {
	base := agent.ToolDef{Function: agent.ToolDefFunction{Name: "fak_read", Description: "read", Parameters: []byte(`{"a":1}`)}}
	same := agent.ToolDef{Function: agent.ToolDefFunction{Name: "fak_read", Description: "read", Parameters: []byte(`{"a":1}`)}}
	if ctxmmu.ToolSchemaHash(canonicalToolSchemaBytes(base)) != ctxmmu.ToolSchemaHash(canonicalToolSchemaBytes(same)) {
		t.Fatal("identical tool defs must hash identically")
	}
	v2 := agent.ToolDef{Function: agent.ToolDefFunction{Name: "fak_read", Description: "read", Parameters: []byte(`{"a":2}`)}}
	if ctxmmu.ToolSchemaHash(canonicalToolSchemaBytes(base)) == ctxmmu.ToolSchemaHash(canonicalToolSchemaBytes(v2)) {
		t.Fatal("two versions of one tool name must be two distinct pages")
	}
	if canonicalToolSchemaBytes(agent.ToolDef{}) != nil {
		t.Fatal("an empty tool def must yield no schema bytes")
	}
}
