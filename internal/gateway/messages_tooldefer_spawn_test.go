package gateway

import (
	"slices"
	"testing"
)

// TestDeferColdToolsNeverDefersSpawnTools proves the production hot set keeps the
// subagent and workflow spawners resident. A deferred Workflow, Agent or Skill is
// never loaded by a model that was told to use it, so the run makes zero spawn calls.
// A genuinely cold custom tool in the same request is still deferred.
func TestDeferColdToolsNeverDefersSpawnTools(t *testing.T) {
	body := []byte(`{"model":"claude-x","tools":[` +
		`{"name":"Agent","description":"spawn","input_schema":{"type":"object"}},` +
		`{"name":"Workflow","description":"run","input_schema":{"type":"object"}},` +
		`{"name":"Skill","description":"skill","input_schema":{"type":"object"}},` +
		`{"name":"mcp__fak__fak_index_docs","description":"cold","input_schema":{"type":"object"}}` +
		`],"messages":[{"role":"user","content":"hello"}]}`)
	res := deferColdToolsInBody(body, defaultHotToolSet, anthropicDecode)
	if !res.Changed {
		t.Fatalf("expected the cold custom tool to be deferred, got identity: %q", res.Reason)
	}
	for _, spawner := range []string{"Agent", "Workflow", "Skill"} {
		if slices.Contains(res.ColdNames, spawner) {
			t.Fatalf("spawn tool %q was deferred; cold names = %v", spawner, res.ColdNames)
		}
	}
	if !slices.Contains(res.ColdNames, "mcp__fak__fak_index_docs") {
		t.Fatalf("cold custom tool was not deferred; cold names = %v", res.ColdNames)
	}
}
