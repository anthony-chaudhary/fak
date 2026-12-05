package agent

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/codetools"
)

func TestToolSchedulerParallelReadEffect(t *testing.T) {
	if _, err := ArmCodeTools(t.TempDir()); err != nil {
		t.Fatal(err)
	}
	defer DisarmCodeTools()
	if got := toolEffectFor(codetools.ToolRead); got != toolEffectSafe {
		t.Fatalf("armed Read effect = %v, want safe", got)
	}
	for _, tool := range []string{codetools.ToolWrite, codetools.ToolEdit, codetools.ToolBash} {
		if got := toolEffectFor(tool); got != toolEffectExclusive {
			t.Fatalf("%s effect = %v, want exclusive", tool, got)
		}
	}
	if m := metaFor(codetools.ToolRead); m["idempotentHint"] == "true" {
		t.Fatal("Read must stay out of the vDSO cache")
	}
}
