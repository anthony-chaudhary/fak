package agentswarm

import (
	"context"
	"testing"
)

func TestRunDeterministic(t *testing.T) {
	rec, err := Run(context.Background(), Config{
		Model:   DefaultModel,
		Harness: DefaultHarness,
	})
	if err != nil {
		t.Fatalf("Run failed: %v", err)
	}
	if rec.Schema != Schema {
		t.Fatalf("Schema = %q, want %q", rec.Schema, Schema)
	}
	if !rec.AllPassed || rec.Passed != 7 || rec.Total != 7 {
		t.Fatalf("expected 7/7 passing scenarios, got %d/%d: %+v", rec.Passed, rec.Total, rec.Scenarios)
	}
}
