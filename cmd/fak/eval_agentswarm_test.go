package main

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/eval/agentswarm"
)

func TestEvalAgentSwarmCLI(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runEvalAgentSwarm(&stdout, &stderr, []string{"--json"})
	if code != 0 {
		t.Fatalf("runEvalAgentSwarm exit = %d, stderr=%s", code, stderr.String())
	}
	var rec agentswarm.Receipt
	if err := json.Unmarshal(stdout.Bytes(), &rec); err != nil {
		t.Fatalf("unmarshal receipt: %v", err)
	}
	if rec.Schema != agentswarm.Schema || !rec.AllPassed || rec.Passed != 7 || rec.Total != 7 {
		t.Fatalf("unexpected receipt: %+v", rec)
	}
}
