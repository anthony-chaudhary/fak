package model

import (
	"encoding/json"
	"testing"
)

type stubCheckpointRunner struct {
	rep CheckpointToolReport
}

func (s stubCheckpointRunner) Run(req CheckpointToolRequest) (CheckpointToolReport, error) {
	return s.rep, nil
}

func TestExecuteCheckpointToolModesJSON(t *testing.T) {
	cases := []struct {
		name string
		req  CheckpointToolRequest
		rep  CheckpointToolReport
	}{
		{
			name: "verify",
			req:  CheckpointToolRequest{Mode: CheckpointModeVerify, CheckpointPath: "/models/qwen3.8.gguf", JSONOutput: true},
			rep:  CheckpointToolReport{Status: "ok", Verify: &CheckpointVerifyResult{Valid: true, Format: "gguf", TensorCount: 291}},
		},
		{
			name: "inspect",
			req:  CheckpointToolRequest{Mode: CheckpointModeInspect, CheckpointPath: "/models/qwen3.8.gguf", JSONOutput: true},
			rep:  CheckpointToolReport{Status: "ok", Inspect: &CheckpointInspectResult{Architecture: "qwen3", Layers: 36, HiddenSize: 4096, VocabSize: 151936, DType: "bf16", Parameters: 8_000_000_000}},
		},
		{
			name: "ppl",
			req:  CheckpointToolRequest{Mode: CheckpointModePPL, CheckpointPath: "/models/qwen3.8.gguf", JSONOutput: true},
			rep:  CheckpointToolReport{Status: "ok", PPL: &CheckpointPPLResult{Perplexity: 6.42, TokenCount: 2048, WindowSize: 512, Stride: 256}},
		},
		{
			name: "niah",
			req:  CheckpointToolRequest{Mode: CheckpointModeNIAH, CheckpointPath: "/models/qwen3.8.gguf", JSONOutput: true, Needle: "4291", HaystackTokens: 32768},
			rep:  CheckpointToolReport{Status: "ok", NIAH: &CheckpointNIAHResult{Found: true, RecallRate: 1.0, ContextLength: 32768, NeedleDepth: 0.5, LatencyMS: 185.2}},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			rep, raw, err := ExecuteCheckpointTool(tc.req, stubCheckpointRunner{rep: tc.rep})
			if err != nil {
				t.Fatalf("ExecuteCheckpointTool failed: %v", err)
			}
			if rep.SchemaVersion != CheckpointToolSchemaVersion || rep.Mode != tc.req.Mode {
				t.Fatalf("unexpected report header: %+v", rep)
			}
			var decoded map[string]any
			if err := json.Unmarshal(raw, &decoded); err != nil {
				t.Fatalf("invalid json output: %v", err)
			}
			if decoded["schema_version"] != CheckpointToolSchemaVersion || decoded["mode"] != string(tc.req.Mode) {
				t.Fatalf("unexpected json fields: %+v", decoded)
			}
		})
	}
}

func TestExecuteCheckpointToolValidation(t *testing.T) {
	if err := ValidateCheckpointToolRequest(CheckpointToolRequest{Mode: "bogus", CheckpointPath: "/a"}); err == nil {
		t.Fatal("expected error for unsupported mode")
	}
	if err := ValidateCheckpointToolRequest(CheckpointToolRequest{Mode: CheckpointModeNIAH, CheckpointPath: "/a", Needle: "x", HaystackTokens: 0}); err == nil {
		t.Fatal("expected error for non-positive haystack_tokens")
	}
	_, _, err := ExecuteCheckpointTool(
		CheckpointToolRequest{Mode: CheckpointModePPL, CheckpointPath: "/a"},
		stubCheckpointRunner{rep: CheckpointToolReport{Status: "ok"}},
	)
	if err == nil {
		t.Fatal("expected error for missing ppl payload")
	}
}
