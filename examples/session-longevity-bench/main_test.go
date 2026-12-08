package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCompareTranscripts(t *testing.T) {
	dir := t.TempDir()
	barePath := filepath.Join(dir, "bare.jsonl")
	fakPath := filepath.Join(dir, "fak.jsonl")

	bareJSONL := strings.Join([]string{
		`{"type":"assistant","message":{"stop_reason":"tool_use","usage":{"input_tokens":4000,"cache_creation_input_tokens":3000,"cache_read_input_tokens":0}}}`,
		`{"type":"assistant","message":{"stop_reason":"model_context_window_exceeded","usage":{"input_tokens":5000,"cache_creation_input_tokens":0,"cache_read_input_tokens":2000}}}`,
	}, "\n")
	fakJSONL := strings.Join([]string{
		`{"type":"assistant","message":{"stop_reason":"tool_use","usage":{"input_tokens":1200,"cache_creation_input_tokens":3000,"cache_read_input_tokens":6000}}}`,
		`{"type":"assistant","message":{"stop_reason":"tool_use","usage":{"input_tokens":1000,"cache_creation_input_tokens":0,"cache_read_input_tokens":9000}}}`,
		`{"type":"assistant","message":{"stop_reason":"end_turn","usage":{"input_tokens":800,"cache_creation_input_tokens":0,"cache_read_input_tokens":10000}}}`,
	}, "\n")

	if err := os.WriteFile(barePath, []byte(bareJSONL), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fakPath, []byte(fakJSONL), 0o644); err != nil {
		t.Fatal(err)
	}

	t.Run("dry-run prints commands", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		if code := run(nil, &out, &errBuf); code != 0 {
			t.Fatalf("dry-run exited %d: %s", code, errBuf.String())
		}
		if !strings.Contains(out.String(), "fak guard") {
			t.Fatalf("expected fak guard command in output: %s", out.String())
		}
	})

	t.Run("compare json computes turns and cache_read", func(t *testing.T) {
		var out, errBuf bytes.Buffer
		code := run([]string{"--compare", "--json", "--bare", barePath, "--fak", fakPath}, &out, &errBuf)
		if code != 0 {
			t.Fatalf("compare exited %d: %s", code, errBuf.String())
		}
		var rep ComparisonReport
		if err := json.Unmarshal(out.Bytes(), &rep); err != nil {
			t.Fatalf("unmarshal report: %v", err)
		}
		if rep.Bare.CompletedTurns != 2 || rep.Bare.TurnsToExhaustion == nil || *rep.Bare.TurnsToExhaustion != 2 {
			t.Fatalf("unexpected bare summary: %+v", rep.Bare)
		}
		if rep.Fak.CompletedTurns != 3 || rep.Fak.TurnsToExhaustion != nil {
			t.Fatalf("unexpected fak summary: %+v", rep.Fak)
		}
		if rep.Fak.CacheReadInputTokens != 25000 || rep.Bare.CacheReadInputTokens != 2000 {
			t.Fatalf("unexpected cache_read totals: bare=%d fak=%d", rep.Bare.CacheReadInputTokens, rep.Fak.CacheReadInputTokens)
		}
		if rep.Fak.CacheReadRatio <= rep.Bare.CacheReadRatio {
			t.Fatalf("expected fak cache_read_ratio (%f) > bare (%f)", rep.Fak.CacheReadRatio, rep.Bare.CacheReadRatio)
		}
	})

	t.Run("stream-json dedupes message ids and skips result totals", func(t *testing.T) {
		streamPath := filepath.Join(dir, "stream.jsonl")
		streamJSONL := strings.Join([]string{
			`{"type":"system","subtype":"init","session_id":"s1","model":"claude"}`,
			`{"type":"assistant","message":{"id":"msg_1","stop_reason":null,"content":[{"type":"text","text":"reading"}],"usage":{"input_tokens":100,"cache_creation_input_tokens":2000,"cache_read_input_tokens":500}}}`,
			`{"type":"assistant","message":{"id":"msg_1","stop_reason":null,"content":[{"type":"tool_use","id":"tu_1","name":"Read"}],"usage":{"input_tokens":100,"cache_creation_input_tokens":2000,"cache_read_input_tokens":500}}}`,
			`{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"tu_1"}]}}`,
			`{"type":"assistant","message":{"id":"msg_2","stop_reason":null,"content":[{"type":"text","text":"done"}],"usage":{"input_tokens":50,"cache_creation_input_tokens":0,"cache_read_input_tokens":2500}}}`,
			`{"type":"result","subtype":"success","is_error":false,"num_turns":2,"usage":{"input_tokens":150,"cache_creation_input_tokens":2000,"cache_read_input_tokens":3000}}`,
			`{"type":"assistant","message":{"id":"msg_3"`,
		}, "\n")
		if err := os.WriteFile(streamPath, []byte(streamJSONL), 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := summarizeTranscript("stream", streamPath)
		if err != nil {
			t.Fatal(err)
		}
		if got.CompletedTurns != 2 {
			t.Fatalf("completed_turns = %d, want 2: %+v", got.CompletedTurns, got)
		}
		if got.InputTokens != 150 || got.CacheReadInputTokens != 3000 || got.CacheCreationInputTokens != 2000 {
			t.Fatalf("token totals = in %d read %d create %d, want 150/3000/2000", got.InputTokens, got.CacheReadInputTokens, got.CacheCreationInputTokens)
		}
		if got.UnparsedLines != 1 {
			t.Fatalf("unparsed_lines = %d, want 1", got.UnparsedLines)
		}
		wantRatio := 3000.0 / 5150.0
		if got.CacheReadRatio < wantRatio-1e-9 || got.CacheReadRatio > wantRatio+1e-9 {
			t.Fatalf("cache_read_ratio = %f, want %f", got.CacheReadRatio, wantRatio)
		}
	})
}
