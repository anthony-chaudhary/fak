package gateway

import (
	"bufio"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func anthropicDeathUpstream(t *testing.T) *httptest.Server {
	t.Helper()
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		f, _ := w.(http.Flusher)
		const prefix = `event: message_start
data: {"type":"message_start","message":{"id":"msg_ckpt","type":"message","role":"assistant","model":"claude-test","content":[],"stop_reason":null,"usage":{"input_tokens":9,"cache_read_input_tokens":0,"cache_creation_input_tokens":0,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"tok1 "}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"tok2 "}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

`
		_, _ = io.WriteString(w, prefix)
		if f != nil {
			f.Flush()
		}
		<-release // go silent mid-stream: the turn dies here, output already delivered
	}))
	t.Cleanup(func() {
		close(release)
		srv.Close()
	})
	return srv
}

func postAnthropicStreamDrain(t *testing.T, gatewayURL string, inbound []byte) string {
	t.Helper()
	req, _ := http.NewRequest("POST", gatewayURL+"/v1/messages", strings.NewReader(string(inbound)))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", "caller-key")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	var sb strings.Builder
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 0, 8*1024), 1024*1024)
	for sc.Scan() {
		sb.WriteString(sc.Text())
		sb.WriteByte('\n')
	}
	return sb.String()
}

func TestAnthropicPassthroughMidStreamDeathPersistsCheckpoint(t *testing.T) {
	ckDir, incDir := t.TempDir(), t.TempDir()
	t.Setenv("FAK_STREAM_CHECKPOINT_DIR", ckDir)
	t.Setenv("FAK_STREAM_INCIDENT_DIR", incDir)

	upstream := anthropicDeathUpstream(t)

	srv, err := New(Config{
		EngineID: "mock", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	walkHTTPPlanners(srv.planner, func(hp *agent.HTTPPlanner) {
		hp.StreamStallTimeout = 5 * time.Second
	})
	const traceID = "stream-checkpoint-witness"
	srv.SetDefaultTraceID(traceID)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body := postAnthropicStreamDrain(t, ts.URL, []byte(`{"model":"claude-test","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"probe"}]}`))
	if !strings.Contains(body, "upstream_stalled") {
		t.Fatalf("client stream did not end with the typed stall error; body:\n%s", body)
	}

	ents, err := os.ReadDir(ckDir)
	if err != nil || len(ents) == 0 {
		t.Fatalf("no durable partial-output checkpoint was written to %s — a stream that died after delivering output lost all of it (#10672): %v", ckDir, err)
	}
	if len(ents) != 1 {
		t.Fatalf("checkpoint dir has %d entries, want exactly one: %v", len(ents), ents)
	}
	raw, err := os.ReadFile(filepath.Join(ckDir, ents[0].Name()))
	if err != nil {
		t.Fatalf("read checkpoint: %v", err)
	}
	var ck struct {
		Schema          string `json:"schema"`
		Wire            string `json:"wire"`
		TraceID         string `json:"trace_id"`
		Model           string `json:"model"`
		Phase           string `json:"phase"`
		ElapsedMS       int64  `json:"elapsed_ms"`
		Text            string `json:"text"`
		EstimatedTokens int    `json:"estimated_tokens"`
		BoundPolicy     string `json:"bound_policy"`
		Reason          string `json:"reason"`
	}
	if err := json.Unmarshal(raw, &ck); err != nil {
		t.Fatalf("decode checkpoint %q: %v", raw, err)
	}
	if ck.Schema != "fak-stream-checkpoint/1" {
		t.Fatalf("schema = %q, want fak-stream-checkpoint/1", ck.Schema)
	}
	if ck.Wire != "anthropic_messages" {
		t.Fatalf("wire = %q, want anthropic_messages", ck.Wire)
	}
	if ck.TraceID != traceID {
		t.Fatalf("trace_id = %q, want %q", ck.TraceID, traceID)
	}
	if ck.Model != "claude-test" {
		t.Fatalf("model = %q, want the requested model", ck.Model)
	}
	if ck.Phase != "mid_stream" {
		t.Fatalf("phase = %q, want mid_stream — the death landed after a first token", ck.Phase)
	}
	if ck.Text != "tok1 tok2 " {
		t.Fatalf("checkpoint text = %q, want the exact delivered prefix %q", ck.Text, "tok1 tok2 ")
	}
	if ck.EstimatedTokens < 2 {
		t.Fatalf("estimated_tokens = %d, want >= 2 for the delivered prefix", ck.EstimatedTokens)
	}
	if ck.ElapsedMS <= 0 {
		t.Fatalf("elapsed_ms = %d, want > 0", ck.ElapsedMS)
	}
	if !strings.Contains(ck.BoundPolicy, "max-duration=off") {
		t.Fatalf("bound_policy = %q, want the max-duration policy state recorded", ck.BoundPolicy)
	}
	if ck.Reason != "stream-death" {
		t.Fatalf("reason = %q, want stream-death", ck.Reason)
	}

	incs := readIncidents(t, incDir)
	var pkt map[string]any
	for _, m := range incs {
		if m["wire"] == "anthropic_messages" {
			pkt = m
			break
		}
	}
	if pkt == nil {
		t.Fatalf("no anthropic_messages incident in %v", incs)
	}
	if pkt["phase"] != "mid_stream" {
		t.Fatalf("incident phase = %v, want mid_stream", pkt["phase"])
	}
	if v, ok := pkt["bytes_emitted"].(float64); !ok || v < float64(len("tok1 tok2 ")) {
		t.Fatalf("incident bytes_emitted = %v, want >= %d", pkt["bytes_emitted"], len("tok1 tok2 "))
	}
	if pkt["upstream_status_class"] != "stall" {
		t.Fatalf("incident upstream_status_class = %v, want stall", pkt["upstream_status_class"])
	}
}

func TestWriteCheckpointPathTraversalAndPermissions(t *testing.T) {
	cases := []string{
		"../../../../tmp/x",
		`..\..\..\evil`,
		"../escape",
		"a/b/c",
		"",
	}
	for _, traceID := range cases {
		parent := t.TempDir()
		ckDir := filepath.Join(parent, "checkpoints")
		cc := &checkpointConfig{enabled: true, dir: ckDir}
		cc.writeCheckpoint("anthropic_messages", traceID, "claude-test", "mid_stream", 42, "partial", 2, "max-duration=off", "stream-death")

		parentEnts, err := os.ReadDir(parent)
		if err != nil {
			t.Fatalf("readdir parent: %v", err)
		}
		if len(parentEnts) != 1 || parentEnts[0].Name() != "checkpoints" {
			t.Fatalf("trace %q escaped checkpoint dir; parent entries = %v", traceID, parentEnts)
		}

		ents, err := os.ReadDir(ckDir)
		if err != nil {
			t.Fatalf("readdir ckDir: %v", err)
		}
		if len(ents) != 1 {
			t.Fatalf("trace %q: ckDir entries = %d, want 1", traceID, len(ents))
		}
		name := ents[0].Name()
		wantPrefix := "checkpoint-" + checkpointTraceFilenameKey(traceID) + "-"
		if !strings.HasPrefix(name, wantPrefix) || !strings.HasSuffix(name, ".json") {
			t.Fatalf("trace %q: filename = %q, want prefix %q and .json suffix", traceID, name, wantPrefix)
		}
		if strings.Contains(name, "..") || strings.ContainsAny(name, `/\`) {
			t.Fatalf("trace %q: unsafe filename %q", traceID, name)
		}

		ckPath := filepath.Join(ckDir, name)
		raw, err := os.ReadFile(ckPath)
		if err != nil {
			t.Fatalf("read checkpoint: %v", err)
		}
		var ck struct {
			TraceID string `json:"trace_id"`
			Text    string `json:"text"`
		}
		if err := json.Unmarshal(raw, &ck); err != nil {
			t.Fatalf("unmarshal checkpoint: %v", err)
		}
		if ck.TraceID != traceID {
			t.Fatalf("checkpoint json trace_id = %q, want %q", ck.TraceID, traceID)
		}
		if ck.Text != "partial" {
			t.Fatalf("checkpoint json text = %q, want partial", ck.Text)
		}

		if runtime.GOOS != "windows" {
			dirInfo, err := os.Stat(ckDir)
			if err != nil {
				t.Fatalf("stat ckDir: %v", err)
			}
			if got := dirInfo.Mode().Perm(); got != 0o700 {
				t.Fatalf("ckDir mode = %#o, want 0700", got)
			}
			fileInfo, err := os.Stat(ckPath)
			if err != nil {
				t.Fatalf("stat checkpoint: %v", err)
			}
			if got := fileInfo.Mode().Perm(); got != 0o600 {
				t.Fatalf("checkpoint file mode = %#o, want 0600", got)
			}
		}
	}
}

func TestAnthropicPassthroughCheckpointPathTraversalTraceID(t *testing.T) {
	parent := t.TempDir()
	ckDir := filepath.Join(parent, "ck")
	t.Setenv("FAK_STREAM_CHECKPOINT_DIR", ckDir)
	t.Setenv("FAK_STREAM_INCIDENT_DIR", "")

	upstream := anthropicDeathUpstream(t)
	srv, err := New(Config{
		EngineID: "mock", Model: "claude-test", BaseURL: upstream.URL, Provider: "anthropic",
		APIKey: "configured-key",
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	walkHTTPPlanners(srv.planner, func(hp *agent.HTTPPlanner) {
		hp.StreamStallTimeout = 5 * time.Second
	})
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	const evilTrace = "../../../../tmp/x"
	req, err := http.NewRequest("POST", ts.URL+"/v1/messages", strings.NewReader(`{"model":"claude-test","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"probe"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-api-key", "caller-key")
	req.Header.Set("X-Trace-Id", evilTrace)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()

	parentEnts, err := os.ReadDir(parent)
	if err != nil {
		t.Fatalf("readdir parent: %v", err)
	}
	if len(parentEnts) != 1 || parentEnts[0].Name() != "ck" {
		t.Fatalf("traversal X-Trace-Id escaped checkpoint dir; parent entries = %v", parentEnts)
	}
	ents, err := os.ReadDir(ckDir)
	if err != nil || len(ents) != 1 {
		t.Fatalf("ckDir entries = %v (err=%v), want exactly 1 checkpoint", ents, err)
	}
	raw, err := os.ReadFile(filepath.Join(ckDir, ents[0].Name()))
	if err != nil {
		t.Fatalf("read checkpoint: %v", err)
	}
	var ck struct {
		TraceID string `json:"trace_id"`
		Text    string `json:"text"`
	}
	if err := json.Unmarshal(raw, &ck); err != nil {
		t.Fatalf("unmarshal checkpoint: %v", err)
	}
	if ck.TraceID != evilTrace {
		t.Fatalf("checkpoint trace_id = %q, want %q", ck.TraceID, evilTrace)
	}
	if ck.Text != "tok1 tok2 " {
		t.Fatalf("checkpoint text = %q, want %q", ck.Text, "tok1 tok2 ")
	}
}
