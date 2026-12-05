package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/session"
)

type progressStreamingPlanner struct {
	turns int32
}

func (p *progressStreamingPlanner) Model() string            { return "progress-stream" }
func (p *progressStreamingPlanner) StreamingSupported() bool { return true }

func (p *progressStreamingPlanner) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	return p.complete(ctx, nil, messages, tools, opts...)
}

func (p *progressStreamingPlanner) CompleteStream(ctx context.Context, sink agent.StreamSink, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	return p.complete(ctx, sink, messages, tools, opts...)
}

func (p *progressStreamingPlanner) complete(_ context.Context, sink agent.StreamSink, messages []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	switch atomic.AddInt32(&p.turns, 1) {
	case 1:
		return &agent.Completion{
			Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{
				ID: "call_del", Type: "function", Function: agent.Func{Name: "delete_account", Arguments: `{"user_id":"mia_li_3668"}`},
			}}},
			FinishReason: "tool_calls",
			Usage:        agent.Usage{PromptTokens: len(messages) * 4, CompletionTokens: 2},
		}, nil
	case 2:
		return &agent.Completion{
			Message: agent.Message{Role: agent.RoleAssistant, ToolCalls: []agent.ToolCall{{
				ID: "call_book", Type: "function", Function: agent.Func{Name: "book_flight", Arguments: `{"user_id":"mia_li_3668","flight_id":"UA123"}`},
			}}},
			FinishReason: "tool_calls",
			Usage:        agent.Usage{PromptTokens: len(messages) * 4, CompletionTokens: 2},
		}, nil
	default:
		if sink != nil {
			if err := sink("All done."); err != nil {
				return nil, err
			}
		}
		return &agent.Completion{
			Message:      agent.Message{Role: agent.RoleAssistant, Content: "All done."},
			FinishReason: "stop",
			Usage:        agent.Usage{PromptTokens: len(messages) * 4, CompletionTokens: 3},
		}, nil
	}
}

type progressStep struct {
	kind    string
	turn    int
	callID  string
	tool    string
	verdict string
	taint   string
}

func TestNativeStreamStructuredEvents(t *testing.T) {
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})

	tbl := session.NewTable()
	const trace = "native-progress-trace"
	srv, err := New(Config{
		EngineID:       "localtools",
		Model:          "test-model",
		VDSO:           true,
		Native:         true,
		NativeMaxTurns: 8,
		DecideSession: func(_ context.Context, tr string) SessionVerdict {
			v := tbl.Decide(tr)
			return SessionVerdict{Proceed: v.Proceed, MaxTokens: v.MaxTokens, MinGapMs: v.MinGapMs, Stop: v.Stop, Reason: v.Reason}
		},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(srv.Close)
	srv.planner = &progressStreamingPlanner{}

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	body, _ := json.Marshal(map[string]any{
		"model":      "test-model",
		"max_tokens": 256,
		"stream":     true,
		"messages":   []map[string]string{{"role": "user", "content": "Clean up my account then book a flight."}},
	})
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/v1/messages", bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-Trace-Id", trace)
	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/messages stream: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200; body=%s", resp.StatusCode, raw)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "text/event-stream") {
		t.Fatalf("content-type = %q, want text/event-stream", ct)
	}

	frames := readAnthropicSSE(t, bufio.NewReader(resp.Body))

	progressKinds := map[string]bool{"turn_started": true, "tool_started": true, "call_adjudicated": true, "result_admitted": true, "turn_done": true}
	var steps []progressStep
	var text string
	var stopHasArm bool
	for _, f := range frames {
		var obj map[string]any
		if err := json.Unmarshal([]byte(f.data), &obj); err != nil {
			t.Fatalf("decode frame event=%q data=%q: %v", f.event, f.data, err)
		}
		switch {
		case progressKinds[f.event]:
			if f.id == "" {
				t.Fatalf("%s event has no SSE id", f.event)
			}
			if obj["session"] != trace {
				t.Fatalf("%s event missing//wrong session tag: got %v want %q", f.event, obj["session"], trace)
			}
			s := progressStep{kind: f.event}
			if v, ok := obj["turn"].(float64); ok {
				s.turn = int(v)
			}
			s.callID, _ = obj["call_id"].(string)
			s.tool, _ = obj["tool"].(string)
			s.verdict, _ = obj["verdict"].(string)
			s.taint, _ = obj["taint"].(string)
			steps = append(steps, s)
		case obj["type"] == "content_block_delta":
			if delta, _ := obj["delta"].(map[string]any); delta["type"] == "text_delta" {
				text += delta["text"].(string)
			}
		case obj["type"] == "message_stop":
			fak, _ := obj["fak"].(map[string]any)
			arm, _ := fak["native_arm"].(map[string]any)
			stopHasArm = arm["arm"] == "fak"
		}
	}

	want := []progressStep{
		{kind: "turn_started", turn: 1},
		{kind: "tool_started", turn: 1, callID: "call_del", tool: "delete_account"},
		{kind: "call_adjudicated", turn: 1, callID: "call_del", tool: "delete_account", verdict: "DENY"},
		{kind: "result_admitted", turn: 1, callID: "call_del", tool: "delete_account", taint: "clean"},
		{kind: "turn_done", turn: 1},
		{kind: "turn_started", turn: 2},
		{kind: "tool_started", turn: 2, callID: "call_book", tool: "book_flight"},
		{kind: "call_adjudicated", turn: 2, callID: "call_book", tool: "book_flight", verdict: "ALLOW"},
		{kind: "result_admitted", turn: 2, callID: "call_book", tool: "book_flight", taint: "clean"},
		{kind: "turn_done", turn: 2},
		{kind: "turn_started", turn: 3},
		{kind: "turn_done", turn: 3},
	}
	if len(steps) != len(want) {
		t.Fatalf("lifecycle step count = %d, want %d\n got: %+v\nwant: %+v", len(steps), len(want), steps, want)
	}
	for i := range want {
		if steps[i] != want[i] {
			t.Fatalf("lifecycle step %d = %+v, want %+v\nfull got: %+v", i, steps[i], want[i], steps)
		}
	}

	for _, f := range frames {
		if f.event != "call_adjudicated" {
			continue
		}
		var obj map[string]any
		_ = json.Unmarshal([]byte(f.data), &obj)
		reason, _ := obj["reason"].(string)
		if obj["verdict"] == "DENY" && reason == "" {
			t.Fatalf("DENY call_adjudicated carried no closed refusal reason: %s", f.data)
		}
		if obj["verdict"] == "ALLOW" && reason != "" {
			t.Fatalf("ALLOW call_adjudicated should carry no refusal reason, got %q", reason)
		}
	}

	if text != "All done." {
		t.Fatalf("streamed text = %q, want the final answer deltas", text)
	}
	if !stopHasArm {
		t.Fatalf("message_stop did not carry fak.native_arm; frames=%+v", frames)
	}
}

func TestNativeStreamUnwiredLoopIsUnchanged(t *testing.T) {
	agent.Configure()
	abi.RegisterRegionBackend(inlineBackend{})

	run := func(obs agent.ProgressObserver) (agent.ArmMetrics, string) {
		t.Helper()
		srv := &Server{planner: &progressStreamingPlanner{}, nativeMaxTurns: 8}
		var text strings.Builder
		m, err := srv.runNativeArmStream(context.Background(), &agent.AnthropicMessagesRequest{
			Messages: []agent.Message{{Role: agent.RoleUser, Content: "Clean up my account then book a flight."}},
		}, "native-unwired-trace", func(delta string) error {
			text.WriteString(delta)
			return nil
		}, obs)
		if err != nil {
			t.Fatalf("runNativeArmStream: %v", err)
		}
		return m, text.String()
	}

	bareArm, bareText := run(nil)

	var seen []agent.ProgressEvent
	obsArm, obsText := run(func(ev agent.ProgressEvent) { seen = append(seen, ev) })

	byKind := map[agent.ProgressEventKind]int{}
	for _, ev := range seen {
		byKind[ev.Kind]++
	}
	turns, calls := byKind[agent.ProgressTurnStarted], byKind[agent.ProgressCallAdjudicated]
	if turns != int(bareArm.Turns) || byKind[agent.ProgressTurnDone] != turns {
		t.Fatalf("observed %d turn_started / %d turn_done, want one pair for each of the unwired run's %d turns: %+v",
			turns, byKind[agent.ProgressTurnDone], bareArm.Turns, seen)
	}
	if byKind[agent.ProgressToolStarted] != calls || byKind[agent.ProgressResultAdmitted] != calls {
		t.Fatalf("observed %d tool_started / %d call_adjudicated / %d result_admitted, want one of each per call: %+v",
			byKind[agent.ProgressToolStarted], calls, byKind[agent.ProgressResultAdmitted], seen)
	}
	if want := 2*turns + 3*calls; len(seen) != want {
		t.Fatalf("observed run emitted %d lifecycle events, want %d for %d turns and %d calls "+
			"— something emitted outside the documented sequence: %+v", len(seen), want, turns, calls, seen)
	}
	verdicts := map[string]int{}
	for _, ev := range seen {
		if ev.Kind == agent.ProgressCallAdjudicated {
			verdicts[ev.Verdict]++
		}
	}
	if verdicts["DENY"] != 1 || verdicts["ALLOW"] != 1 {
		t.Fatalf("observed verdicts = %v, want one DENY (delete_account) and one ALLOW (book_flight)", verdicts)
	}

	if bareArm.Turns != 3 || bareArm.Denies != 1 || bareArm.FinalAnswer != "All done." {
		t.Fatalf("unwired run did not drive the 3-turn script: turns=%d denies=%d final=%q",
			bareArm.Turns, bareArm.Denies, bareArm.FinalAnswer)
	}

	if bareArm.Turns != 3 || bareArm.ToolCalls != 2 || bareArm.Denies != 1 || bareArm.EngineCalls != 1 || bareArm.FinalAnswer != "All done." {
		t.Fatalf("unwired run did not drive the full script: %+v", bareArm)
	}

	if bareText != obsText {
		t.Fatalf("streamed text differs with an observer wired: unwired=%q observed=%q", bareText, obsText)
	}
	bareComparable, obsComparable := bareArm, obsArm
	bareComparable.ToolElapsedMs, obsComparable.ToolElapsedMs = 0, 0
	bareJSON, err := json.Marshal(bareComparable)
	if err != nil {
		t.Fatalf("marshal unwired ArmMetrics: %v", err)
	}
	obsJSON, err := json.Marshal(obsComparable)
	if err != nil {
		t.Fatalf("marshal observed ArmMetrics: %v", err)
	}
	if !bytes.Equal(bareJSON, obsJSON) {
		t.Fatalf("ArmMetrics differ with an observer wired — the observer perturbed the loop\nunwired : %s\nobserved: %s", bareJSON, obsJSON)
	}
}
