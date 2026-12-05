package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

const hbBudget = 4 * time.Second

type hbProbePlanner struct {
	model           string
	firstFragment   string
	secondFragment  string
	pause           time.Duration
	postCommitPause time.Duration
	failAfterPause  error
	parkFirst       bool

	joinedOnce  sync.Once
	releaseOnce sync.Once
	joined      chan struct{} // closed the moment the first fragment was sunk
	release     chan struct{} // closed by the test to end the modeled pause early
}

func newHBProbePlanner(model, first, second string, pause time.Duration, failAfterPause error) *hbProbePlanner {
	return &hbProbePlanner{
		model: model, firstFragment: first, secondFragment: second,
		pause: pause, failAfterPause: failAfterPause,
		joined: make(chan struct{}), release: make(chan struct{}),
	}
}

func (p *hbProbePlanner) releasePause() { p.releaseOnce.Do(func() { close(p.release) }) }

func (p *hbProbePlanner) Model() string { return p.model }

func (p *hbProbePlanner) Complete(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (*agent.Completion, error) {
	return nil, errors.New("hbProbePlanner models a stream-only planner")
}

func (p *hbProbePlanner) StreamingSupported() bool { return true }

func (p *hbProbePlanner) park(ctx context.Context) error {
	if p.parkFirst {
		select {
		case <-p.release:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(30 * time.Second):
			return errors.New("modeled pre-first-token pause was never released")
		}
	}
	t := time.NewTimer(p.pause)
	defer t.Stop()
	select {
	case <-p.release:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

func (p *hbProbePlanner) CompleteStream(ctx context.Context, sink agent.StreamSink, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	if p.parkFirst {
		if err := p.park(ctx); err != nil {
			return nil, err
		}
	}
	if err := sink(p.firstFragment); err != nil {
		return nil, err
	}
	p.joinedOnce.Do(func() { close(p.joined) })
	if p.parkFirst && p.postCommitPause > 0 {
		t := time.NewTimer(p.postCommitPause)
		defer t.Stop()
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-t.C:
		}
	}
	if !p.parkFirst {
		if err := p.park(ctx); err != nil {
			return nil, err
		}
	}
	if p.failAfterPause != nil {
		return nil, p.failAfterPause
	}
	if err := sink(p.secondFragment); err != nil {
		return nil, err
	}
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: p.firstFragment + p.secondFragment},
		FinishReason: "stop",
		Model:        p.model,
	}, nil
}

var _ agent.StreamingPlanner = (*hbProbePlanner)(nil)

type hbFrame struct {
	ElapsedMS      int64  `json:"elapsed_ms"`
	Phase          string `json:"phase"`
	BytesEmitted   int64  `json:"bytes_emitted"`
	EventsEmitted  int64  `json:"events_emitted"`
	LastEventAgeMS int64  `json:"last_event_age_ms"`
}

func decodeHeartbeat(t *testing.T, line string) hbFrame {
	t.Helper()
	raw, ok := strings.CutPrefix(line, ": fak-heartbeat ")
	if !ok {
		t.Fatalf("line is not a fak-heartbeat comment: %q", line)
	}
	var hb hbFrame
	if err := json.Unmarshal([]byte(raw), &hb); err != nil {
		t.Fatalf("decode heartbeat %q: %v", raw, err)
	}
	return hb
}

func heartbeatJSON(t *testing.T, hb hbFrame) string {
	t.Helper()
	b, err := json.Marshal(hb)
	if err != nil {
		t.Fatalf("marshal heartbeat: %v", err)
	}
	return string(b)
}

func waitHeartbeat(t *testing.T, tap *sseTap, stallMsg string, dataFrames *[]string) string {
	t.Helper()
	for i := 0; i < 32; i++ {
		line := tap.waitFrame(t, hbBudget, stallMsg)
		if strings.HasPrefix(line, ": fak-heartbeat") {
			return line
		}
		if strings.HasPrefix(line, "data:") {
			*dataFrames = append(*dataFrames, line)
		}
	}
	t.Fatal(stallMsg)
	return ""
}

func TestStreamChatLiveEmitsTypedHeartbeatsDuringLongStream(t *testing.T) {
	t.Setenv("FAK_STREAM_HEARTBEAT_S", "1")
	const contentMark = "HEARTBEAT-CONTENT-MARKER "
	planner := newHBProbePlanner("test-model", contentMark, "tail", 3200*time.Millisecond, nil)

	srv := newTestServer(t)
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	t.Cleanup(planner.releasePause)

	body := []byte(`{"model":"test-model","messages":[{"role":"user","content":"probe"}],"stream":true}`)
	tap := tapChatStream(ts.URL+"/v1/chat/completions", body)

	resp := tap.waitHead(t, hbBudget, "no HTTP head — the stream never opened")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	opening := decodeSSEChunk(t, tap.waitFrame(t, hbBudget, "no opening role chunk"))
	if got := opening.Choices[0].Delta.Role; got != agent.RoleAssistant {
		t.Fatalf("opening delta role = %q, want assistant", got)
	}

	var hbDataFrames []string
	first := decodeHeartbeat(t, waitHeartbeat(t, tap,
		"no heartbeat frame arrived during a 3.2s live-stream pause with FAK_STREAM_HEARTBEAT_S=1 — a long stream is still indistinguishable from a hang (#10672)", &hbDataFrames))
	if first.Phase != "mid_stream" {
		t.Fatalf("heartbeat phase = %q, want mid_stream — the first token already landed", first.Phase)
	}
	if first.ElapsedMS <= 0 {
		t.Fatalf("heartbeat elapsed_ms = %d, want > 0", first.ElapsedMS)
	}
	if first.BytesEmitted < int64(len(contentMark)) {
		t.Fatalf("heartbeat bytes_emitted = %d, want >= %d (the first fragment was already streamed)", first.BytesEmitted, len(contentMark))
	}
	if first.EventsEmitted < 1 {
		t.Fatalf("heartbeat events_emitted = %d, want >= 1", first.EventsEmitted)
	}

	if strings.Contains(heartbeatJSON(t, first), contentMark) {
		t.Fatal("heartbeat carried streamed content — heartbeats must be content-free")
	}

	second := decodeHeartbeat(t, waitHeartbeat(t, tap, "no second heartbeat during the pause", &hbDataFrames))
	if second.ElapsedMS <= first.ElapsedMS {
		t.Fatalf("second heartbeat elapsed_ms = %d, want > first %d — elapsed must advance", second.ElapsedMS, first.ElapsedMS)
	}
	if second.LastEventAgeMS <= first.LastEventAgeMS {
		t.Fatalf("second heartbeat last_event_age_ms = %d, want > first %d — the modeled pause means no new events between heartbeats, so the age must grow", second.LastEventAgeMS, first.LastEventAgeMS)
	}

	planner.releasePause()
	rest := tap.drain(t, 15*time.Second)
	rest = append(hbDataFrames, rest...)
	var content strings.Builder
	sawDone := false
	for _, line := range rest {
		if line == "data: [DONE]" {
			sawDone = true
			continue
		}
		if strings.HasPrefix(line, ": fak-heartbeat") {
			continue
		}
		chunk := decodeSSEChunk(t, line)
		content.WriteString(chunk.Choices[0].Delta.Content)
	}
	if got := content.String(); got != contentMark+"tail" {
		t.Fatalf("reassembled content = %q, want %q — the heartbeat frames corrupted the stream", got, contentMark+"tail")
	}
	if !sawDone {
		t.Fatal("stream never terminated with [DONE] after the heartbeats")
	}
}

func TestStreamChatLiveHeartbeatSilentBeforeFirstToken(t *testing.T) {
	t.Setenv("FAK_STREAM_HEARTBEAT_S", "1")
	t.Setenv("FAK_STREAM_PREFILL_KEEPALIVE_S", "")
	silent := newHBProbePlanner("test-model", "late ", "tail", 2500*time.Millisecond, nil)
	silent.parkFirst = true
	silent.postCommitPause = 1200 * time.Millisecond

	srv := newTestServer(t)
	srv.planner = silent
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)
	t.Cleanup(silent.releasePause)

	body := []byte(`{"model":"test-model","messages":[{"role":"user","content":"probe"}],"stream":true}`)
	tap := tapChatStream(ts.URL+"/v1/chat/completions", body)

	resp := tap.waitHead(t, hbBudget, "no HTTP head during the pre-first-token park (#13783)")
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("early head = %d %q, want 200 text/event-stream", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	silentWindow := time.After(hbBudget)
	var opening string
park:
	for {
		select {
		case line, ok := <-tap.frames:
			if !ok {
				t.Fatal("stream closed during the pre-first-token park")
			}
			if line != ": keepalive" {
				t.Fatalf("a non-keepalive frame reached the client before the first token: %q", line)
			}
		case <-silentWindow:
			silent.releasePause()
			break park
		}
	}

	for opening == "" || opening == ": keepalive" {
		opening = tap.waitFrame(t, hbBudget, "no opening role chunk after the park")
	}
	if got := decodeSSEChunk(t, opening).Choices[0].Delta.Role; got != agent.RoleAssistant {
		t.Fatalf("opening delta role = %q, want assistant", got)
	}
	var heartbeatDataFrames []string
	heartbeatLine := waitHeartbeat(t, tap,
		"no legal heartbeat arrived during the deterministic post-commit pause", &heartbeatDataFrames)
	heartbeat := decodeHeartbeat(t, heartbeatLine)
	if heartbeat.Phase != "mid_stream" {
		t.Fatalf("post-commit heartbeat phase = %q, want mid_stream", heartbeat.Phase)
	}
	if heartbeat.BytesEmitted < int64(len("late ")) || heartbeat.EventsEmitted < 1 {
		t.Fatalf("post-commit heartbeat did not report streamed progress: %+v", heartbeat)
	}
	if strings.Contains(heartbeatLine, "late ") {
		t.Fatal("post-commit heartbeat carried streamed content")
	}

	rest := tap.drain(t, 15*time.Second)
	rest = append(heartbeatDataFrames, rest...)
	var content strings.Builder
	sawDone := false
	for _, line := range rest {
		if line == "data: [DONE]" {
			sawDone = true
			continue
		}
		if strings.HasPrefix(line, ": fak-heartbeat") {
			hb := decodeHeartbeat(t, line)
			if hb.Phase != "mid_stream" || hb.BytesEmitted < int64(len("late ")) || hb.EventsEmitted < 1 {
				t.Fatalf("invalid post-commit heartbeat: %+v", hb)
			}
			if strings.Contains(line, "late ") {
				t.Fatal("post-commit heartbeat carried streamed content")
			}
			if hb.ElapsedMS < heartbeat.ElapsedMS || hb.BytesEmitted < heartbeat.BytesEmitted || hb.EventsEmitted < heartbeat.EventsEmitted {
				t.Fatalf("post-commit heartbeat counters regressed: previous=%+v current=%+v", heartbeat, hb)
			}
			heartbeat = hb
			continue
		}
		chunk := decodeSSEChunk(t, line)
		content.WriteString(chunk.Choices[0].Delta.Content)
	}
	if got := content.String(); got != "late tail" {
		t.Fatalf("reassembled content = %q, want %q", got, "late tail")
	}
	if !sawDone {
		t.Fatal("stream never terminated with [DONE]")
	}
}

type hbMultiChunkPlanner struct {
	model  string
	chunks []string
	delay  time.Duration
}

func (p *hbMultiChunkPlanner) Model() string { return p.model }

func (p *hbMultiChunkPlanner) Complete(context.Context, []agent.Message, []agent.ToolDef, ...agent.SampleOpt) (*agent.Completion, error) {
	return nil, errors.New("stream only")
}

func (p *hbMultiChunkPlanner) StreamingSupported() bool { return true }

func (p *hbMultiChunkPlanner) CompleteStream(ctx context.Context, sink agent.StreamSink, _ []agent.Message, _ []agent.ToolDef, _ ...agent.SampleOpt) (*agent.Completion, error) {
	var full strings.Builder
	for _, c := range p.chunks {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		default:
		}
		if err := sink(c); err != nil {
			return nil, err
		}
		full.WriteString(c)
		if p.delay > 0 {
			time.Sleep(p.delay)
		}
	}
	return &agent.Completion{
		Message:      agent.Message{Role: agent.RoleAssistant, Content: full.String()},
		FinishReason: "stop",
		Model:        p.model,
	}, nil
}

var _ agent.StreamingPlanner = (*hbMultiChunkPlanner)(nil)

func TestStreamChatLiveHeartbeatConcurrentStreamEmissionRace(t *testing.T) {
	t.Setenv("FAK_STREAM_HEARTBEAT_S", "1")
	var chunks []string
	for i := 0; i < 16; i++ {
		chunks = append(chunks, fmt.Sprintf("chunk-%02d ", i))
	}
	planner := &hbMultiChunkPlanner{
		model:  "test-model",
		chunks: chunks,
		delay:  100 * time.Millisecond,
	}

	srv := newTestServer(t)
	srv.planner = planner
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(ts.Close)

	body := []byte(`{"model":"test-model","messages":[{"role":"user","content":"probe"}],"stream":true}`)
	tap := tapChatStream(ts.URL+"/v1/chat/completions", body)

	resp := tap.waitHead(t, hbBudget, "no HTTP head")
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}

	rest := tap.drain(t, 15*time.Second)
	var content strings.Builder
	sawDone := false
	hbCount := 0
	for _, line := range rest {
		if line == "data: [DONE]" {
			sawDone = true
			continue
		}
		if strings.HasPrefix(line, ": fak-heartbeat") {
			hbCount++
			continue
		}
		chunk := decodeSSEChunk(t, line)
		content.WriteString(chunk.Choices[0].Delta.Content)
	}

	expected := strings.Join(chunks, "")
	if got := content.String(); got != expected {
		t.Fatalf("reassembled content = %q, want %q", got, expected)
	}
	if !sawDone {
		t.Fatal("stream never terminated with [DONE]")
	}
	if hbCount < 1 {
		t.Fatalf("expected at least 1 heartbeat during 1.6s stream, got %d", hbCount)
	}
}
