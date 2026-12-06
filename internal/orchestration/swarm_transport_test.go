package orchestration

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestSwarmJSONLTailerDeltaTornTruncateAndRotate(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "events.jsonl")

	l1 := `{"seq":1,"msg":"alpha"}` + "\n"
	l2 := `{"seq":2,"msg":"beta"}` + "\n"
	if err := os.WriteFile(path, []byte(l1+l2), 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	tailer := NewSwarmJSONLTailer(path)
	d1, err := tailer.ReadDelta()
	if err != nil {
		t.Fatalf("ReadDelta 1: %v", err)
	}
	if d1.Reset || len(d1.Lines) != 2 || d1.Offset != int64(len(l1+l2)) {
		t.Fatalf("unexpected delta 1: %+v", d1)
	}

	f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatalf("OpenFile append: %v", err)
	}
	if _, err := f.WriteString(`{"seq":3,"msg":"gam`); err != nil {
		f.Close()
		t.Fatalf("write partial: %v", err)
	}
	f.Close()

	d2, err := tailer.ReadDelta()
	if err != nil {
		t.Fatalf("ReadDelta 2: %v", err)
	}
	if len(d2.Lines) != 0 || d2.Offset != d1.Offset {
		t.Fatalf("expected torn line to hold offset, got %+v", d2)
	}

	f, err = os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatalf("OpenFile append 2: %v", err)
	}
	if _, err := f.WriteString("ma\"}\n" + `{"seq":4,"msg":"delta"}` + "\n"); err != nil {
		f.Close()
		t.Fatalf("write completion: %v", err)
	}
	f.Close()

	d3, err := tailer.ReadDelta()
	if err != nil {
		t.Fatalf("ReadDelta 3: %v", err)
	}
	if d3.Reset || len(d3.Lines) != 2 || !strings.Contains(d3.Lines[0], "gamma") || !strings.Contains(d3.Lines[1], "delta") {
		t.Fatalf("unexpected delta 3: %+v", d3)
	}
	if d3.DeltaBytes >= d3.FileSize {
		t.Fatalf("expected O(delta) read (%d < %d)", d3.DeltaBytes, d3.FileSize)
	}

	truncLine := `{"seq":10,"msg":"truncated"}` + "\n"
	if err := os.WriteFile(path, []byte(truncLine), 0o600); err != nil {
		t.Fatalf("WriteFile truncate: %v", err)
	}
	d4, err := tailer.ReadDelta()
	if err != nil {
		t.Fatalf("ReadDelta 4: %v", err)
	}
	if !d4.Reset || len(d4.Lines) != 1 || d4.Lines[0] != strings.TrimSpace(truncLine) {
		t.Fatalf("expected reset on truncation, got %+v", d4)
	}

	sameLenDifferent := strings.Repeat(" ", len(truncLine)-2) + "X\n"
	if err := os.WriteFile(path, []byte(sameLenDifferent), 0o600); err != nil {
		t.Fatalf("WriteFile rewrite: %v", err)
	}
	d5, err := tailer.ReadDelta()
	if err != nil {
		t.Fatalf("ReadDelta 5: %v", err)
	}
	if !d5.Reset || len(d5.Lines) != 1 {
		t.Fatalf("expected reset on anchor mismatch rewrite, got %+v", d5)
	}

	rotPath := filepath.Join(dir, "events.jsonl.1")
	if err := os.Rename(path, rotPath); err != nil {
		t.Fatalf("Rename: %v", err)
	}
	rotated := `{"seq":20,"msg":"rotated-1"}` + "\n" + `{"seq":21,"msg":"rotated-2"}` + "\n"
	if err := os.WriteFile(path, []byte(rotated), 0o600); err != nil {
		t.Fatalf("WriteFile rotated: %v", err)
	}
	d6, err := tailer.ReadDelta()
	if err != nil {
		t.Fatalf("ReadDelta 6: %v", err)
	}
	if !d6.Reset || len(d6.Lines) != 2 {
		t.Fatalf("expected reset on rotated file replacement, got %+v", d6)
	}
}

func TestSwarmTranscriptAndBoardTailersIncremental(t *testing.T) {
	dir := t.TempDir()
	trPath := filepath.Join(dir, "transcript.jsonl")
	if err := os.WriteFile(trPath, []byte(`{"step_index":0,"type":"PLANNER_RESPONSE","tool_calls":[{"name":"run_command","toolSummary":"Building"}]}`+"\n"), 0o600); err != nil {
		t.Fatalf("WriteFile tr: %v", err)
	}
	trTailer := NewSwarmTranscriptTailer(trPath)
	s1, d1, err := trTailer.Refresh()
	if err != nil || s1.Idle || s1.Activity != "Building" || len(d1.Lines) != 1 {
		t.Fatalf("unexpected transcript summary 1: sum=%+v delta=%+v err=%v", s1, d1, err)
	}

	f, err := os.OpenFile(trPath, os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatalf("OpenFile tr: %v", err)
	}
	if _, err := f.WriteString(`{"step_index":1,"type":"PLANNER_RESPONSE","content":"Done","tool_calls":[]}` + "\n"); err != nil {
		f.Close()
		t.Fatalf("append tr: %v", err)
	}
	f.Close()

	s2, d2, err := trTailer.Refresh()
	if err != nil || !s2.Idle || !s2.Replied || s2.Steps != 2 || len(d2.Lines) != 1 {
		t.Fatalf("unexpected transcript summary 2: sum=%+v delta=%+v err=%v", s2, d2, err)
	}

	bPath := filepath.Join(dir, "board.jsonl")
	row1 := `{"seq":1,"agent":"coordinator","text":"@dev-1 start","time":"2026-12-06T00:00:00Z"}` + "\n"
	if err := os.WriteFile(bPath, []byte(row1), 0o600); err != nil {
		t.Fatalf("WriteFile board: %v", err)
	}
	bt := NewSwarmBoardTailer(bPath)
	added, reset, _, err := bt.Poll()
	if err != nil || reset || len(added) != 1 || added[0].Seq != 1 || added[0].Author != "coordinator" {
		t.Fatalf("unexpected board poll: added=%+v reset=%v err=%v", added, reset, err)
	}
}

func TestSwarmSidecarETagDeltaAndLongPoll(t *testing.T) {
	dir := t.TempDir()
	now := time.Date(2026, 12, 6, 1, 0, 0, 0, time.UTC)
	st := NewSwarm("sidecar-sw", "qwen3.8", now)
	if _, err := st.Add(SwarmAddRequest{Name: "coder", Brief: "Build"}, now); err != nil {
		t.Fatalf("Add: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	srv, err := StartSwarmSidecar(ctx, "127.0.0.1:0", SwarmSidecarOptions{Dir: dir, PollInterval: 15 * time.Millisecond})
	if err != nil {
		t.Fatalf("StartSwarmSidecar: %v", err)
	}
	defer srv.Close(context.Background())

	client := &http.Client{Timeout: 5 * time.Second}
	hResp, err := client.Get(srv.URL() + "/healthz")
	if err != nil {
		t.Fatalf("GET /healthz: %v", err)
	}
	hResp.Body.Close()
	if hResp.StatusCode != http.StatusOK {
		t.Fatalf("healthz status = %d", hResp.StatusCode)
	}

	sResp, err := client.Get(srv.URL() + "/api/swarm/state")
	if err != nil {
		t.Fatalf("GET /api/swarm/state: %v", err)
	}
	var stateBody SwarmSidecarStateResponse
	if err := json.NewDecoder(sResp.Body).Decode(&stateBody); err != nil {
		sResp.Body.Close()
		t.Fatalf("decode state: %v", err)
	}
	sResp.Body.Close()
	stateETag := sResp.Header.Get("ETag")
	if stateETag == "" || stateBody.Status.ID != "sidecar-sw" {
		t.Fatalf("unexpected state response: etag=%q body=%+v", stateETag, stateBody)
	}

	req304, _ := http.NewRequest(http.MethodGet, srv.URL()+"/api/swarm/state", nil)
	req304.Header.Set("If-None-Match", stateETag)
	r304, err := client.Do(req304)
	if err != nil {
		t.Fatalf("GET 304 state: %v", err)
	}
	r304.Body.Close()
	if r304.StatusCode != http.StatusNotModified {
		t.Fatalf("expected 304 Not Modified for matching state ETag, got %d", r304.StatusCode)
	}

	bResp, err := client.Get(srv.URL() + "/api/swarm/board?since_seq=0")
	if err != nil {
		t.Fatalf("GET board: %v", err)
	}
	var bDelta SwarmBoardDeltaResponse
	if err := json.NewDecoder(bResp.Body).Decode(&bDelta); err != nil {
		bResp.Body.Close()
		t.Fatalf("decode board: %v", err)
	}
	bResp.Body.Close()
	boardETag := bResp.Header.Get("ETag")
	if len(bDelta.Posts) != 1 || boardETag == "" {
		t.Fatalf("unexpected board delta: %+v", bDelta)
	}

	postErr := make(chan error, 1)
	go func() {
		time.Sleep(60 * time.Millisecond)
		loaded, err := LoadSwarmState(dir)
		if err != nil {
			postErr <- err
			return
		}
		if _, _, err := loaded.Post("coder", "@coordinator finished build", now.Add(time.Second)); err != nil {
			postErr <- err
			return
		}
		postErr <- SaveSwarmState(dir, loaded)
	}()

	lpReq, _ := http.NewRequest(http.MethodGet, fmt.Sprintf("%s/api/swarm/board?since_seq=1&wait_ms=4000", srv.URL()), nil)
	lpReq.Header.Set("If-None-Match", boardETag)
	lpResp, err := client.Do(lpReq)
	if err != nil {
		t.Fatalf("long poll board: %v", err)
	}
	defer lpResp.Body.Close()
	if err := <-postErr; err != nil {
		t.Fatalf("background post: %v", err)
	}
	if lpResp.StatusCode != http.StatusOK {
		t.Fatalf("expected 200 OK after post during long poll, got %d", lpResp.StatusCode)
	}
	var lpDelta SwarmBoardDeltaResponse
	if err := json.NewDecoder(lpResp.Body).Decode(&lpDelta); err != nil {
		t.Fatalf("decode long poll: %v", err)
	}
	if len(lpDelta.Posts) != 1 || lpDelta.Posts[0].Seq != 2 || lpDelta.Head != 2 {
		t.Fatalf("expected seq 2 post after long poll, got %+v", lpDelta)
	}
}

func TestSwarmRemoteWatcherIncrementalAndResync(t *testing.T) {
	dir := t.TempDir()
	mirrorDir := filepath.Join(t.TempDir(), "mirror")
	now := time.Date(2026, 12, 6, 2, 0, 0, 0, time.UTC)
	st := NewSwarm("watch-sw", "qwen3.8", now)
	if _, err := st.Add(SwarmAddRequest{Name: "worker", Brief: "Watch test"}, now); err != nil {
		t.Fatalf("Add: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	srv, err := StartSwarmSidecar(ctx, "127.0.0.1:0", SwarmSidecarOptions{Dir: dir})
	if err != nil {
		t.Fatalf("StartSwarmSidecar: %v", err)
	}
	defer srv.Close(context.Background())

	watcher, err := NewSwarmRemoteWatcher(SwarmWatcherConfig{
		BaseURL:   srv.URL(),
		MirrorDir: mirrorDir,
	})
	if err != nil {
		t.Fatalf("NewSwarmRemoteWatcher: %v", err)
	}

	d1, changed1, err := watcher.PollOnce(ctx)
	if err != nil || !changed1 || len(d1.Posts) != 1 {
		t.Fatalf("poll 1 unexpected: d=%+v changed=%v err=%v", d1, changed1, err)
	}

	_, changed2, err := watcher.PollOnce(ctx)
	if err != nil || changed2 {
		t.Fatalf("poll 2 expected 304 unchanged, got changed=%v err=%v", changed2, err)
	}

	if _, _, err := st.Post("worker", "@coordinator done", now.Add(time.Second)); err != nil {
		t.Fatalf("Post: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState 2: %v", err)
	}
	d3, changed3, err := watcher.PollOnce(ctx)
	if err != nil || !changed3 || len(d3.Posts) != 1 || d3.Posts[0].Seq != 2 {
		t.Fatalf("poll 3 expected seq 2 delta, got d=%+v changed=%v err=%v", d3, changed3, err)
	}
	if _, err := os.Stat(filepath.Join(mirrorDir, "board.jsonl")); err != nil {
		t.Fatalf("expected mirror board.jsonl: %v", err)
	}

	fresh := NewSwarm("watch-sw-reset", "qwen3.8", now.Add(2*time.Second))
	if _, err := fresh.Add(SwarmAddRequest{Name: "newcomer", Brief: "Fresh run"}, now.Add(2*time.Second)); err != nil {
		t.Fatalf("Add fresh: %v", err)
	}
	if err := SaveSwarmState(dir, fresh); err != nil {
		t.Fatalf("SaveSwarmState fresh: %v", err)
	}

	d4, changed4, err := watcher.PollOnce(ctx)
	if err != nil || !changed4 || !d4.Reset || len(d4.Posts) != 1 || d4.SwarmID != "watch-sw-reset" {
		t.Fatalf("expected clean resync on swarm reset, got d=%+v changed=%v err=%v", d4, changed4, err)
	}
	stats := watcher.Stats()
	if stats.Resyncs != 1 || stats.NotModifiedCount != 1 || stats.PostCount != 1 {
		t.Fatalf("unexpected watcher stats: %+v", stats)
	}
}

func BenchmarkSwarmJSONLTailerAppend(b *testing.B) {
	dir := b.TempDir()
	path := filepath.Join(dir, "bench.jsonl")
	var seed strings.Builder
	for i := 0; i < 5000; i++ {
		fmt.Fprintf(&seed, `{"seq":%d,"agent":"worker","text":"seed line %d"}`+"\n", i+1, i+1)
	}
	if err := os.WriteFile(path, []byte(seed.String()), 0o600); err != nil {
		b.Fatalf("WriteFile: %v", err)
	}
	tailer := NewSwarmJSONLTailer(path)
	if _, err := tailer.ReadDelta(); err != nil {
		b.Fatalf("initial ReadDelta: %v", err)
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		f, err := os.OpenFile(path, os.O_APPEND|os.O_WRONLY, 0o600)
		if err != nil {
			b.Fatalf("OpenFile: %v", err)
		}
		if _, err := fmt.Fprintf(f, `{"seq":%d,"agent":"worker","text":"delta"}`+"\n", 5001+i); err != nil {
			f.Close()
			b.Fatalf("Fprintf: %v", err)
		}
		f.Close()
		delta, err := tailer.ReadDelta()
		if err != nil || len(delta.Lines) != 1 || delta.Reset {
			b.Fatalf("ReadDelta: delta=%+v err=%v", delta, err)
		}
	}
}

func TestSwarmTranscriptTailerIncrementalParity(t *testing.T) {
	dir := t.TempDir()
	trPath := filepath.Join(dir, "transcript.jsonl")
	if err := os.WriteFile(trPath, nil, 0o600); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}
	tailer := NewSwarmTranscriptTailer(trPath)

	appendAndCheck := func(chunk string) {
		t.Helper()
		f, err := os.OpenFile(trPath, os.O_APPEND|os.O_WRONLY, 0o600)
		if err != nil {
			t.Fatalf("OpenFile: %v", err)
		}
		if _, err := f.WriteString(chunk); err != nil {
			_ = f.Close()
			t.Fatalf("WriteString: %v", err)
		}
		_ = f.Close()

		got, _, err := tailer.Refresh()
		if err != nil {
			t.Fatalf("Refresh: %v", err)
		}
		want, err := SummarizeTranscriptFile(trPath)
		if err != nil {
			t.Fatalf("SummarizeTranscriptFile: %v", err)
		}
		got.ModTime = time.Time{}
		want.ModTime = time.Time{}
		if got != want {
			t.Fatalf("incremental summary mismatch:\n got: %+v\nwant: %+v", got, want)
		}
	}

	appendAndCheck(`{"step_index":0,"type":"USER_INPUT","content":"hello"}` + "\n")
	appendAndCheck(`{"step_index":1,"type":"PLANNER_RESPONSE","thinking":"# Planning\nDetails"}` + "\n")
	appendAndCheck(`{"step_index":2,"type":"PLANNER_RESPONSE","tool_calls":[{"name":"run_command","toolSummary":"Running tests"}]}` + "\n")
	appendAndCheck(`{"step_index":3,"type":"GENERIC","status":"DONE"}` + "\n")
	appendAndCheck(`{"step_index":4,"type":"PLANNER_RESPONSE","tool_calls":[{"name":"swarm_wait"}]}` + "\n")
	appendAndCheck(`{"step_index":5,"type":"GENERIC","status":"DONE"}` + "\n")
	appendAndCheck("\nnot-json\n")
	appendAndCheck(`{"step_index":6,"type":"PLANNER_RESPONSE","content":"Should we proceed?","tool_calls":[]}` + "\n")

	if err := os.WriteFile(trPath, []byte(`{"step_index":0,"type":"PLANNER_RESPONSE","content":"Reset done","tool_calls":[]}`+"\n"), 0o600); err != nil {
		t.Fatalf("WriteFile reset: %v", err)
	}
	got, delta, err := tailer.Refresh()
	if err != nil {
		t.Fatalf("Refresh after reset: %v", err)
	}
	if !delta.Reset {
		t.Fatalf("expected delta.Reset=true after rewrite")
	}
	want, err := SummarizeTranscriptFile(trPath)
	if err != nil {
		t.Fatalf("SummarizeTranscriptFile after reset: %v", err)
	}
	got.ModTime = time.Time{}
	want.ModTime = time.Time{}
	if got != want {
		t.Fatalf("reset summary mismatch:\n got: %+v\nwant: %+v", got, want)
	}
}

func TestSwarmRemoteWatcherMirrorAppendsWithoutRewrite(t *testing.T) {
	dir := t.TempDir()
	mirrorDir := filepath.Join(t.TempDir(), "mirror")
	now := time.Date(2026, 12, 6, 3, 0, 0, 0, time.UTC)
	st := NewSwarm("mirror-sw", "qwen3.8", now)
	if _, err := st.Add(SwarmAddRequest{Name: "worker", Brief: "First"}, now); err != nil {
		t.Fatalf("Add: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	srv, err := StartSwarmSidecar(ctx, "127.0.0.1:0", SwarmSidecarOptions{Dir: dir})
	if err != nil {
		t.Fatalf("StartSwarmSidecar: %v", err)
	}
	defer srv.Close(context.Background())

	watcher, err := NewSwarmRemoteWatcher(SwarmWatcherConfig{
		BaseURL:   srv.URL(),
		MirrorDir: mirrorDir,
	})
	if err != nil {
		t.Fatalf("NewSwarmRemoteWatcher: %v", err)
	}

	if _, changed, err := watcher.PollOnce(ctx); err != nil || !changed {
		t.Fatalf("poll 1: changed=%v err=%v", changed, err)
	}
	boardPath := filepath.Join(mirrorDir, "board.jsonl")
	info1, err := os.Stat(boardPath)
	if err != nil {
		t.Fatalf("stat board.jsonl 1: %v", err)
	}

	if _, _, err := st.Post("worker", "@coordinator second", now.Add(time.Second)); err != nil {
		t.Fatalf("Post: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState 2: %v", err)
	}
	if _, changed, err := watcher.PollOnce(ctx); err != nil || !changed {
		t.Fatalf("poll 2: changed=%v err=%v", changed, err)
	}
	info2, err := os.Stat(boardPath)
	if err != nil {
		t.Fatalf("stat board.jsonl 2: %v", err)
	}
	if !os.SameFile(info1, info2) {
		t.Fatalf("expected incremental mirror append to preserve board.jsonl file identity")
	}
	if info2.Size() <= info1.Size() {
		t.Fatalf("expected board.jsonl size to grow: %d -> %d", info1.Size(), info2.Size())
	}

	fresh := NewSwarm("mirror-sw-reset", "qwen3.8", now.Add(2*time.Second))
	if _, err := fresh.Add(SwarmAddRequest{Name: "worker", Brief: "Fresh"}, now.Add(2*time.Second)); err != nil {
		t.Fatalf("Add fresh: %v", err)
	}
	if err := SaveSwarmState(dir, fresh); err != nil {
		t.Fatalf("SaveSwarmState fresh: %v", err)
	}
	if d, changed, err := watcher.PollOnce(ctx); err != nil || !changed || !d.Reset {
		t.Fatalf("poll 3 reset: d=%+v changed=%v err=%v", d, changed, err)
	}
	info3, err := os.Stat(boardPath)
	if err != nil {
		t.Fatalf("stat board.jsonl 3: %v", err)
	}
	if os.SameFile(info2, info3) {
		t.Fatalf("expected full resync to atomically replace board.jsonl")
	}
}
