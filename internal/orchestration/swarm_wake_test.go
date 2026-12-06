package orchestration

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestSwarmWakeStoppedWorkerOnMentionWithForkAndReply(t *testing.T) {
	dir := t.TempDir()
	t0 := time.Date(2026, 12, 6, 5, 0, 0, 0, time.UTC)

	trPath := filepath.Join(dir, "lead-dev.jsonl")
	trContent := `{"step_index":0,"type":"USER_INPUT","content":"Audit cache key stability"}` + "\n" +
		`{"step_index":1,"type":"PLANNER_RESPONSE","content":"Found missing tenant salt","tool_calls":[]}` + "\n"
	if err := os.WriteFile(trPath, []byte(trContent), 0o600); err != nil {
		t.Fatalf("WriteFile transcript: %v", err)
	}

	st := NewSwarm("wake-fork-sw", "qwen3.8", t0)
	if _, err := st.Add(SwarmAddRequest{
		Name:           "lead-dev",
		Brief:          "Lead audit",
		TranscriptPath: trPath,
	}, t0); err != nil {
		t.Fatalf("Add lead-dev: %v", err)
	}
	if _, _, err := st.CreateChannel("coordinator", "secret", "Restricted", t0); err != nil {
		t.Fatalf("CreateChannel: %v", err)
	}
	if _, _, err := st.PostInChannel("coordinator", "secret", "Hidden secret post", t0); err != nil {
		t.Fatalf("PostInChannel secret: %v", err)
	}
	if _, _, err := st.Post("lead-dev", "@coordinator ready for helper fork", t0.Add(time.Second)); err != nil {
		t.Fatalf("Post lead-dev: %v", err)
	}
	if _, err := st.Add(SwarmAddRequest{
		Actor:    "lead-dev",
		Name:     "helper",
		Brief:    "Verify tenant salt",
		ForkFrom: "lead-dev",
	}, t0.Add(2*time.Second)); err != nil {
		t.Fatalf("Add helper: %v", err)
	}
	if _, err := st.SetState("coordinator", "helper", SwarmStateStopped, t0.Add(3*time.Second)); err != nil {
		t.Fatalf("SetState stopped: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState: %v", err)
	}

	var capturedReq SwarmWakeTurnRequest
	post, woken, execs, err := PostAndWake(context.Background(), SwarmWakeConfig{
		Dir:         dir,
		MaxTurns:    1,
		TurnTimeout: 2 * time.Second,
		Now:         func() time.Time { return t0.Add(4 * time.Second) },
		Runner: func(_ context.Context, req SwarmWakeTurnRequest) (SwarmWakeTurnResult, error) {
			capturedReq = req
			return SwarmWakeTurnResult{
				Reply:     "@coordinator verified tenant salt from forked context",
				StepsUsed: 1,
			}, nil
		},
	}, "coordinator", SwarmChannelMain, "@helper please verify tenant salt fix")
	if err != nil {
		t.Fatalf("PostAndWake: %v", err)
	}
	if len(woken) != 1 || woken[0] != "helper" {
		t.Fatalf("expected woken=[helper], got %v", woken)
	}
	if len(execs) != 1 || execs[0].FromState != SwarmStateStopped || execs[0].EndState != SwarmStateWaiting || !execs[0].ForkSeeded || execs[0].ReplySeq == 0 {
		t.Fatalf("unexpected execution receipt: %+v", execs)
	}
	if capturedReq.Member.State != SwarmStateWorking || capturedReq.TriggerPost.Seq != post.Seq {
		t.Fatalf("unexpected runner request member/trigger: %+v", capturedReq)
	}
	if capturedReq.ForkHistory == nil || capturedReq.ForkHistory.SourceMember != "lead-dev" || capturedReq.ForkHistory.TranscriptSteps != 2 {
		t.Fatalf("expected materialized fork history from lead-dev, got %+v", capturedReq.ForkHistory)
	}
	var sawTranscript, sawSecret bool
	for _, msg := range capturedReq.ForkHistory.Messages {
		if strings.Contains(msg.Content, "Found missing tenant salt") {
			sawTranscript = true
		}
		if strings.Contains(msg.Content, "Hidden secret post") {
			sawSecret = true
		}
	}
	if !sawTranscript || sawSecret {
		t.Fatalf("fork history isolation failed: sawTranscript=%v sawSecret=%v msgs=%+v", sawTranscript, sawSecret, capturedReq.ForkHistory.Messages)
	}
	if _, err := os.Stat(filepath.Join(dir, "forks", "helper.json")); err != nil {
		t.Fatalf("expected persisted fork seed file: %v", err)
	}

	after, err := LoadSwarmState(dir)
	if err != nil {
		t.Fatalf("LoadSwarmState: %v", err)
	}
	hIdx := after.memberIndex("helper")
	if hIdx < 0 || after.Members[hIdx].State != SwarmStateWaiting || after.Members[hIdx].LastReadSeq < post.Seq {
		t.Fatalf("expected helper returned to waiting with updated LastReadSeq, got %+v", after.Members[hIdx])
	}
	lastPost := after.Board[len(after.Board)-1]
	if lastPost.Author != "helper" || !strings.Contains(lastPost.Body, "verified tenant salt") {
		t.Fatalf("expected helper reply posted to board, got %+v", lastPost)
	}
}

func TestSwarmWakeWatcherLiveBoardLoop(t *testing.T) {
	dir := t.TempDir()
	t0 := time.Date(2026, 12, 6, 5, 30, 0, 0, time.UTC)
	st := NewSwarm("live-watch-sw", "qwen3.8", t0)
	if _, err := st.Add(SwarmAddRequest{Name: "worker", Brief: "Standby"}, t0); err != nil {
		t.Fatalf("Add: %v", err)
	}
	if _, err := st.MarkRead("worker", st.NextSeq, t0); err != nil {
		t.Fatalf("MarkRead: %v", err)
	}
	if _, err := st.SetState("coordinator", "worker", SwarmStateStopped, t0); err != nil {
		t.Fatalf("SetState stopped: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState: %v", err)
	}

	var runs atomic.Int32
	watcher, err := NewSwarmWakeWatcher(SwarmWakeConfig{
		Dir:         dir,
		TurnTimeout: 2 * time.Second,
		Runner: func(_ context.Context, req SwarmWakeTurnRequest) (SwarmWakeTurnResult, error) {
			runs.Add(1)
			return SwarmWakeTurnResult{
				Reply:     "@coordinator live-watcher-ack",
				StepsUsed: 1,
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("NewSwarmWakeWatcher: %v", err)
	}

	if execs, err := watcher.PollOnce(context.Background()); err != nil || len(execs) != 0 {
		t.Fatalf("expected no initial executions on already-read brief, got execs=%+v err=%v", execs, err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	runDone := make(chan error, 1)
	go func() {
		runDone <- watcher.Run(ctx, 20*time.Millisecond)
	}()

	if _, _, err := st.Post("coordinator", "@worker run live check", t0.Add(time.Second)); err != nil {
		t.Fatalf("Post: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState 2: %v", err)
	}

	deadline := time.Now().Add(4 * time.Second)
	for time.Now().Before(deadline) {
		if runs.Load() > 0 {
			loaded, err := loadSwarmStateRetry(dir)
			if err == nil && len(loaded.Board) >= 3 {
				last := loaded.Board[len(loaded.Board)-1]
				if last.Author == "worker" && strings.Contains(last.Body, "live-watcher-ack") {
					cancel()
					errRun := <-runDone
					if errRun != nil && !errors.Is(errRun, context.Canceled) {
						t.Fatalf("watcher Run error: %v", errRun)
					}
					wIdx := loaded.memberIndex("worker")
					if loaded.Members[wIdx].State != SwarmStateWaiting {
						t.Fatalf("expected worker back in waiting sleep, got %s", loaded.Members[wIdx].State)
					}
					return
				}
			}
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for live watcher to wake stopped worker and post reply (runs=%d)", runs.Load())
}

func TestSwarmWakeTurnTimeoutAndErrorStopsCleanly(t *testing.T) {
	dir := t.TempDir()
	t0 := time.Date(2026, 12, 6, 6, 0, 0, 0, time.UTC)
	st := NewSwarm("wake-timeout-sw", "qwen3.8", t0)
	if _, err := st.Add(SwarmAddRequest{Name: "slow", Brief: "Run"}, t0); err != nil {
		t.Fatalf("Add: %v", err)
	}
	if _, err := st.SetState("coordinator", "slow", SwarmStateStopped, t0); err != nil {
		t.Fatalf("SetState stopped: %v", err)
	}
	if err := SaveSwarmState(dir, st); err != nil {
		t.Fatalf("SaveSwarmState: %v", err)
	}

	_, _, execs, err := PostAndWake(context.Background(), SwarmWakeConfig{
		Dir:         dir,
		TurnTimeout: 40 * time.Millisecond,
		Runner: func(ctx context.Context, _ SwarmWakeTurnRequest) (SwarmWakeTurnResult, error) {
			<-ctx.Done()
			return SwarmWakeTurnResult{}, ctx.Err()
		},
	}, "coordinator", SwarmChannelMain, "@slow start")
	if err != nil {
		t.Fatalf("PostAndWake: %v", err)
	}
	if len(execs) != 1 || execs[0].EndState != SwarmStateStopped || execs[0].Err == "" || execs[0].ReplySeq == 0 {
		t.Fatalf("expected stopped + error post on timeout, got %+v", execs)
	}
}
