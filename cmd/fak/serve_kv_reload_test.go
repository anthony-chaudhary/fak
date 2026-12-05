package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/gateway"
)

type fakeServeKVPlanner struct {
	mu          sync.Mutex
	warmCalls   []string
	warmInputs  []agent.WarmPrefixInputs
	restoreOpts []agent.PriorSessionReloadOptions
	restoreRep  agent.PriorSessionReloadReport
	drained     bool
}

func (p *fakeServeKVPlanner) DeriveWarmPrefix(tenant, agentName string, in agent.WarmPrefixInputs) (agent.WarmPrefixSpec, error) {
	h := sha256.New()
	_, _ = h.Write([]byte(tenant))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write([]byte(agentName))
	_, _ = h.Write([]byte{0})
	_, _ = h.Write(in.Instructions)
	for _, b := range in.SystemBlocks {
		_, _ = h.Write(b)
	}
	id := "sha256:" + hex.EncodeToString(h.Sum(nil))
	return agent.WarmPrefixSpec{
		StableTokens: 16,
		Identity:     id,
	}, nil
}

func (p *fakeServeKVPlanner) SetWarmPrefixInputs(in agent.WarmPrefixInputs) {
	p.mu.Lock()
	p.warmInputs = append(p.warmInputs, in)
	p.mu.Unlock()
}

func (p *fakeServeKVPlanner) WarmPrefix(_ context.Context, spec agent.WarmPrefixSpec) (agent.WarmReceipt, error) {
	p.mu.Lock()
	p.warmCalls = append(p.warmCalls, spec.Identity)
	p.mu.Unlock()
	return agent.WarmReceipt{
		Ready:           true,
		Status:          agent.WarmStatusReady,
		Identity:        spec.Identity,
		RequestedTokens: 16,
		AdmittedTokens:  16,
		RestoredTokens:  16,
		PrefilledTokens: 16,
		ZeroGenerated:   true,
	}, nil
}

func (p *fakeServeKVPlanner) RestorePriorSessions(_ context.Context, opts agent.PriorSessionReloadOptions) (agent.PriorSessionReloadReport, error) {
	p.mu.Lock()
	p.restoreOpts = append(p.restoreOpts, opts)
	rep := p.restoreRep
	p.mu.Unlock()
	return rep, nil
}

func (p *fakeServeKVPlanner) DrainConversationState(_ time.Duration) (int, int) {
	p.mu.Lock()
	p.drained = true
	p.mu.Unlock()
	return 1, 0
}

func TestServeKVReloadStartupAndWatcher(t *testing.T) {
	dir := t.TempDir()
	promptPath := filepath.Join(dir, "prompts.json")
	writePrompt := func(instA, instB string) {
		body, _ := json.Marshal(map[string]any{
			"version": 1,
			"entries": []map[string]any{
				{"id": "a", "instructions": instA, "priority": 10},
				{"id": "b", "instructions": instB, "priority": 5},
			},
		})
		if err := os.WriteFile(promptPath, body, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	writePrompt("alpha-v1", "beta-v1")

	planner := &fakeServeKVPlanner{
		restoreRep: agent.PriorSessionReloadReport{
			Scanned:        2,
			Restored:       2,
			RestoredTokens: 64,
		},
	}
	var logBuf bytes.Buffer
	ctrl := newKVReloadController(planner, kvReloadConfig{
		ReloadSessions:    true,
		ReloadSessionsMax: 4,
		PromptSetPath:     promptPath,
		HotReload:         true,
		HotReloadInterval: 20 * time.Millisecond,
	}, &logBuf)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	ctrl.RunStartup(ctx)
	st := ctrl.Status()
	if !st.Configured || st.Generation != 1 || st.Reloads != 1 {
		t.Fatalf("unexpected startup status: %+v", st)
	}
	if len(planner.warmCalls) != 2 {
		t.Fatalf("expected 2 initial warm calls, got %d", len(planner.warmCalls))
	}

	go ctrl.RunWatcher(ctx)

	writePrompt("alpha-v2", "beta-v1")
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if ctrl.Status().Generation >= 2 {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	st = ctrl.Status()
	if st.Generation != 2 {
		t.Fatalf("expected watcher to bump generation to 2, got %+v", st)
	}
	planner.mu.Lock()
	calls := len(planner.warmCalls)
	planner.mu.Unlock()
	if calls != 3 {
		t.Fatalf("expected diff-aware reload to warm only 1 changed entry (total 3), got %d", calls)
	}

	if err := os.WriteFile(promptPath, []byte("{bad-json"), 0o600); err != nil {
		t.Fatal(err)
	}
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if ctrl.Status().Rejects >= 1 {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	st = ctrl.Status()
	if st.Rejects < 1 || st.Generation != 2 || st.LastError == "" {
		t.Fatalf("expected reject with generation preserved at 2, got %+v", st)
	}

	drainServeConversationState(planner, &logBuf)
	if !planner.drained {
		t.Fatalf("expected DrainConversationState to be called")
	}
}

func TestServeKVReloadHTTPEndpoints(t *testing.T) {
	planner := &fakeServeKVPlanner{}
	ctrl := newKVReloadController(planner, kvReloadConfig{
		ReloadSessions: false,
		DefaultTenant:  "serve-local",
	}, nil)

	srv, err := gateway.New(gateway.Config{})
	if err != nil {
		t.Fatal(err)
	}
	srv.SetKVReloader(ctrl)

	body, _ := json.Marshal(gateway.KVReloadRequest{
		Mode: "prompt_set",
		Entries: []gateway.KVReloadEntry{
			{ID: "inline-1", Instructions: "hello world", Fresh: true},
		},
	})
	h := srv.Handler()
	req := httptest.NewRequest(http.MethodPost, "/v1/fak/kv/reload", bytes.NewReader(body))
	rr := httptest.NewRecorder()
	h.ServeHTTP(rr, req)
	if rr.Code != http.StatusOK {
		t.Fatalf("POST /v1/fak/kv/reload status=%d body=%s", rr.Code, rr.Body.String())
	}
	if strings.Contains(rr.Body.String(), "hello world") {
		t.Fatalf("response leaked prompt text: %s", rr.Body.String())
	}

	getReq := httptest.NewRequest(http.MethodGet, "/v1/fak/kv/reload", nil)
	getRR := httptest.NewRecorder()
	h.ServeHTTP(getRR, getReq)
	if getRR.Code != http.StatusOK {
		t.Fatalf("GET /v1/fak/kv/reload status=%d", getRR.Code)
	}
	var got gateway.KVReloadStatus
	if err := json.Unmarshal(getRR.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	if !got.Configured || got.Generation != 1 || got.Reloads != 1 {
		t.Fatalf("unexpected GET status: %+v", got)
	}
}
