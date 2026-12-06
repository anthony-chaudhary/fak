package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
	_ "github.com/anthony-chaudhary/fak/internal/registrations"
)

func TestServeWatchersUnifiedEventsSSEAndMCP(t *testing.T) {
	dir := t.TempDir()
	manifestPath := filepath.Join(dir, "route.json")
	m := modelroute.Manifest{
		Version: modelroute.Version,
		Default: modelroute.Plan{Members: []modelroute.Member{{Model: "good-model", Role: "primary"}}},
	}
	if err := os.WriteFile(manifestPath, m.JSON(), 0o600); err != nil {
		t.Fatalf("write manifest: %v", err)
	}
	loaded, err := modelroute.LoadManifest(manifestPath)
	if err != nil {
		t.Fatalf("LoadManifest: %v", err)
	}

	srv, err := gateway.New(gateway.Config{
		ExposeProfile: "headless",
		RouteManifest: &loaded,
	})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	defer srv.Close()

	watchCtx, watchCancel := context.WithCancel(context.Background())
	defer watchCancel()
	watcher := armRouteHotReload(watchCtx, srv, manifestPath, "")
	if watcher == nil {
		t.Fatalf("armRouteHotReload returned nil")
	}

	badPromptPath := filepath.Join(dir, "prompts.json")
	if err := os.WriteFile(badPromptPath, []byte("{bad-json"), 0o600); err != nil {
		t.Fatalf("write bad prompts: %v", err)
	}
	kvCtrl := newKVReloadController(nil, kvReloadConfig{
		PromptSetPath: badPromptPath,
		HotReload:     false,
	}, io.Discard)
	kvCtrl.SetEventSink(func(ev gateway.WatcherEvent) {
		srv.PublishWatcherEvent(ev)
	})
	srv.SetKVReloader(kvCtrl)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	sseCtx, sseCancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer sseCancel()
	sseReq, err := http.NewRequestWithContext(sseCtx, http.MethodGet, ts.URL+"/v1/fak/events?stream=1", nil)
	if err != nil {
		t.Fatalf("NewRequest SSE: %v", err)
	}
	sseResp, err := http.DefaultClient.Do(sseReq)
	if err != nil {
		t.Fatalf("GET /v1/fak/events?stream=1: %v", err)
	}
	defer sseResp.Body.Close()
	if sseResp.StatusCode != http.StatusOK {
		t.Fatalf("SSE status = %d, want 200", sseResp.StatusCode)
	}

	sc := bufio.NewScanner(sseResp.Body)
	nextEvent := func() gateway.WatcherEvent {
		t.Helper()
		for sc.Scan() {
			line := sc.Text()
			if strings.HasPrefix(line, "data: ") {
				var ev gateway.WatcherEvent
				if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
					t.Fatalf("unmarshal SSE event: %v", err)
				}
				return ev
			}
		}
		t.Fatalf("SSE stream closed before event: %v", sc.Err())
		return gateway.WatcherEvent{}
	}

	if err := os.WriteFile(manifestPath, []byte("{malformed-route"), 0o600); err != nil {
		t.Fatalf("corrupt manifest: %v", err)
	}
	evRoute := watcher.Reload()
	if evRoute.Err == nil {
		t.Fatalf("expected malformed route reload to fail")
	}
	sseRoute := nextEvent()
	if sseRoute.Subsystem != "route" || sseRoute.Status != "rejected" || !sseRoute.LastGoodPreserved || sseRoute.Error == "" {
		t.Fatalf("unexpected route SSE event: %+v", sseRoute)
	}
	if got := srv.RouteLive().Manifest().Default.Members[0].Model; got != "good-model" {
		t.Fatalf("last-good route policy not preserved: got %q, want good-model", got)
	}

	_, kvErr := kvCtrl.Reload(context.Background(), gateway.KVReloadRequest{Mode: "invalid_mode", PromptSetPath: badPromptPath})
	if kvErr == nil {
		t.Fatalf("expected invalid KV reload mode to fail")
	}
	sseKV := nextEvent()
	if sseKV.Subsystem != "kv" || sseKV.Status != "rejected" || !sseKV.LastGoodPreserved || sseKV.Error == "" {
		t.Fatalf("unexpected kv SSE event: %+v", sseKV)
	}

	mcpReq := `{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"fak_events","arguments":{}}}`
	mcpResp, err := http.Post(ts.URL+"/v1/fak/mcp", "application/json", bytes.NewBufferString(mcpReq))
	if err != nil {
		t.Fatalf("POST /v1/fak/mcp: %v", err)
	}
	defer mcpResp.Body.Close()
	if mcpResp.StatusCode != http.StatusOK {
		t.Fatalf("MCP status = %d, want 200", mcpResp.StatusCode)
	}
	bodyBytes, _ := io.ReadAll(mcpResp.Body)
	bodyStr := string(bodyBytes)
	if !strings.Contains(bodyStr, `"subsystem":"route"`) || !strings.Contains(bodyStr, `"subsystem":"kv"`) {
		t.Fatalf("MCP fak_events missing route/kv diagnostics: %s", bodyStr)
	}
}
