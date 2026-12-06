package gateway

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestGatewayWatcherEventsSSEAndMCP(t *testing.T) {
	srv := &Server{
		reloadPolicy: func(_ context.Context) (PolicyReloadResponse, error) {
			return PolicyReloadResponse{Reloaded: true, Summary: "guard-ok"}, nil
		},
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/fak/events", srv.handleFakEvents)
	mux.HandleFunc("/v1/fak/mcp", srv.handleFakControlMCP)
	ts := httptest.NewServer(mux)
	defer ts.Close()

	srv.PublishWatcherEvent(WatcherEvent{
		Subsystem:         "route",
		Status:            "rejected",
		Path:              "route.json",
		Error:             "invalid route json",
		LastGoodPreserved: true,
		Rejects:           1,
	})

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, ts.URL+"/v1/fak/events?stream=1", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("GET /v1/fak/events?stream=1: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("SSE status = %d, want 200", resp.StatusCode)
	}
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/event-stream") {
		t.Fatalf("SSE Content-Type = %q", ct)
	}

	readNextSSE := func(sc *bufio.Scanner) WatcherEvent {
		t.Helper()
		for sc.Scan() {
			line := sc.Text()
			if strings.HasPrefix(line, "data: ") {
				var ev WatcherEvent
				if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
					t.Fatalf("unmarshal SSE data: %v", err)
				}
				return ev
			}
		}
		t.Fatalf("SSE stream ended before event: %v", sc.Err())
		return WatcherEvent{}
	}

	sc := bufio.NewScanner(resp.Body)
	ev1 := readNextSSE(sc)
	if ev1.Subsystem != "route" || ev1.Status != "rejected" || !ev1.LastGoodPreserved || ev1.Error == "" {
		t.Fatalf("unexpected backlog SSE event: %+v", ev1)
	}

	srv.PublishWatcherEvent(WatcherEvent{
		Subsystem:         "kv",
		Status:            "rejected",
		Path:              "prompts.json",
		Error:             "bad prompt set",
		LastGoodPreserved: true,
		Rejects:           1,
	})
	ev2 := readNextSSE(sc)
	if ev2.Subsystem != "kv" || ev2.Status != "rejected" || !ev2.LastGoodPreserved || ev2.Seq <= ev1.Seq {
		t.Fatalf("unexpected live SSE event: %+v", ev2)
	}

	postMCP := func(body string) fakMCPResponse {
		t.Helper()
		r, err := http.Post(ts.URL+"/v1/fak/mcp", "application/json", bytes.NewBufferString(body))
		if err != nil {
			t.Fatalf("POST /v1/fak/mcp: %v", err)
		}
		defer r.Body.Close()
		var out fakMCPResponse
		if err := json.NewDecoder(r.Body).Decode(&out); err != nil {
			t.Fatalf("decode mcp response: %v", err)
		}
		if out.Error != nil {
			t.Fatalf("unexpected MCP RPC error: %+v", out.Error)
		}
		return out
	}

	initResp := postMCP(`{"jsonrpc":"2.0","id":1,"method":"initialize"}`)
	if initResp.Result == nil {
		t.Fatalf("initialize result is nil")
	}

	listResp := postMCP(`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`)
	rawList, _ := json.Marshal(listResp.Result)
	for _, want := range []string{"fak_events", "fak_watchers_status", "fak_route_reload", "fak_kv_reload", "fak_policy_reload"} {
		if !strings.Contains(string(rawList), want) {
			t.Fatalf("tools/list missing %q: %s", want, rawList)
		}
	}

	eventsResp := postMCP(`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"fak_events","arguments":{"subsystem":"kv"}}}`)
	rawEvents, _ := json.Marshal(eventsResp.Result)
	if !strings.Contains(string(rawEvents), "bad prompt set") {
		t.Fatalf("fak_events tool missing kv event: %s", rawEvents)
	}

	polResp := postMCP(`{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"fak_policy_reload","arguments":{}}}`)
	rawPol, _ := json.Marshal(polResp.Result)
	if !strings.Contains(string(rawPol), "guard-ok") {
		t.Fatalf("fak_policy_reload result missing guard-ok: %s", rawPol)
	}

	ev3 := readNextSSE(sc)
	if ev3.Subsystem != "guard" || ev3.Status != "reloaded" || ev3.Detail != "guard-ok" {
		t.Fatalf("expected guard reloaded SSE event, got %+v", ev3)
	}
}
