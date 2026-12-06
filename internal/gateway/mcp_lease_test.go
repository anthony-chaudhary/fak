package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"path"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/leaseref"
)

func canonicalTreePrefix(glob string) string {
	g := strings.TrimSpace(strings.ReplaceAll(glob, "\\", "/"))
	g = strings.TrimPrefix(g, "./")
	g = strings.TrimSuffix(g, "/**")
	g = strings.TrimSuffix(g, "/*")
	g = path.Clean(g)
	if g == "." {
		return ""
	}
	return g
}

func canonicalTreesOverlap(a, b []string) bool {
	for _, ga := range a {
		pa := canonicalTreePrefix(ga)
		for _, gb := range b {
			pb := canonicalTreePrefix(gb)
			if pa == "" || pb == "" || pa == pb || strings.HasPrefix(pa, pb+"/") || strings.HasPrefix(pb, pa+"/") {
				return true
			}
		}
	}
	return false
}

func installFencedLeasePlanes(t *testing.T, store *leaseref.Store, clk *nowFunc) {
	t.Helper()
	SetLeasePlaneProviders(
		func(ctx context.Context) (LeasePlaneView, error) {
			now := clk.now()
			live, _, err := store.Live(ctx, now)
			if err != nil {
				return LeasePlaneView{}, err
			}
			b, err := json.Marshal(live)
			if err != nil {
				return LeasePlaneView{}, err
			}
			return LeasePlaneView{ObservedUnix: now.Unix(), LiveLeases: b}, nil
		},
		func(ctx context.Context) (LeasePresenceView, error) {
			now := clk.now()
			sessions, _, err := store.LiveSessions(ctx, now)
			if err != nil {
				return LeasePresenceView{}, err
			}
			sb, err := json.Marshal(sessions)
			if err != nil {
				return LeasePresenceView{}, err
			}
			return LeasePresenceView{
				ObservedUnix:     now.Unix(),
				Sessions:         sb,
				ClassifiedLeases: json.RawMessage("[]"),
			}, nil
		},
	)
	SetLeaseWriteFunc(func(ctx context.Context, op string, req LeaseWriteRequest) (LeaseWriteResult, error) {
		now := clk.now()
		switch op {
		case leaseOpAcquire:
			live, _, err := store.Live(ctx, now)
			if err != nil {
				return LeaseWriteResult{}, err
			}
			for _, existing := range live {
				if existing.ID != req.ID && canonicalTreesOverlap(existing.TreeGlobs, req.TreeGlobs) {
					return LeaseWriteResult{
						OK:                false,
						Reason:            "TREE_OVERLAP",
						Op:                op,
						ID:                req.ID,
						Holder:            existing.Holder,
						CurrentGeneration: existing.Generation,
						Detail:            "overlaps live lease " + existing.ID,
					}, nil
				}
			}
			rec, v, err := store.AcquireFenced(ctx, leaseref.Record{
				ID: req.ID, TreeGlobs: req.TreeGlobs, Holder: req.Holder,
				TTLSeconds: req.TTLSeconds, Description: req.Description,
			}, now)
			if err != nil {
				return LeaseWriteResult{}, err
			}
			return leaseVerdict(op, req, rec, v), nil
		case leaseOpRenew:
			rec, v, err := store.RenewFenced(ctx, req.ID, req.Holder, req.Generation, req.TTLSeconds, now)
			if err != nil {
				return LeaseWriteResult{}, err
			}
			return leaseVerdict(op, req, rec, v), nil
		case leaseOpRelease:
			v, err := store.ReleaseFenced(ctx, req.ID, req.Holder, req.Generation, now)
			if err != nil {
				return LeaseWriteResult{}, err
			}
			return leaseVerdict(op, req, leaseref.Record{}, v), nil
		}
		return LeaseWriteResult{OK: false, Reason: "UNKNOWN_OP", Op: op, ID: req.ID}, nil
	})
	t.Cleanup(func() {
		SetLeasePlaneProviders(nil, nil)
		SetLeaseWriteFunc(nil)
	})
}

func callMCPToolHTTP(t *testing.T, url, name string, args any) (string, *rpcError) {
	t.Helper()
	rawArgs, err := json.Marshal(args)
	if err != nil {
		t.Fatalf("marshal args: %v", err)
	}
	payload, err := json.Marshal(map[string]any{
		"jsonrpc": "2.0",
		"id":      1,
		"method":  "tools/call",
		"params": map[string]any{
			"name":      name,
			"arguments": json.RawMessage(rawArgs),
		},
	})
	if err != nil {
		t.Fatalf("marshal rpc: %v", err)
	}
	resp, err := http.Post(url+"/mcp", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("POST /mcp %s: %v", name, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /mcp %s status = %d, want 200", name, resp.StatusCode)
	}
	var rpcResp struct {
		Result struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"result"`
		Error *rpcError `json:"error"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&rpcResp); err != nil {
		t.Fatalf("decode rpc %s: %v", name, err)
	}
	if rpcResp.Error != nil {
		return "", rpcResp.Error
	}
	if len(rpcResp.Result.Content) == 0 {
		t.Fatalf("empty MCP content for %s", name)
	}
	return rpcResp.Result.Content[0].Text, nil
}

func TestMCPLeaseToolDescriptorsAndAnnotations(t *testing.T) {
	srv := newTestServer(t)
	srv.disableMCPDefer = true
	res, rerr := srv.handleMethod(context.Background(), "tools/list", nil)
	if rerr != nil {
		t.Fatalf("tools/list error: %v", rerr)
	}
	respMap := res.(map[string]any)
	tools := respMap["tools"].([]map[string]any)
	byName := make(map[string]map[string]any, len(tools))
	for _, td := range tools {
		if name, ok := td["name"].(string); ok {
			byName[name] = td
		}
	}

	viewTD, ok := byName["fak_lease_view"]
	if !ok {
		t.Fatal("fak_lease_view missing from tools/list")
	}
	viewAnn := viewTD["annotations"].(map[string]any)
	if viewAnn["readOnly"] != true || viewAnn["idempotent"] != true || viewAnn["consequential"] != false || viewAnn["readOnlyHint"] != true {
		t.Fatalf("fak_lease_view annotations = %v, want readOnly=true idempotent=true consequential=false readOnlyHint=true", viewAnn)
	}

	for _, name := range []string{"fak_lease_acquire", "fak_lease_renew"} {
		td, ok := byName[name]
		if !ok {
			t.Fatalf("%s missing from tools/list", name)
		}
		ann := td["annotations"].(map[string]any)
		if ann["readOnly"] != false || ann["consequential"] != true || ann["readOnlyHint"] == true {
			t.Fatalf("%s annotations = %v, want readOnly=false consequential=true", name, ann)
		}
	}

	relTD, ok := byName["fak_lease_release"]
	if !ok {
		t.Fatal("fak_lease_release missing from tools/list")
	}
	relAnn := relTD["annotations"].(map[string]any)
	if relAnn["readOnly"] != false || relAnn["consequential"] != true || relAnn["destructive"] != true || relAnn["destructiveHint"] != true {
		t.Fatalf("fak_lease_release annotations = %v, want readOnly=false consequential=true destructive=true destructiveHint=true", relAnn)
	}
}

func TestMCPLeaseLifecycleTwoClientsAndHTTPParity(t *testing.T) {
	clk := &nowFunc{}
	clk.unix.Store(2000)
	store := leaseref.NewWithRunner(newMemGit().run, "")
	installFencedLeasePlanes(t, store, clk)

	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var wg sync.WaitGroup
	raceResults := make([]LeaseWriteResult, 2)
	reqs := []LeaseWriteRequest{
		{ID: "lease-a", Holder: "client-a", TreeGlobs: []string{"internal/gateway/**"}, TTLSeconds: 300},
		{ID: "lease-b", Holder: "client-b", TreeGlobs: []string{"internal/gateway/mcp.go"}, TTLSeconds: 300},
	}
	for i := range reqs {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			txt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_acquire", reqs[i])
			if rerr != nil {
				t.Errorf("client %d rpc error: %v", i, rerr)
				return
			}
			if err := json.Unmarshal([]byte(txt), &raceResults[i]); err != nil {
				t.Errorf("client %d decode: %v", i, err)
			}
		}(i)
	}
	wg.Wait()

	var winner LeaseWriteResult
	oks, denied := 0, 0
	for _, r := range raceResults {
		if r.OK {
			oks++
			winner = r
		} else {
			denied++
			if r.Reason != "TREE_OVERLAP" {
				t.Errorf("loser reason = %q, want TREE_OVERLAP", r.Reason)
			}
		}
	}
	if oks != 1 || denied != 1 {
		t.Fatalf("overlap race: oks=%d denied=%d results=%+v", oks, denied, raceResults)
	}
	if winner.Generation != 1 || winner.ObservedUnix == 0 || winner.Source != leaseWriteSource {
		t.Fatalf("unexpected winner result: %+v", winner)
	}

	disjointTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_acquire", LeaseWriteRequest{
		ID: "lease-disjoint", Holder: "client-c", TreeGlobs: []string{"internal/policy/**"}, TTLSeconds: 300,
	})
	if rerr != nil {
		t.Fatalf("disjoint acquire rpc error: %v", rerr)
	}
	var disjointRes LeaseWriteResult
	if err := json.Unmarshal([]byte(disjointTxt), &disjointRes); err != nil || !disjointRes.OK || disjointRes.Generation != 1 {
		t.Fatalf("disjoint acquire = %+v err=%v", disjointRes, err)
	}

	viewTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_view", LeaseViewRequest{IncludeSessions: true})
	if rerr != nil {
		t.Fatalf("fak_lease_view rpc error: %v", rerr)
	}
	var mcpView LeaseViewResponse
	if err := json.Unmarshal([]byte(viewTxt), &mcpView); err != nil {
		t.Fatalf("decode mcp view: %v", err)
	}
	httpResp, err := http.Get(ts.URL + "/v1/leases")
	if err != nil {
		t.Fatalf("GET /v1/leases: %v", err)
	}
	defer httpResp.Body.Close()
	var httpView LeasesResponse
	if err := json.NewDecoder(httpResp.Body).Decode(&httpView); err != nil {
		t.Fatalf("decode http view: %v", err)
	}
	if mcpView.Source != httpView.Source || mcpView.ObservedUnix != httpView.ObservedUnix || string(mcpView.LiveLeases) != string(httpView.LiveLeases) {
		t.Fatalf("MCP/HTTP view mismatch: mcp=%+v http=%+v", mcpView, httpView)
	}
	var liveList []leaseref.Record
	if err := json.Unmarshal(mcpView.LiveLeases, &liveList); err != nil || len(liveList) != 2 {
		t.Fatalf("live leases = %d (%s), want 2", len(liveList), string(mcpView.LiveLeases))
	}

	staleRenewTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_renew", LeaseWriteRequest{
		ID: winner.ID, Holder: winner.Holder, Generation: 99, TTLSeconds: 300,
	})
	if rerr != nil {
		t.Fatalf("stale renew rpc error: %v", rerr)
	}
	var staleRenewRes LeaseWriteResult
	if err := json.Unmarshal([]byte(staleRenewTxt), &staleRenewRes); err != nil || staleRenewRes.OK {
		t.Fatalf("stale renew should be denied as value, got %+v err=%v", staleRenewRes, err)
	}

	renewTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_renew", LeaseWriteRequest{
		ID: winner.ID, Holder: winner.Holder, Generation: winner.Generation, TTLSeconds: 600,
	})
	if rerr != nil {
		t.Fatalf("renew rpc error: %v", rerr)
	}
	var renewRes LeaseWriteResult
	if err := json.Unmarshal([]byte(renewTxt), &renewRes); err != nil || !renewRes.OK || renewRes.Generation != winner.Generation {
		t.Fatalf("renew = %+v err=%v, want OK generation=%d", renewRes, err, winner.Generation)
	}

	staleRelTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_release", LeaseWriteRequest{
		ID: winner.ID, Holder: winner.Holder, Generation: winner.Generation + 1,
	})
	if rerr != nil {
		t.Fatalf("stale release rpc error: %v", rerr)
	}
	var staleRelRes LeaseWriteResult
	if err := json.Unmarshal([]byte(staleRelTxt), &staleRelRes); err != nil || staleRelRes.OK {
		t.Fatalf("stale release should be refused, got %+v err=%v", staleRelRes, err)
	}

	relTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_release", LeaseWriteRequest{
		ID: winner.ID, Holder: winner.Holder, Generation: renewRes.Generation,
	})
	if rerr != nil {
		t.Fatalf("release rpc error: %v", rerr)
	}
	var relRes LeaseWriteResult
	if err := json.Unmarshal([]byte(relTxt), &relRes); err != nil || !relRes.OK {
		t.Fatalf("release = %+v err=%v, want OK", relRes, err)
	}

	reacqTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_acquire", LeaseWriteRequest{
		ID: winner.ID, Holder: winner.Holder, TreeGlobs: winner.TreeGlobs, TTLSeconds: 300,
	})
	if rerr != nil {
		t.Fatalf("reacquire rpc error: %v", rerr)
	}
	var reacqRes LeaseWriteResult
	if err := json.Unmarshal([]byte(reacqTxt), &reacqRes); err != nil || !reacqRes.OK || reacqRes.Generation != 2 {
		t.Fatalf("reacquire = %+v err=%v, want OK generation=2", reacqRes, err)
	}

	abaRelTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_release", LeaseWriteRequest{
		ID: winner.ID, Holder: winner.Holder, Generation: 1,
	})
	if rerr != nil {
		t.Fatalf("aba stale release rpc error: %v", rerr)
	}
	var abaRelRes LeaseWriteResult
	if err := json.Unmarshal([]byte(abaRelTxt), &abaRelRes); err != nil || abaRelRes.OK {
		t.Fatalf("aba stale gen-1 release should be refused, got %+v err=%v", abaRelRes, err)
	}

	rel2Txt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_release", LeaseWriteRequest{
		ID: winner.ID, Holder: winner.Holder, Generation: reacqRes.Generation,
	})
	if rerr != nil {
		t.Fatalf("release gen-2 rpc error: %v", rerr)
	}
	var rel2Res LeaseWriteResult
	if err := json.Unmarshal([]byte(rel2Txt), &rel2Res); err != nil || !rel2Res.OK {
		t.Fatalf("release gen-2 = %+v err=%v, want OK", rel2Res, err)
	}

	afterViewTxt, rerr := callMCPToolHTTP(t, ts.URL, "fak_lease_view", map[string]any{})
	if rerr != nil {
		t.Fatalf("after release view error: %v", rerr)
	}
	var afterView LeaseViewResponse
	if err := json.Unmarshal([]byte(afterViewTxt), &afterView); err != nil {
		t.Fatalf("decode after view: %v", err)
	}
	var afterList []leaseref.Record
	if err := json.Unmarshal(afterView.LiveLeases, &afterList); err != nil || len(afterList) != 1 || afterList[0].ID != "lease-disjoint" {
		t.Fatalf("after release leases = %+v, want only lease-disjoint", afterList)
	}
}

func TestMCPLeasePrincipalBindingAndFailClosedUnwired(t *testing.T) {
	clk := &nowFunc{}
	clk.unix.Store(3000)
	store := leaseref.NewWithRunner(newMemGit().run, "")
	installFencedLeasePlanes(t, store, clk)

	srv := newTestServer(t)
	authCtx := WithPrincipal(context.Background(), "auth-session-1")

	_, rerr := srv.callLeaseWriteTool(authCtx, leaseOpAcquire, json.RawMessage(`{"id":"p-1","holder":"spoofed","tree_globs":["internal/a/**"]}`))
	if rerr == nil {
		t.Fatal("mismatched holder must fail closed")
	}

	res, rerr := srv.callLeaseWriteTool(authCtx, leaseOpAcquire, json.RawMessage(`{"id":"p-1","tree_globs":["internal/a/**"],"ttl_seconds":60}`))
	if rerr != nil {
		t.Fatalf("principal-bound acquire failed: %v", rerr)
	}
	content := res.(map[string]any)["content"].([]map[string]any)[0]["text"].(string)
	var acq LeaseWriteResult
	if err := json.Unmarshal([]byte(content), &acq); err != nil || !acq.OK || acq.Holder != "auth-session-1" {
		t.Fatalf("principal-bound acquire = %+v err=%v", acq, err)
	}

	SetLeasePlaneProviders(nil, nil)
	SetLeaseWriteFunc(nil)

	if _, rerr := srv.callLeaseViewTool(context.Background(), json.RawMessage(`{}`)); rerr == nil {
		t.Fatal("unwired fak_lease_view must fail closed")
	}
	if _, rerr := srv.callLeaseWriteTool(context.Background(), leaseOpAcquire, json.RawMessage(`{"id":"u-1","holder":"c","tree_globs":["internal/b/**"]}`)); rerr == nil {
		t.Fatal("unwired fak_lease_acquire must fail closed")
	}

	SetLeasePlaneProviders(func(context.Context) (LeasePlaneView, error) {
		return LeasePlaneView{}, errors.New("store unreachable")
	}, nil)
	if _, rerr := srv.callLeaseViewTool(context.Background(), json.RawMessage(`{}`)); rerr == nil || rerr.Code != rpcInternalError {
		t.Fatalf("unreachable lease plane must fail closed with internal error, got %v", rerr)
	}
}
