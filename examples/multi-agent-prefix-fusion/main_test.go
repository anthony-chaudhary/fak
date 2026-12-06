package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
)

func TestInProcessPrefixFusion(t *testing.T) {
	cfg := config{
		Agents: 5,
		Turns:  4,
		Prefix: 64,
		Suffix: 16,
		Layers: 2,
		Hidden: 64,
		Reps:   1,
		Seed:   7,
	}
	r, err := runInProcess(cfg)
	if err != nil {
		t.Fatalf("runInProcess failed: %v", err)
	}
	if !r.FakPrefixFusion.Correctness || !r.WarmPerAgentKV.Correctness || !r.NaiveStateless.Correctness {
		t.Fatalf("expected bit-identical correctness across all arms: %+v", r)
	}
	if r.FakPrefixFusion.MaxAbsDiff != 0 {
		t.Fatalf("MaxAbsDiff = %g, want 0", r.FakPrefixFusion.MaxAbsDiff)
	}
	if r.FakPrefixFusion.CoalescedLeaders != 1 || r.FakPrefixFusion.CoalescedFollowers != 4 {
		t.Fatalf("leaders=%d followers=%d, want 1/4", r.FakPrefixFusion.CoalescedLeaders, r.FakPrefixFusion.CoalescedFollowers)
	}
	wantFakPrefill := cfg.Prefix + cfg.Agents*cfg.Turns*cfg.Suffix
	wantWarmPrefill := cfg.Agents*cfg.Prefix + cfg.Agents*cfg.Turns*cfg.Suffix
	if r.FakPrefixFusion.PrefillTokens != wantFakPrefill {
		t.Fatalf("fak prefill=%d, want %d", r.FakPrefixFusion.PrefillTokens, wantFakPrefill)
	}
	if r.WarmPerAgentKV.PrefillTokens != wantWarmPrefill {
		t.Fatalf("warm prefill=%d, want %d", r.WarmPerAgentKV.PrefillTokens, wantWarmPrefill)
	}
	if !(r.FakPrefixFusion.PrefillTokens < r.WarmPerAgentKV.PrefillTokens && r.WarmPerAgentKV.PrefillTokens < r.NaiveStateless.PrefillTokens) {
		t.Fatalf("unexpected ordering: fak=%d warm=%d naive=%d",
			r.FakPrefixFusion.PrefillTokens, r.WarmPerAgentKV.PrefillTokens, r.NaiveStateless.PrefillTokens)
	}
}

func TestHTTPBenchmarkMockEndpoints(t *testing.T) {
	makeSrv := func(cached int, hits *atomic.Int64) *httptest.Server {
		return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hits.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(map[string]any{
				"id": "chatcmpl-test",
				"choices": []map[string]any{
					{"index": 0, "message": map[string]string{"role": "assistant", "content": "ok"}},
				},
				"usage": map[string]any{
					"prompt_tokens":     256,
					"completion_tokens": 8,
					"prompt_tokens_details": map[string]any{
						"cached_tokens": cached,
					},
				},
			})
		}))
	}

	var fakHits, sgHits, vllmHits atomic.Int64
	sFak := makeSrv(224, &fakHits)
	defer sFak.Close()
	sSG := makeSrv(128, &sgHits)
	defer sSG.Close()
	sVLLM := makeSrv(128, &vllmHits)
	defer sVLLM.Close()

	cfg := config{
		Agents:    3,
		Turns:     2,
		ModelName: "mock",
		FakURL:    sFak.URL,
		SGLangURL: sSG.URL,
		VLLMURL:   sVLLM.URL,
	}
	res := runHTTPBenchmark(context.Background(), sFak.Client(), cfg, collectEndpoints(cfg))
	if len(res) != 3 {
		t.Fatalf("got %d endpoint results, want 3", len(res))
	}
	for _, r := range res {
		if r.Requests != 6 || r.Errors != 0 {
			t.Fatalf("%s: requests=%d errors=%d", r.Name, r.Requests, r.Errors)
		}
	}
	if fakHits.Load() != 6 || sgHits.Load() != 6 || vllmHits.Load() != 6 {
		t.Fatalf("unexpected hit counts: %d/%d/%d", fakHits.Load(), sgHits.Load(), vllmHits.Load())
	}
}

func TestCLIRunJSONAndCheck(t *testing.T) {
	var out, errBuf bytes.Buffer
	rc := run(&out, &errBuf, []string{"-agents", "3", "-turns", "2", "-prefix", "48", "-suffix", "8", "-layers", "2", "-hidden", "64", "-reps", "1", "-check", "-json"})
	if rc != 0 {
		t.Fatalf("run rc=%d stderr=%s", rc, errBuf.String())
	}
	var got receipt
	if err := json.Unmarshal(out.Bytes(), &got); err != nil {
		t.Fatalf("json decode failed: %v\n%s", err, out.String())
	}
	if got.Schema != receiptSchema {
		t.Fatalf("schema=%q, want %q", got.Schema, receiptSchema)
	}
}
