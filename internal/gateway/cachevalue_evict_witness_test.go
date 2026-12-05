package gateway

import (
	"context"
	"strconv"
	"strings"
	"testing"
	"time"

	"net/http/httptest"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/internal/cachevalueledger"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type cacheValueWitnessPlanner struct {
	*recordingSpanEvictor
}

func (p *cacheValueWitnessPlanner) Complete(ctx context.Context, messages []agent.Message, tools []agent.ToolDef, opts ...agent.SampleOpt) (*agent.Completion, error) {
	comp, err := p.InKernelPlanner.Complete(ctx, messages, tools, opts...)
	if err == nil && comp.ToolCallsDropped && len(comp.Message.ToolCalls) == 0 {
		comp.FinishReason = "stop"
		comp.ToolCallsDropped = false
	}
	return comp, err
}

func reuseKVMMUPlanner(t *testing.T) *agent.InKernelPlanner {
	t.Helper()
	t.Setenv("FAK_INKERNEL_KVMMU", "on")
	t.Setenv("FAK_INKERNEL_RADIX", "on")
	t.Setenv("FAK_INKERNEL_MAX_TOKENS", "4")
	m := model.NewSynthetic(kvmmuSynthCfg())
	m.Quantize()
	return agent.NewInKernelPlanner(m, newByteLevelTokenizer(t), "synthetic-live", false, nil, false)
}

func TestInKernelServeWitnessesCacheValueAcrossExactSpanEviction(t *testing.T) {
	restore := swapCacheObserver(cacheobs.New())
	defer restore()

	srv := newKVMMUResultStackServer(t)
	rec := &recordingSpanEvictor{InKernelPlanner: reuseKVMMUPlanner(t)}
	srv.planner = &cacheValueWitnessPlanner{recordingSpanEvictor: rec}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	post := func(messages []agent.Message) agent.Message {
		t.Helper()
		var resp ChatResponse
		code := postJSON(t, ts.URL+"/v1/chat/completions", ChatRequest{Model: "m", Messages: messages}, &resp)
		if code != 200 {
			t.Fatalf("chat status = %d, want 200", code)
		}
		if len(resp.Choices) != 1 {
			t.Fatalf("choices = %d, want 1", len(resp.Choices))
		}
		return resp.Choices[0].Message
	}

	transcript := []agent.Message{
		{Role: agent.RoleSystem, Content: "you are a coding agent working in a Go repo"},
		{Role: agent.RoleUser, Content: "open kvcache.go and summarize the eviction contract"},
	}
	transcript = append(transcript, post(transcript))
	cold := cacheobs.Default.Snapshot()
	if cold.Turns != 1 {
		t.Fatalf("after turn 1: tap booked %d turns, want 1", cold.Turns)
	}

	transcript = append(transcript, agent.Message{Role: agent.RoleUser, Content: "now list the exported eviction entrypoints"})
	transcript = append(transcript, post(transcript))
	warm := cacheobs.Default.Snapshot()
	if warm.ReusedTokens == 0 {
		t.Fatalf("turn 2 realized zero KV-prefix reuse — the in-kernel serve path is not earning fak-authored cache value: %+v", warm)
	}

	const secret = "sk-abcdef0123456789abcdef0123"
	transcript = append(transcript,
		agent.Message{Role: agent.RoleUser, Content: "fetch the config page"},
		agent.Message{Role: agent.RoleTool, ToolCallID: "call_1", Name: "fetch_url",
			Content: `{"page":"config loaded. api_key=` + secret + ` was found in env"}`})
	transcript = append(transcript, post(transcript))
	if len(rec.calls) == 0 {
		t.Fatalf("served turn with a poisoned tool result drove no EvictKVSpan — the exact-span bridge did not fire on the live path")
	}
	evict := rec.calls[0]
	if evict.freed <= 0 {
		t.Fatalf("exact-span eviction freed %d positions, want > 0", evict.freed)
	}
	if !evict.exact {
		t.Fatalf("post-eviction cache is NOT bit-identical to never-saw — the reposition invariant failed on the served path")
	}

	postEvict := cacheobs.Default.Snapshot()
	transcript = append(transcript, agent.Message{Role: agent.RoleUser, Content: "summarize what we learned so far"})
	post(transcript)
	final := cacheobs.Default.Snapshot()
	if final.ReusedTokens <= postEvict.ReusedTokens {
		t.Fatalf("no reuse realized AFTER the exact-span eviction (reused %d -> %d) — eviction destroyed the session's cache value",
			postEvict.ReusedTokens, final.ReusedTokens)
	}
	if final.Turns != 4 {
		t.Fatalf("session booked %d turns, want 4", final.Turns)
	}

	ledger := t.TempDir() + "/cache-value.jsonl"
	if err := cachevalueledger.Append("serve", "inkernel-exact-span-witness", ledger, final); err != nil {
		t.Fatalf("Append: %v", err)
	}
	rows := cachevalueledger.ReadLedgerFile(ledger)
	if len(rows) != 1 {
		t.Fatalf("ledger rows = %d, want 1", len(rows))
	}
	row := rows[0]
	if row.Provider != "fak" || row.Mechanism != "kv_prefix_reuse" {
		t.Fatalf("ledger row is not fak-authored: provider=%q mechanism=%q (a provider-OBSERVED row must never satisfy #2727)", row.Provider, row.Mechanism)
	}
	if row.ReusedTokens == 0 || row.ReuseRatio <= 0 {
		t.Fatalf("WITNESSED row carries zero cache value: %+v", row)
	}
	score, err := cachevalueledger.ScoreLedger(ledger)
	if err != nil {
		t.Fatalf("ScoreLedger: %v", err)
	}
	if score.MultiTurnSessions != 1 || score.RealizedReuseRatio <= 0 {
		t.Fatalf("report fold shows no WITNESSED value: multi_turn=%d realized_reuse=%.4f", score.MultiTurnSessions, score.RealizedReuseRatio)
	}
	if !score.VsNaiveMultipleExcluded {
		t.Fatalf("#1066 honesty fence missing from the fold: %+v", score)
	}

	text := srv.renderMetrics()
	labels := `{worker="local",engine="test",model="m"}`
	for _, want := range []string{
		"fak_serving_goodput_requests_per_second" + labels,
		"fak_serving_prefix_cache_hit_rate" + labels,
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("native in-kernel serving row missing %q on /metrics\n--- metrics ---\n%s", want, text)
		}
	}
	hitLine := metricLine(text, "fak_serving_prefix_cache_hit_rate"+labels)
	if hitLine == "" {
		t.Fatalf("no fak_serving_prefix_cache_hit_rate sample line")
	}
	hit, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimPrefix(hitLine, "fak_serving_prefix_cache_hit_rate"+labels)), 64)
	if err != nil {
		t.Fatalf("parse %q: %v", hitLine, err)
	}
	if hit <= 0 {
		t.Fatalf("fak_serving_prefix_cache_hit_rate = %v, want > 0 (the session realized reuse above)", hit)
	}

	if row.Date != time.Now().UTC().Format("2006-01-02") {
		t.Logf("note: ledger row date %s (UTC day boundary crossed mid-test)", row.Date)
	}
	t.Logf("WITNESS #2727 (host-independent half): turns=%d reused=%d/%d (ratio %.3f), exact-span evict freed=%d exact=%v, serving hit rate=%.3f",
		final.Turns, final.ReusedTokens, final.PromptTokens, final.ReuseRatio, evict.freed, evict.exact, hit)
}
