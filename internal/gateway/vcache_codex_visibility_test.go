package gateway

import (
	"math"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestCodexCacheHitStaysDisjointInInfoCounters(t *testing.T) {
	m := newGatewayMetrics(time.Now())
	u := agent.Usage{
		PromptTokens:        46_799,
		PromptTokensDetails: &agent.UsageTokenDetails{CachedTokens: 45_312},
	}

	m.observeInferenceUsageServed(localityVendor, "", u, "stop", time.Second)

	sum := m.adjudicationSummary()
	if sum.InputTokens != 1_487 || sum.CachedPromptTokens != 45_312 {
		t.Fatalf("disjoint Codex counters = input %d cached %d, want 1487/45312",
			sum.InputTokens, sum.CachedPromptTokens)
	}
	v := vcacheVarsFromSnapshot(m.inferenceSnapshotData())
	if v == nil {
		t.Fatal("Codex cache activity must produce the info vcache block")
	}
	wantReuse := float64(45_312) / float64(46_799)
	if math.Abs(v.HitRate-wantReuse) > 1e-12 {
		t.Fatalf("info reuse = %.12f, want %.12f (~97%%, not ~49%%)", v.HitRate, wantReuse)
	}
}

func TestCodexCacheHitIsVisibleInObservePlane(t *testing.T) {
	s := &Server{metrics: newGatewayMetrics(time.Now())}

	codex := agent.Usage{
		PromptTokens:        1000,
		CompletionTokens:    20,
		PromptTokensDetails: &agent.UsageTokenDetails{CachedTokens: 800},
	}
	s.logInferenceTurn("codex-sess", "openai_responses", false, codex, "stop", time.Millisecond, false)

	turns, _ := s.metrics.vcacheTurnsSnapshot()
	if len(turns) != 1 {
		t.Fatalf("want 1 observed turn, got %d", len(turns))
	}
	got := turns[0]
	if got.CacheRead != 800 {
		t.Fatalf("codex cache hit not recorded in observe plane: CacheRead=%d, want 800", got.CacheRead)
	}
	if got.InputTokens != 200 {
		t.Fatalf("codex uncached input not normalized: InputTokens=%d, want 200 (1000-800)", got.InputTokens)
	}
	if got.InputTokens+got.CacheRead != 1000 {
		t.Fatalf("input+read=%d, want the full resident prompt 1000", got.InputTokens+got.CacheRead)
	}
	if !vcacheWindowHasCacheActivity(turns) {
		t.Fatal("codex family must register cache activity once the hit is normalized")
	}
}

func TestCodexAndClaudeCacheReadIdenticallyInObservePlane(t *testing.T) {
	codex := agent.Usage{PromptTokens: 1000, PromptTokensDetails: &agent.UsageTokenDetails{CachedTokens: 800}}
	claude := agent.Usage{PromptTokens: 200, CacheReadInputTokens: 800}

	sCodex := &Server{metrics: newGatewayMetrics(time.Now())}
	sCodex.logInferenceTurn("c", "openai_responses", false, codex, "stop", time.Millisecond, false)
	sClaude := &Server{metrics: newGatewayMetrics(time.Now())}
	sClaude.logInferenceTurn("c", "anthropic_messages", false, claude, "end_turn", time.Millisecond, false)

	cx, _ := sCodex.metrics.vcacheTurnsSnapshot()
	cl, _ := sClaude.metrics.vcacheTurnsSnapshot()
	if len(cx) != 1 || len(cl) != 1 {
		t.Fatalf("want one turn each, got codex=%d claude=%d", len(cx), len(cl))
	}
	if cx[0].InputTokens != cl[0].InputTokens || cx[0].CacheRead != cl[0].CacheRead {
		t.Fatalf("codex and claude must read identically: codex(in=%d,read=%d) claude(in=%d,read=%d)",
			cx[0].InputTokens, cx[0].CacheRead, cl[0].InputTokens, cl[0].CacheRead)
	}
}

func TestAnthropicObservePlaneUnchangedByNormalization(t *testing.T) {
	s := &Server{metrics: newGatewayMetrics(time.Now())}
	u := agent.Usage{PromptTokens: 20, CacheReadInputTokens: 80, CacheCreationInputTokens: 5}
	s.logInferenceTurn("a", "anthropic_messages", false, u, "end_turn", time.Millisecond, false)

	turns, _ := s.metrics.vcacheTurnsSnapshot()
	if len(turns) != 1 {
		t.Fatalf("want 1 turn, got %d", len(turns))
	}
	got := turns[0]
	if got.InputTokens != 20 || got.CacheRead != 80 || got.CacheCreation != 5 {
		t.Fatalf("anthropic path perturbed by normalization: in=%d read=%d create=%d, want 20/80/5",
			got.InputTokens, got.CacheRead, got.CacheCreation)
	}
}
