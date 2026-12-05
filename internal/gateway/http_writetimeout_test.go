package gateway

import (
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

func TestServeWriteTimeoutDefault(t *testing.T) {
	cases := []struct {
		kind string
		want time.Duration
	}{
		{"inkernel", 0},               // local model: a turn can take minutes — no deadline
		{"proxy", 90 * time.Second},   // hosted API: fast + network-exposed — keep the bound
		{"replica", 90 * time.Second}, // a fleet of hosted upstreams — same as proxy
		{"mock", 90 * time.Second},    // instant scripted fallback — the bound is harmless
		{"unknown", 90 * time.Second}, // unclassified — conservative
	}
	for _, c := range cases {
		if got := serveWriteTimeoutDefault(c.kind); got != c.want {
			t.Errorf("serveWriteTimeoutDefault(%q) = %v, want %v", c.kind, got, c.want)
		}
	}
}

func TestServeWriteTimeoutEnvOverridesInkernel(t *testing.T) {
	t.Setenv("FAK_HTTP_WRITE_TIMEOUT_S", "600")
	if got := durEnv("FAK_HTTP_WRITE_TIMEOUT_S", serveWriteTimeoutDefault("inkernel")); got != 600*time.Second {
		t.Errorf("env override over the inkernel default = %v, want 600s", got)
	}
	t.Setenv("FAK_HTTP_WRITE_TIMEOUT_S", "")
	if got := durEnv("FAK_HTTP_WRITE_TIMEOUT_S", serveWriteTimeoutDefault("inkernel")); got != 0 {
		t.Errorf("inkernel default with no env = %v, want 0 (no write timeout)", got)
	}
}

func TestPlannerKindClassifiesInkernel(t *testing.T) {
	if got := plannerKind(nil); got != "unknown" {
		t.Errorf("a nil planner must be unknown (conservative), got %q", got)
	}
	inkling := &agent.Inkling2LoopPlanner{}
	if got := plannerKind(inkling); got != "inkernel" {
		t.Fatalf("Inkling2LoopPlanner kind = %q, want inkernel", got)
	}
	if got := serveWriteTimeoutDefault(plannerKind(inkling)); got != 0 {
		t.Fatalf("Inkling native write timeout = %v, want 0", got)
	}
	if got := servingModeVerdict(plannerKind(inkling))["real_model_output"]; got != true {
		t.Fatalf("Inkling native real_model_output = %v, want true", got)
	}
	if got := plannerKind(&agent.HTTPPlanner{}); got != "proxy" {
		t.Fatalf("HTTPPlanner kind = %q, want proxy", got)
	}
	if got := plannerKind(&agent.MockPlanner{}); got != "mock" {
		t.Fatalf("MockPlanner kind = %q, want mock", got)
	}
}
