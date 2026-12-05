package gateway

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

func fleetRoster() *modelroute.Roster {
	return &modelroute.Roster{
		Accounts: []modelroute.Account{
			{ID: "company-glm", Kind: modelroute.KindFleet, BaseURL: "http://glm.internal:8000/v1"},
			{ID: "laptop", Kind: modelroute.KindLocal, BaseURL: "http://127.0.0.1:11434/v1"},
			{ID: "frontier", Kind: modelroute.KindAnthropic, CredEnv: "ANTHROPIC_API_KEY"},
		},
		Bindings: []modelroute.Binding{
			{Model: "glm-5.2", Account: "company-glm"},
			{Model: "qwen3.6-4b", Account: "laptop"},
			{Model: "claude-opus-5", Account: "frontier"},
			{Model: "kimi-k3", Account: "typo-not-an-account"},
		},
		Default: "frontier",
	}
}

func proxyServer(upstreamURL string, r *modelroute.Roster) *Server {
	return &Server{
		planner:  agent.NewMockPlanner("x"),
		upstream: upstreamAttribution([]string{upstreamURL}),
		roster:   r,
	}
}

func TestAProxiedFleetModelCountsAsSelfHosted(t *testing.T) {
	s := proxyServer("https://api.anthropic.com", fleetRoster())
	for _, tc := range []struct {
		name  string
		model string
		want  servingLocality
	}{
		{"a company-hosted server is ours", "glm-5.2", localitySelfHosted},
		{"so is an on-box one", "qwen3.6-4b", localitySelfHosted},
		{"a frontier lab is not", "claude-opus-5", localityVendor},
		{"a model the roster does not bind earns nothing", "some-other-model", localityVendor},
		{"nor does a binding to an account that does not exist", "kimi-k3", localityVendor},
		{"nor does an empty id", "", localityVendor},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := s.servedLocality(tc.model); got != tc.want {
				t.Errorf("servedLocality(%q) = %v, want %v", tc.model, got, tc.want)
			}
		})
	}
}

func TestTheDualPlannerProxySideAlsoCreditsTheFleet(t *testing.T) {
	s := dualServer(t, "qwen-local")
	s.roster = fleetRoster()
	if got := s.servedLocality("qwen-local"); got != localitySelfHosted {
		t.Errorf("the in-kernel id = %v, want self-hosted", got)
	}
	if got := s.servedLocality("glm-5.2"); got != localitySelfHosted {
		t.Errorf("a proxied company-hosted model = %v, want self-hosted", got)
	}
	if got := s.servedLocality("claude-opus-5"); got != localityVendor {
		t.Errorf("a proxied vendor model = %v, want vendor", got)
	}
}

func TestAnUndeclaredUpstreamIsUnclassifiedRatherThanBought(t *testing.T) {
	for _, tc := range []struct {
		name string
		url  string
		want servingLocality
	}{
		{"a loopback upstream is this box", "http://127.0.0.1:11434/v1", localitySelfHosted},
		{"by name too", "http://localhost:8000/v1", localitySelfHosted},
		{"and over a unix socket", "unix:/var/run/vllm.sock", localitySelfHosted},
		{"a vendor endpoint is bought", "https://api.anthropic.com", localityVendor},
		{"path and port do not hide it", "https://api.openai.com/v1", localityVendor},
		{"a company server nobody declared is unclassified", "http://glm.internal:8000/v1", localityUnknown},
		{"nor is an unlisted provider guessed at", "https://api.together.xyz/v1", localityUnknown},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := proxyServer(tc.url, nil).servedLocality("any-model"); got != tc.want {
				t.Errorf("upstream %q classified %v, want %v", tc.url, got, tc.want)
			}
		})
	}
}

func TestAMixedUpstreamPoolAbstains(t *testing.T) {
	mixed := &Server{
		planner:  agent.NewMockPlanner("x"),
		upstream: upstreamAttribution([]string{"http://127.0.0.1:8000/v1", "https://api.openai.com/v1"}),
	}
	if got := mixed.servedLocality("m"); got != localityUnknown {
		t.Errorf("a mixed pool classified %v, want unknown", got)
	}
	allOurs := &Server{
		planner:  agent.NewMockPlanner("x"),
		upstream: upstreamAttribution([]string{"http://127.0.0.1:8000/v1", "http://localhost:8001/v1"}),
	}
	if got := allOurs.servedLocality("m"); got != localitySelfHosted {
		t.Errorf("an all-loopback pool classified %v, want self-hosted", got)
	}
	if upstreamAttribution(nil) != nil {
		t.Error("a non-proxying deployment must carry no upstream reading")
	}
	if u := upstreamAttribution([]string{"http://glm.internal:8000/v1"}); u == nil || *u != localityUnknown {
		t.Error("a proxying deployment with an unplaceable upstream must still be marked as proxying")
	}
}

func TestTheNonProxyingDeploymentsKeepTheirConstantSide(t *testing.T) {
	inKernel := &Server{planner: agent.NewMockPlanner("x"), servedSide: localitySelfHosted, roster: fleetRoster()}
	if got := inKernel.servedLocality("claude-opus-5"); got != localitySelfHosted {
		t.Errorf("in-kernel-only = %v, want self-hosted regardless of the id asked for", got)
	}
	mock := &Server{planner: agent.NewMockPlanner("x"), roster: fleetRoster()}
	if got := mock.servedLocality("glm-5.2"); got != localityUnknown {
		t.Errorf("an unwired deployment = %v, want unknown", got)
	}
}

func TestSelfHostedAttributionIsNotAResidencyClaim(t *testing.T) {
	if !modelroute.ZoneFleet.SelfHosted() {
		t.Fatal("ZoneFleet stopped being self-hosted; this counter's meaning changed under it")
	}
	if modelroute.ZoneFleet.OnBox() {
		t.Fatal("ZoneFleet became on-box — the residency floor's exemption just widened, " +
			"and this metric must not be the reason anyone believes that is safe")
	}
	if got := proxyServer("https://api.anthropic.com", fleetRoster()).servedLocality("glm-5.2"); got != localitySelfHosted {
		t.Errorf("an off-box fleet model = %v, want self-hosted (ownership, not residency)", got)
	}
}
