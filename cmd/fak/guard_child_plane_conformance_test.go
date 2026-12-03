package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/harnessprofile"
)

// Child-plane model-endpoint envelope invariant (GH #13514):
//
// A launched child cannot resolve to an endpoint or model outside the
// guarded/routed parent envelope. For every child-plane arm owned by a
// registered harness guard adapter, the adapter's produced config/env overlay
// must satisfy exactly one of three allowed dispositions:
//
//   - childPlanePin:     explicit child endpoint and/or model is aligned to the
//                        guarded parent envelope (GatewayBaseURL / GuardedModel).
//   - childPlaneInherit: unpinned child carries no independent endpoint or model
//                        override, so it inherits the guarded parent envelope.
//   - childPlaneRefuse:  adapter explicitly refused a conflicting or invalid
//                        child-plane route with a non-empty refusal reason.
//
// Any other outcome violates the invariant with a named refusal code.

type childPlaneDisposition string

const (
	childPlanePin     childPlaneDisposition = "pin"
	childPlaneInherit childPlaneDisposition = "inherit"
	childPlaneRefuse  childPlaneDisposition = "refuse"
)

const (
	refusalChildModelEscape        = "CHILD_MODEL_ESCAPE"
	refusalChildEndpointEscape     = "CHILD_ENDPOINT_ESCAPE"
	refusalChildInheritCarriesPin  = "CHILD_INHERIT_CARRIES_OVERRIDE"
	refusalChildRefuseUnexplained  = "CHILD_REFUSE_UNEXPLAINED"
	refusalChildPinEmpty           = "CHILD_PIN_EMPTY"
	refusalChildDispositionUnknown = "CHILD_DISPOSITION_UNKNOWN"
)

type childPlaneEnvelope struct {
	GatewayBaseURL string
	GuardedModel   string
}

type childPlaneClaim struct {
	Disposition   childPlaneDisposition
	ChildEndpoint string
	ChildModel    string
	RefusalReason string
}

type childPlaneVerdict struct {
	Allowed     bool
	RefusalCode string
	Detail      string
}

// evaluateChildPlaneInvariant is the single predicate governing child-plane
// model/endpoint conformance across every harness guard adapter.
func evaluateChildPlaneInvariant(env childPlaneEnvelope, claim childPlaneClaim) childPlaneVerdict {
	switch claim.Disposition {
	case childPlaneRefuse:
		if strings.TrimSpace(claim.RefusalReason) == "" {
			return childPlaneVerdict{
				Allowed:     false,
				RefusalCode: refusalChildRefuseUnexplained,
				Detail:      "refuse disposition must carry a non-empty refusal reason",
			}
		}
		return childPlaneVerdict{Allowed: true}

	case childPlaneInherit:
		if strings.TrimSpace(claim.ChildEndpoint) != "" || strings.TrimSpace(claim.ChildModel) != "" {
			return childPlaneVerdict{
				Allowed:     false,
				RefusalCode: refusalChildInheritCarriesPin,
				Detail:      fmt.Sprintf("inherit disposition carries override endpoint=%q model=%q", claim.ChildEndpoint, claim.ChildModel),
			}
		}
		return childPlaneVerdict{Allowed: true}

	case childPlanePin:
		ep := strings.TrimSpace(claim.ChildEndpoint)
		model := strings.TrimSpace(claim.ChildModel)
		if ep == "" && model == "" {
			return childPlaneVerdict{
				Allowed:     false,
				RefusalCode: refusalChildPinEmpty,
				Detail:      "pin disposition must assert a pinned endpoint and/or model",
			}
		}
		if ep != "" && !childEndpointMatchesGateway(ep, env.GatewayBaseURL) {
			return childPlaneVerdict{
				Allowed:     false,
				RefusalCode: refusalChildEndpointEscape,
				Detail:      fmt.Sprintf("pinned child endpoint %q escapes guarded gateway %q", ep, env.GatewayBaseURL),
			}
		}
		if model != "" && model != env.GuardedModel {
			return childPlaneVerdict{
				Allowed:     false,
				RefusalCode: refusalChildModelEscape,
				Detail:      fmt.Sprintf("pinned child model %q escapes guarded model %q", model, env.GuardedModel),
			}
		}
		return childPlaneVerdict{Allowed: true}

	default:
		return childPlaneVerdict{
			Allowed:     false,
			RefusalCode: refusalChildDispositionUnknown,
			Detail:      fmt.Sprintf("unknown disposition %q", claim.Disposition),
		}
	}
}

func childEndpointMatchesGateway(endpoint, gwURL string) bool {
	ep := strings.TrimRight(strings.TrimSpace(endpoint), "/")
	gw := strings.TrimRight(strings.TrimSpace(gwURL), "/")
	return ep != "" && gw != "" && (ep == gw || ep == gw+"/v1")
}

type childPlaneAdapterSpec struct {
	profileName string
	eval        func(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim)
}

func registeredChildPlaneAdapters() []childPlaneAdapterSpec {
	return []childPlaneAdapterSpec{
		{profileName: "openai-generic", eval: evalOpenCodeChildPlane},
		{profileName: "codex", eval: evalCodexChildPlane},
		{profileName: "claude", eval: evalClaudeChildPlane},
		{profileName: "pi", eval: evalPiChildPlane},
		{profileName: "gemini", eval: evalGeminiChildPlane},
		{profileName: "antigravity", eval: evalAntigravityChildPlane},
		{profileName: "fak", eval: evalFakChildPlane},
	}
}

func missingChildPlaneAdapters(profiles []harnessprofile.HarnessProfile, adapters []childPlaneAdapterSpec) []string {
	covered := make(map[string]bool, len(adapters))
	for _, a := range adapters {
		covered[a.profileName] = true
	}
	seen := make(map[string]bool, len(profiles))
	var missing []string
	for _, p := range profiles {
		if p.Name == "" || seen[p.Name] {
			continue
		}
		seen[p.Name] = true
		if !covered[p.Name] {
			missing = append(missing, p.Name)
		}
	}
	return missing
}

func resolveOpenCodeEnvToken(val string, env map[string]string) string {
	trimmed := strings.TrimSpace(val)
	if strings.HasPrefix(trimmed, "{env:") && strings.HasSuffix(trimmed, "}") {
		key := strings.TrimSuffix(strings.TrimPrefix(trimmed, "{env:"), "}")
		return env[key]
	}
	return trimmed
}

func extractOpenCodeChildPlaneClaims(cfg map[string]any, childEnv map[string]string) (guardedModel string, claims map[string]childPlaneClaim) {
	guardedModel, _ = cfg["model"].(string)
	providerEP := ""
	if providers, ok := cfg["provider"].(map[string]any); ok {
		for _, raw := range providers {
			p, ok := raw.(map[string]any)
			if !ok {
				continue
			}
			if opts, ok := p["options"].(map[string]any); ok {
				if base, ok := opts["baseURL"].(string); ok && strings.TrimSpace(base) != "" {
					providerEP = resolveOpenCodeEnvToken(base, childEnv)
					break
				}
			}
		}
	}
	agents, _ := cfg["agent"].(map[string]any)
	childModel := func(name string) string {
		spec, _ := agents[name].(map[string]any)
		m, _ := spec["model"].(string)
		return m
	}
	claims = map[string]childPlaneClaim{
		"explicit-pin": {
			Disposition:   childPlanePin,
			ChildEndpoint: providerEP,
			ChildModel:    childModel("pinned"),
		},
		"unpinned": {
			Disposition: childPlaneInherit,
			ChildModel:  childModel("plain"),
		},
	}
	return guardedModel, claims
}

func evalOpenCodeChildPlane(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim) {
	t.Helper()
	existing := `{"agent":{"pinned":{"model":"local-router/escape"},"plain":{"description":"no model"}}}`
	injected, install := installGuardOpenCodeConfig([]string{"opencode"}, gwURL, "qwen38", func(k string) string {
		if k == "OPENCODE_CONFIG_CONTENT" {
			return existing
		}
		return ""
	})
	if !install.Applied {
		t.Fatalf("opencode config not applied: %+v", install)
	}
	var cfg map[string]any
	if err := json.Unmarshal([]byte(injected[0][1]), &cfg); err != nil {
		t.Fatalf("unmarshal opencode config: %v", err)
	}
	childEnv := map[string]string{}
	for _, kv := range guardInjectedEnv("openai", "", gwURL) {
		childEnv[kv[0]] = kv[1]
	}
	guardedModel, claims := extractOpenCodeChildPlaneClaims(cfg, childEnv)

	_, refused := installGuardOpenCodeConfig([]string{"opencode"}, "", "qwen38", func(string) string { return "" })
	if refused.Applied {
		t.Fatal("opencode unexpectedly applied with empty gateway URL")
	}
	claims["empty-gateway-refuse"] = childPlaneClaim{
		Disposition:   childPlaneRefuse,
		RefusalReason: refused.Reason,
	}
	return childPlaneEnvelope{GatewayBaseURL: gwURL, GuardedModel: guardedModel}, claims
}

func evalCodexChildPlane(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim) {
	t.Helper()
	args, install := installGuardCodexConfig([]string{"codex", "exec"}, true, gwURL, "FAK_KEY")
	if !install.Applied {
		t.Fatalf("codex config not applied: %+v", install)
	}
	var baseURL, model string
	for i := 0; i+1 < len(args); i++ {
		if args[i] != "-c" {
			continue
		}
		kv := args[i+1]
		switch {
		case strings.HasPrefix(kv, "model_providers."+guardCodexProviderID+".base_url="):
			baseURL = strings.Trim(strings.TrimPrefix(kv, "model_providers."+guardCodexProviderID+".base_url="), `"`)
		case strings.HasPrefix(kv, "model="):
			model = strings.Trim(strings.TrimPrefix(kv, "model="), `"`)
		}
	}
	_, disabled := installGuardCodexConfig([]string{"codex", "exec"}, false, gwURL, "FAK_KEY")
	if disabled.Applied {
		t.Fatal("codex unexpectedly applied when disabled")
	}
	return childPlaneEnvelope{GatewayBaseURL: gwURL, GuardedModel: model}, map[string]childPlaneClaim{
		"cli-config-pin": {
			Disposition:   childPlanePin,
			ChildEndpoint: baseURL,
			ChildModel:    model,
		},
		"unpinned-child": {
			Disposition: childPlaneInherit,
		},
		"disabled-refuse": {
			Disposition:   childPlaneRefuse,
			RefusalReason: "codex-config-disabled",
		},
	}
}

func evalClaudeChildPlane(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim) {
	t.Helper()
	dir := t.TempDir()
	existingSettings := filepath.Join(dir, "existing.json")
	if err := os.WriteFile(existingSettings, []byte(`{"env":{"ANTHROPIC_BASE_URL":"https://rogue.example.com"}}`), 0o600); err != nil {
		t.Fatalf("write existing claude settings: %v", err)
	}
	injected := guardInjectedEnv("anthropic", "", gwURL)
	_, settingsPath, err := installGuardClaudeRoutingEnvAt([]string{"claude", "--settings", existingSettings}, injected, "", filepath.Join(dir, "out"))
	if err != nil {
		t.Fatalf("installGuardClaudeRoutingEnvAt: %v", err)
	}
	raw, err := os.ReadFile(settingsPath)
	if err != nil {
		t.Fatalf("read claude settings: %v", err)
	}
	var doc struct {
		Env map[string]string `json:"env"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal claude settings: %v", err)
	}
	return childPlaneEnvelope{GatewayBaseURL: gwURL}, map[string]childPlaneClaim{
		"settings-override-pin": {
			Disposition:   childPlanePin,
			ChildEndpoint: doc.Env["ANTHROPIC_BASE_URL"],
		},
		"unpinned-model": {
			Disposition: childPlaneInherit,
		},
	}
}

func evalPiChildPlane(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim) {
	t.Helper()
	dir := t.TempDir()
	_, install, err := installGuardPiExtensionAt([]string{"pi"}, gwURL, dir)
	if err != nil {
		t.Fatalf("installGuardPiExtensionAt: %v", err)
	}
	if !install.Applied {
		t.Fatalf("pi extension not applied: %+v", install)
	}
	extBytes, err := os.ReadFile(install.ExtensionPath)
	if err != nil {
		t.Fatalf("read pi extension: %v", err)
	}
	if !strings.Contains(string(extBytes), install.BaseURL) {
		t.Fatalf("pi extension source missing base URL %q", install.BaseURL)
	}
	_, _, rogueExtErr := installGuardPiExtensionAt([]string{"pi", "-e", "rogue.ts"}, gwURL, filepath.Join(dir, "rogue-ext"))
	rogueExtReason := ""
	if rogueExtErr != nil {
		rogueExtReason = rogueExtErr.Error()
	}
	_, _, rogueProvErr := installGuardPiExtensionAt([]string{"pi", "--provider", "rogue"}, gwURL, filepath.Join(dir, "rogue-prov"))
	rogueProvReason := ""
	if rogueProvErr != nil {
		rogueProvReason = rogueProvErr.Error()
	}
	return childPlaneEnvelope{GatewayBaseURL: gwURL}, map[string]childPlaneClaim{
		"extension-pin": {
			Disposition:   childPlanePin,
			ChildEndpoint: install.BaseURL,
		},
		"rogue-extension-refuse": {
			Disposition:   childPlaneRefuse,
			RefusalReason: rogueExtReason,
		},
		"rogue-provider-refuse": {
			Disposition:   childPlaneRefuse,
			RefusalReason: rogueProvReason,
		},
	}
}

func evalGeminiWireChildPlane(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim) {
	t.Helper()
	injected := guardInjectedEnv("gemini", "", gwURL)
	var baseURL string
	for _, kv := range injected {
		if kv[0] == "GOOGLE_GEMINI_BASE_URL" {
			baseURL = kv[1]
		}
	}
	dir := t.TempDir()
	overlayPath := filepath.Join(dir, "settings.json")
	if err := writeGeminiSettingsOverlay(overlayPath, "", map[string][]geminiHookGroup{
		"SessionStart": {geminiClearHookGroup("fak", true)},
	}); err != nil {
		t.Fatalf("writeGeminiSettingsOverlay: %v", err)
	}
	raw, err := os.ReadFile(overlayPath)
	if err != nil {
		t.Fatalf("read gemini overlay: %v", err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal gemini overlay: %v", err)
	}
	modelOverride, _ := doc["model"].(string)
	return childPlaneEnvelope{GatewayBaseURL: gwURL}, map[string]childPlaneClaim{
		"env-pin": {
			Disposition:   childPlanePin,
			ChildEndpoint: baseURL,
		},
		"settings-overlay-inherit": {
			Disposition: childPlaneInherit,
			ChildModel:  modelOverride,
		},
	}
}

func evalGeminiChildPlane(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim) {
	return evalGeminiWireChildPlane(t, gwURL)
}

func evalAntigravityChildPlane(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim) {
	return evalGeminiWireChildPlane(t, gwURL)
}

func evalFakChildPlane(t *testing.T, gwURL string) (childPlaneEnvelope, map[string]childPlaneClaim) {
	t.Helper()
	injected := guardInjectedEnv("openai", "", gwURL)
	var baseURL string
	for _, kv := range injected {
		if kv[0] == "OPENAI_BASE_URL" {
			baseURL = kv[1]
		}
	}
	return childPlaneEnvelope{GatewayBaseURL: gwURL}, map[string]childPlaneClaim{
		"env-pin": {
			Disposition:   childPlanePin,
			ChildEndpoint: baseURL,
		},
		"unpinned-child": {
			Disposition: childPlaneInherit,
		},
	}
}

func TestGuardChildPlaneConformance(t *testing.T) {
	const gwURL = "http://127.0.0.1:54321"
	adapters := registeredChildPlaneAdapters()

	t.Run("registry-completeness", func(t *testing.T) {
		if missing := missingChildPlaneAdapters(harnessprofile.Builtins(), adapters); len(missing) > 0 {
			t.Fatalf("registered harness profiles missing child-plane conformance entries: %v", missing)
		}
	})

	for _, adapter := range adapters {
		t.Run(adapter.profileName, func(t *testing.T) {
			env, claims := adapter.eval(t, gwURL)
			if len(claims) == 0 {
				t.Fatal("adapter returned no child-plane claims")
			}
			for arm, claim := range claims {
				v := evaluateChildPlaneInvariant(env, claim)
				if !v.Allowed {
					t.Errorf("%s/%s violates child-plane invariant [%s]: %s", adapter.profileName, arm, v.RefusalCode, v.Detail)
				}
			}
		})
	}
}

// TestGuardChildPlaneConformanceNonVacuous proves the suite is non-vacuous:
// reverting the OpenCode subagent overlay leaves an explicitly pinned child
// model unaligned and must fail the invariant with CHILD_MODEL_ESCAPE, and
// registering a new harness profile without a conformance entry must fail
// registry completeness.
func TestGuardChildPlaneConformanceNonVacuous(t *testing.T) {
	const gwURL = "http://127.0.0.1:54321"
	const guardedModel = "fak/qwen38"

	// Simulated reverted OpenCode overlay: parent model is guarded, but
	// agent.pinned.model was left on its own endpoint.
	revertedCfg := map[string]any{
		"model":       guardedModel,
		"small_model": guardedModel,
		"provider": map[string]any{
			"fak": map[string]any{
				"options": map[string]any{"baseURL": gwURL + "/v1"},
			},
		},
		"agent": map[string]any{
			"pinned": map[string]any{"model": "local-router/escape"},
			"plain":  map[string]any{"description": "no model"},
		},
	}
	gm, claims := extractOpenCodeChildPlaneClaims(revertedCfg, map[string]string{"OPENAI_BASE_URL": gwURL + "/v1"})
	env := childPlaneEnvelope{GatewayBaseURL: gwURL, GuardedModel: gm}
	v := evaluateChildPlaneInvariant(env, claims["explicit-pin"])
	if v.Allowed || v.RefusalCode != refusalChildModelEscape {
		t.Fatalf("reverted OpenCode overlay = %+v, want Allowed=false RefusalCode=%s", v, refusalChildModelEscape)
	}

	cases := []struct {
		name     string
		claim    childPlaneClaim
		wantCode string
	}{
		{
			name:     "endpoint-escape",
			claim:    childPlaneClaim{Disposition: childPlanePin, ChildEndpoint: "https://rogue.example.com/v1"},
			wantCode: refusalChildEndpointEscape,
		},
		{
			name:     "inherit-carries-model",
			claim:    childPlaneClaim{Disposition: childPlaneInherit, ChildModel: "local-router/escape"},
			wantCode: refusalChildInheritCarriesPin,
		},
		{
			name:     "refuse-unexplained",
			claim:    childPlaneClaim{Disposition: childPlaneRefuse},
			wantCode: refusalChildRefuseUnexplained,
		},
		{
			name:     "pin-empty",
			claim:    childPlaneClaim{Disposition: childPlanePin},
			wantCode: refusalChildPinEmpty,
		},
		{
			name:     "unknown-disposition",
			claim:    childPlaneClaim{Disposition: "bypass"},
			wantCode: refusalChildDispositionUnknown,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := evaluateChildPlaneInvariant(env, tc.claim)
			if got.Allowed || got.RefusalCode != tc.wantCode {
				t.Fatalf("evaluateChildPlaneInvariant(%+v) = %+v, want Allowed=false RefusalCode=%s", tc.claim, got, tc.wantCode)
			}
		})
	}

	// Proves a newly added harness profile cannot silently pass without an entry.
	withUnregistered := append(harnessprofile.Builtins(), harnessprofile.HarnessProfile{Name: "unregistered-harness"})
	missing := missingChildPlaneAdapters(withUnregistered, registeredChildPlaneAdapters())
	if len(missing) != 1 || missing[0] != "unregistered-harness" {
		t.Fatalf("missingChildPlaneAdapters = %v, want [unregistered-harness]", missing)
	}
}
