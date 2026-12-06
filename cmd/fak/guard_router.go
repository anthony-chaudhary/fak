package main

import (
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/gatewayauth"
)

// guard_router.go — the OPT-IN `fak guard --router` upstream: point a guarded Claude
// session's model traffic at the fak router (the local `fak serve` / fak-server routing
// gateway, default http://127.0.0.1:8080) instead of api.anthropic.com. The router serves
// the Anthropic Messages wire (/v1/messages) and authenticates with the gateway key as
// `Authorization: Bearer`, so this path:
//
//   - keeps the Anthropic wire (Claude Code is unchanged; the gateway still adjudicates
//     every proposed tool call locally),
//   - PINS the upstream credential so the wrapped agent's own Claude login is never
//     forwarded to the router, and never sources the Pro/Max subscription token at all,
//   - presents the router key only as the bearer the router checks.
//
// Without --router none of this runs: the default `fak guard -- claude` resolution
// (subscription OAuth to api.anthropic.com) is untouched.

// guardRouterKeyEnv is the router's gateway-key variable, shared with `fak agent`'s
// router auto-connect (resolveRouterAPIKey).
const guardRouterKeyEnv = "FAK_GATEWAY_KEY"

const guardRouterPairedKeySource = "paired node"

const guardRouterAllowCleartextEnv = "FAK_ROUTER_ALLOW_CLEARTEXT"

const guardRouterModelMapEnv = "FAK_ROUTER_MODEL_MAP"

// guardRouterUpstream is the resolved --router target.
type guardRouterUpstream struct {
	origin         string // router origin, no trailing slash or /v1 (the Anthropic adapter appends /v1/messages)
	provider       string
	key            string // router gateway key; "" when the router runs keyless
	keySource      string // env var or paired node, for the banner ("" when keyless)
	keyFromFlag    bool
	allowCleartext bool
	modelTiers     map[string]string
}

// guardRouterInputs are the flag values --router composes with.
type guardRouterInputs struct {
	provider       string // resolved wire (after agent-name inference)
	baseURL        string // --base-url: an explicit router origin
	remoteServe    string // --remote-serve (conflict)
	apiKeyEnv      string // --api-key-env: explicit router key variable
	anthropicOAuth bool   // --anthropic-oauth (conflict)
	localAuto      bool   // --local (conflict)
	ggufPath       string // --gguf (conflict)
	allowCleartext bool
	modelFlag      string
	routerModelMap string
}

// resolveGuardRouterUpstream validates the --router flag combination and resolves the
// router origin and key. The paired-key fallback reads node.json and proves the
// selected router's possession of that key over /healthz. Precedence:
// origin = --base-url, else routerOrigin(); key = the --api-key-env variable
// (which must be non-empty when named), else FAK_GATEWAY_KEY, else a saved node
// pairing after the selected origin proves the key. A paired key that fails
// proof is refused; an empty or absent pairing remains keyless.
func resolveGuardRouterUpstream(in guardRouterInputs, getenv func(string) string) (guardRouterUpstream, error) {
	switch {
	case strings.TrimSpace(in.remoteServe) != "":
		return guardRouterUpstream{}, errors.New("--router and --remote-serve both pick the upstream — pass only one")
	case in.localAuto:
		return guardRouterUpstream{}, errors.New("--router and --local both pick the upstream — pass only one")
	case strings.TrimSpace(in.ggufPath) != "":
		return guardRouterUpstream{}, errors.New("--router and --gguf both pick the upstream — pass only one")
	case in.anthropicOAuth:
		return guardRouterUpstream{}, errors.New("--router never sends the Claude subscription token to the router; drop --anthropic-oauth")
	}
	var resolvedProvider string
	switch strings.ToLower(strings.TrimSpace(in.provider)) {
	case "anthropic":
		resolvedProvider = "anthropic"
	case "openai", "openai-compatible":
		resolvedProvider = "openai"
	case "openai-responses":
		resolvedProvider = "openai-responses"
	default:
		return guardRouterUpstream{}, fmt.Errorf("--router supports anthropic, openai, or openai-responses, got provider %q", in.provider)
	}
	origin := strings.TrimSpace(in.baseURL)
	if origin == "" {
		origin = routerOrigin()
	}
	origin = strings.TrimRight(strings.TrimSuffix(strings.TrimRight(origin, "/"), "/v1"), "/")
	if !strings.HasPrefix(origin, "http://") && !strings.HasPrefix(origin, "https://") {
		return guardRouterUpstream{}, fmt.Errorf("router origin %q must be an http:// or https:// URL", origin)
	}
	allowCleartext := in.allowCleartext || guardRouterAllowCleartextFromEnv(getenv)
	if err := guardRouterCheckOriginTransport(origin, allowCleartext); err != nil {
		return guardRouterUpstream{}, err
	}
	rawMap := strings.TrimSpace(in.routerModelMap)
	if rawMap == "" && getenv != nil {
		rawMap = strings.TrimSpace(getenv(guardRouterModelMapEnv))
	}
	if rawMap != "" && strings.TrimSpace(in.modelFlag) != "" {
		return guardRouterUpstream{}, errors.New("--router-model-map cannot be combined with --model — pass only one")
	}
	modelTiers, err := parseGuardRouterModelMap(rawMap)
	if err != nil {
		return guardRouterUpstream{}, err
	}
	up := guardRouterUpstream{origin: origin, provider: resolvedProvider, allowCleartext: allowCleartext, modelTiers: modelTiers}
	if env := strings.TrimSpace(in.apiKeyEnv); env != "" {
		up.key, up.keySource, up.keyFromFlag = strings.TrimSpace(getenv(env)), env, true
		if up.key == "" {
			return guardRouterUpstream{}, fmt.Errorf("--api-key-env %s is set but that env var is empty — export the router key or drop the flag", env)
		}
		return up, nil
	}
	if key := strings.TrimSpace(getenv(guardRouterKeyEnv)); key != "" {
		up.key, up.keySource = key, guardRouterKeyEnv
		return up, nil
	}
	if key, paired := pairedNodeRouterAPIKey(origin); paired {
		if key != "" {
			up.key, up.keySource = key, guardRouterPairedKeySource
			return up, nil
		}
		cfg, err := nodeReadCfg()
		if err != nil || strings.TrimRight(strings.TrimSpace(cfg.URL), "/") != origin {
			return guardRouterUpstream{}, errors.New("--router: paired node configuration changed during key verification; retry")
		}
		if strings.TrimSpace(cfg.Key) != "" {
			return guardRouterUpstream{}, fmt.Errorf("--router: paired node key for %s did not prove the router's possession; re-pair with `fak node use` or pass --api-key-env VAR", origin)
		}
	}
	return up, nil
}

// headers returns the upstream headers carrying the router key: the router accepts only
// `Authorization: Bearer`. nil when keyless, so no auth header is sent at all.
func (u guardRouterUpstream) headers() map[string]string {
	if u.key == "" {
		return nil
	}
	return map[string]string{"Authorization": "Bearer " + u.key}
}

// posture is the upstream posture for --router: the Anthropic wire at the router origin,
// the credential PINNED (the child's own Claude login is ignored and never forwarded),
// no static API key (the router key rides only in the bearer header), and none of the
// subscription token / account-failover machinery.
func (u guardRouterUpstream) effectiveProvider() string {
	if u.provider == "" {
		return "anthropic"
	}
	return u.provider
}

func (u guardRouterUpstream) baseURL() string {
	if u.effectiveProvider() == "anthropic" {
		return u.origin
	}
	return guardOpenAIV1Base(u.origin)
}

func (u guardRouterUpstream) wireRouteLabel() string {
	switch u.effectiveProvider() {
	case "openai":
		return "OpenAI /v1/chat/completions"
	case "openai-responses":
		return "OpenAI /v1/responses"
	default:
		return "Anthropic /v1/messages"
	}
}

func (u guardRouterUpstream) clientCredPhrase() string {
	switch u.effectiveProvider() {
	case "openai", "openai-responses":
		return "no client OpenAI/ChatGPT credential is sent"
	default:
		return "the Claude subscription token is not sent"
	}
}

func parseGuardRouterModelMap(raw string) (map[string]string, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}
	out := map[string]string{}
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		k, v, ok := strings.Cut(part, "=")
		if !ok {
			return nil, fmt.Errorf("--router-model-map entry %q must be tier=model", part)
		}
		tier := strings.ToLower(strings.TrimSpace(k))
		target := strings.TrimSpace(v)
		if target == "" {
			return nil, fmt.Errorf("--router-model-map tier %q has an empty target model", tier)
		}
		switch tier {
		case "main", "small", "fast", "haiku", "sonnet", "opus":
			if tier == "fast" {
				tier = "small"
			}
			out[tier] = target
		default:
			return nil, fmt.Errorf("--router-model-map: unsupported tier %q (want main|small|fast|haiku|sonnet|opus)", tier)
		}
	}
	if len(out) == 0 {
		return nil, nil
	}
	return out, nil
}

func formatGuardRouterModelTiers(tiers map[string]string) string {
	if len(tiers) == 0 {
		return ""
	}
	keys := make([]string, 0, len(tiers))
	for k := range tiers {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, k+"="+tiers[k])
	}
	return strings.Join(parts, ", ")
}

func cloneGuardRouterTiers(in map[string]string) map[string]string {
	if len(in) == 0 {
		return nil
	}
	out := make(map[string]string, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func (u guardRouterUpstream) posture(p guardUpstreamPosture) guardUpstreamPosture {
	p.up = u.effectiveProvider()
	p.resolvedBase = u.baseURL()
	p.pinUpstream = true
	p.extraHeaders = u.headers()
	p.modelTiers = cloneGuardRouterTiers(u.modelTiers)
	return p
}

func guardRouterCatalogModels(origin, key string) ([]string, error) {
	client := &http.Client{Timeout: 2 * time.Second}
	req, err := http.NewRequest(http.MethodGet, strings.TrimRight(origin, "/")+"/v1/models", nil)
	if err != nil {
		return nil, err
	}
	if strings.TrimSpace(key) != "" {
		req.Header.Set("Authorization", "Bearer "+key)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("router /v1/models returned HTTP %d", resp.StatusCode)
	}
	var doc struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return nil, fmt.Errorf("router /v1/models malformed JSON: %w", err)
	}
	ids := make([]string, 0, len(doc.Data))
	for _, d := range doc.Data {
		if id := strings.TrimSpace(d.ID); id != "" {
			ids = append(ids, id)
		}
	}
	return ids, nil
}

func guardRouterAllowCleartextFromEnv(getenv func(string) string) bool {
	if getenv == nil {
		return false
	}
	v := strings.ToLower(strings.TrimSpace(getenv(guardRouterAllowCleartextEnv)))
	return v == "1" || v == "true" || v == "yes"
}

func guardRouterCheckOriginTransport(origin string, allowCleartext bool) error {
	u, err := url.Parse(origin)
	if err != nil || strings.TrimSpace(u.Host) == "" {
		return fmt.Errorf("router origin %q must include a host", origin)
	}
	if strings.EqualFold(u.Scheme, "http") && !guardIsLoopbackHost(u.Host) && !allowCleartext {
		return fmt.Errorf("--router: refusing cleartext http:// origin %s for non-loopback host — prefer https:// or pass --router-allow-cleartext (%s=1) to opt in", origin, guardRouterAllowCleartextEnv)
	}
	return nil
}

func (u guardRouterUpstream) keySourceLabel() string {
	if u.keySource == guardRouterPairedKeySource {
		return guardRouterPairedKeySource
	}
	if u.keyFromFlag && u.keySource != "" {
		return fmt.Sprintf("--api-key-env %s ($%s)", u.keySource, u.keySource)
	}
	if u.keySource != "" {
		return "$" + u.keySource
	}
	return "none"
}

func guardRouterRequiresKey(origin string) (bool, error) {
	client := agentRouterProbeClient(origin)
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	probeClient := *client
	probeClient.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	nonce := make([]byte, 32)
	if _, err := rand.Read(nonce); err != nil {
		return false, err
	}
	encoded := base64.StdEncoding.EncodeToString(nonce)
	for i, path := range []string{gatewayauth.KeyProofPath, "/healthz"} {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, origin+path, nil)
		if err != nil {
			return false, err
		}
		req.Header.Set(routerAuthChallengeHeader, encoded)
		resp, err := probeClient.Do(req)
		if err != nil {
			return false, err
		}
		proof := strings.TrimSpace(resp.Header.Get(routerAuthProofHeader))
		_ = resp.Body.Close()
		if i == 0 {
			if resp.StatusCode == http.StatusServiceUnavailable {
				return false, nil
			}
			if resp.StatusCode == http.StatusNotFound || resp.StatusCode == http.StatusMethodNotAllowed || resp.StatusCode == http.StatusNotImplemented {
				continue
			}
			if resp.StatusCode != http.StatusOK {
				return false, fmt.Errorf("key-proof returned HTTP %d", resp.StatusCode)
			}
			return proof != "", nil
		}
		if resp.StatusCode != http.StatusOK {
			return false, fmt.Errorf("/healthz returned HTTP %d", resp.StatusCode)
		}
		return proof != "", nil
	}
	return false, nil
}

// guardPreflightRouter fails loud before the gateway binds if the router is unreachable or rejects the key.
func guardPreflightRouter(u guardRouterUpstream) error {
	if err := guardRouterCheckOriginTransport(u.origin, u.allowCleartext); err != nil {
		return err
	}
	if _, err := claudeStatusFetcher(u.origin, 2*time.Second); err != nil {
		return fmt.Errorf("--router: the fak router at %s is not reachable: %v\n  start it with `fak serve`, or point FAK_AGENT_ROUTER_ORIGIN or --base-url at it", u.origin, err)
	}
	holdsKey, err := guardRouterRequiresKey(u.origin)
	if err != nil {
		return fmt.Errorf("--router: the fak router at %s failed key-proof preflight: %v", u.origin, err)
	}
	if holdsKey {
		if strings.TrimSpace(u.key) == "" {
			return fmt.Errorf("--router: the fak router at %s requires a key, but none was supplied — export %s or pass --api-key-env VAR", u.origin, guardRouterKeyEnv)
		}
		if verifiedRouterCredential(u.origin, u.key) == "" {
			return fmt.Errorf("--router: the fak router at %s rejected the key from %s (key-possession proof failed); check %s or --api-key-env", u.origin, u.keySourceLabel(), guardRouterKeyEnv)
		}
	}
	if len(u.modelTiers) == 0 {
		return nil
	}
	catalog, err := guardRouterCatalogModels(u.origin, u.key)
	if err != nil {
		return fmt.Errorf("--router: failed to validate tier targets against %s/v1/models: %v", u.origin, err)
	}
	have := make(map[string]bool, len(catalog))
	for _, id := range catalog {
		have[id] = true
	}
	keys := make([]string, 0, len(u.modelTiers))
	for k := range u.modelTiers {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, tier := range keys {
		target := u.modelTiers[tier]
		if !have[target] {
			return fmt.Errorf("--router: mapped tier %s=%q is not in router model catalog at %s/v1/models (available: %s)", tier, target, u.origin, strings.Join(catalog, ", "))
		}
	}
	return nil
}

// guardRouterBanner is the one-line launch note naming where model traffic goes.
func guardRouterBanner(u guardRouterUpstream) string {
	if summary := formatGuardRouterModelTiers(u.modelTiers); summary != "" {
		return fmt.Sprintf("fak guard: --router: model traffic goes to the fak router at %s (%s; %s; tiers: %s)", u.origin, u.wireRouteLabel(), u.authPhrase(), summary)
	}
	return fmt.Sprintf("fak guard: --router: model traffic goes to the fak router at %s (%s; %s)", u.origin, u.wireRouteLabel(), u.authPhrase())
}

// guardRouterAuthLine is the startup report's upstream-auth line for --router, in place
// of the subscription line the pinned Anthropic posture would otherwise print.
func guardRouterAuthLine(u guardRouterUpstream) string {
	line := "fak guard: upstream auth — fak router at " + u.origin + " (" + u.authPhrase() + ")"
	if summary := formatGuardRouterModelTiers(u.modelTiers); summary != "" {
		line += "\nfak guard: router model tiers — " + summary + " (unknown IDs fail with model_not_found)"
	}
	return line
}

func (u guardRouterUpstream) authPhrase() string {
	if u.keySource == "" {
		return "keyless router; " + u.clientCredPhrase()
	}
	if u.keySource == guardRouterPairedKeySource {
		return "router key from paired node as a bearer token; " + u.clientCredPhrase()
	}
	return "router key from $" + u.keySource + " as a bearer token; " + u.clientCredPhrase()
}

// guardRouterFail prints a --router error and exits 2, matching the other upstream
// flag conflicts in cmdGuard.
func guardRouterFail(err error) {
	fmt.Fprintf(os.Stderr, "fak guard: %v\n", err)
	os.Exit(2)
}
