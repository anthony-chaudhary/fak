package main

import (
	"errors"
	"fmt"
	"os"
	"strings"
	"time"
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

// guardRouterUpstream is the resolved --router target.
type guardRouterUpstream struct {
	origin    string // router origin, no trailing slash or /v1 (the Anthropic adapter appends /v1/messages)
	provider  string
	key       string // router gateway key; "" when the router runs keyless
	keySource string // env var or paired node, for the banner ("" when keyless)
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
	up := guardRouterUpstream{origin: origin, provider: resolvedProvider}
	if env := strings.TrimSpace(in.apiKeyEnv); env != "" {
		up.key, up.keySource = strings.TrimSpace(getenv(env)), env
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

func (u guardRouterUpstream) posture(p guardUpstreamPosture) guardUpstreamPosture {
	p.up = u.effectiveProvider()
	p.resolvedBase = u.baseURL()
	p.pinUpstream = true
	p.extraHeaders = u.headers()
	return p
}

// guardPreflightRouter fails loud before the gateway binds when the router is not
// answering /healthz, instead of 502ing on the first real turn.
func guardPreflightRouter(origin string) error {
	_, err := claudeStatusFetcher(origin, 2*time.Second)
	return err
}

// guardRouterBanner is the one-line launch note naming where model traffic goes.
func guardRouterBanner(u guardRouterUpstream) string {
	return fmt.Sprintf("fak guard: --router: model traffic goes to the fak router at %s (%s; %s)", u.origin, u.wireRouteLabel(), u.authPhrase())
}

// guardRouterAuthLine is the startup report's upstream-auth line for --router, in place
// of the subscription line the pinned Anthropic posture would otherwise print.
func guardRouterAuthLine(u guardRouterUpstream) string {
	return "fak guard: upstream auth — fak router at " + u.origin + " (" + u.authPhrase() + ")"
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
