package main

import (
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/dropin"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/harnessprofile"
	"github.com/anthony-chaudhary/fak/internal/openaibase"
)

// guard_provider.go — upstream provider + base-URL resolution and the child
// environment wiring (env-var injection, timeout floors, loopback/health waits)
// for `fak guard`. Split out of guard.go to keep the dispatch surface readable.

// resolveGuardProvider picks the upstream wire for a guard session. An explicit
// --provider value (normalized) always wins. An empty value is inferred from the wrapped
// agent's name via guardDetectProvider, and an unrecognized agent falls back to anthropic
// (Claude Code, the historical default) — so an existing `fak guard -- claude` is
// unchanged while `fak guard -- codex` now picks the OpenAI wire on its own. The bool
// reports whether the wire was inferred, for the banner.
func resolveGuardProvider(flagValue, command string) (provider string, autodetected bool) {
	if v := strings.ToLower(strings.TrimSpace(flagValue)); v != "" {
		return v, false
	}
	if detected, ok := guardDetectProvider(command); ok {
		return detected, true
	}
	return "anthropic", false
}

// guardDetectProvider infers the upstream wire from the wrapped agent's command when the
// operator passes no --provider, so naming a known agent (`fak guard -- codex`) Just
// Works without also having to say `--provider openai`. It now delegates to the
// internal/harnessprofile registry (C2, #1953): the built-in profiles are the SINGLE
// source of truth for which agent maps to which wire, so this is a thin lookup rather
// than a duplicate switch. The recognized names read a base-URL variable guard injects:
// ANTHROPIC_BASE_URL for the Anthropic wire, and OPENAI_BASE_URL plus OPENAI_API_BASE for
// the OpenAI wire (guard sets both, so Aider, which reads OPENAI_API_BASE rather than
// OPENAI_BASE_URL, connects too). An agent no profile recognizes (Goose's split
// OPENAI_HOST + OPENAI_BASE_PATH, an IDE-extension settings panel) is left to an explicit
// --provider/--env on purpose — a miss (recognized=false), which resolveGuardProvider
// turns into the historical anthropic fallback.
//
// Codex is special: current Codex docs prefer the OpenAI **Responses API** and deprecate
// Chat Completions for future removal, so its profile's wire is `openai-responses` rather
// than the plain chat-completions `openai`. That selects fak's Responses adapter for the
// UPSTREAM proxy hop, so current Codex models round-trip on the recommended wire. The
// inbound side already accepts Codex's `/v1/responses` (#925); installGuardCodexConfig
// does the matching repoint, since Codex reads its provider base from config.toml, not the
// OPENAI_BASE_URL env var guard injects for the other OpenAI-wire agents. The profile's
// Lookup ports guardAgentBaseName's normalization, so an absolute path or a wrapped
// launcher still matches identically.
func guardDetectProvider(command string) (provider string, recognized bool) {
	binding, ok, err := harnessprofile.ActiveBinding(command)
	if err != nil || !ok {
		return "", false
	}
	return string(binding.Wire), true
}

// guardAgentBaseName normalizes a wrapped-agent command to its lowercased executable base
// name: any directory component is stripped handling BOTH path separators regardless of
// the host OS (filepath.Base is host-specific — on the Linux CI runner it does not split a
// Windows backslash path, so a launcher like `C:\…\codex.exe` would fail to match there
// even though it works on a Windows dev box; LastIndexAny over `/` and `\` makes the match
// cross-platform), and a Windows .exe/.cmd/.bat/.ps1/.com launcher suffix is removed. It is
// the one place the agent-name match lives, so guardDetectProvider and guardIsCodex agree.
func guardAgentBaseName(command string) string {
	base := strings.ToLower(strings.TrimSpace(command))
	if i := strings.LastIndexAny(base, `/\`); i >= 0 {
		base = base[i+1:]
	}
	switch filepath.Ext(base) {
	case ".exe", ".cmd", ".bat", ".ps1", ".com":
		base = strings.TrimSuffix(base, filepath.Ext(base))
	}
	return base
}

// guardDefaultBaseURL maps a provider (wire) to its public API base URL. It delegates to
// harnessprofile.BaseURLForWire (C2, #1953) so the wire→URL table lives in ONE place: the
// anthropic host is given WITHOUT a /v1 suffix (the gateway's Anthropic client appends the
// Messages path), matching the witnessed `fak serve --provider anthropic --base-url
// https://api.anthropic.com`; both OpenAI wires share the public /v1 base (the chat adapter
// appends "/chat/completions", the Responses adapter appends "/responses"). An unknown wire
// returns "" so the caller can require an explicit --base-url instead of guessing.
func guardDefaultBaseURL(provider string) string {
	return harnessprofile.BaseURLForWire(harnessprofile.Wire(provider))
}

// guardLocalModelDecision decides whether `fak guard` should run a LOCAL in-kernel model
// (fak loading the weights into its own engine) and how that composes with an
// upstream-proxy flag. ggufRef is the raw --gguf value (a non-empty value requests local
// mode); baseURL is --base-url; remoteServe is the normalized --remote-serve base;
// alongsideFlag is --alongside.
//
//   - --gguf alone: local=true, alongside=false — the local model IS the upstream
//     (the historical mode, unchanged).
//   - --gguf + --base-url, or --gguf + --alongside (the provider's DEFAULT base URL,
//     e.g. the plain Claude subscription upstream): local=true, alongside=true — the
//     ALONGSIDE (dual) mode: the gateway serves the small local model for its own model
//     id (or the literal "local") AND proxies every other request to the API upstream
//     (internal/gateway's dual planner). --gguf + an explicit --base-url used to be
//     refused; naming both now MEANS alongside, not a conflict.
//   - --gguf + --remote-serve: still a conflict — a remote `fak serve` already hosts a
//     model, so which box should decode the local id is ambiguous; pass only one.
//   - --alongside without --gguf: a conflict — there is no local model to run alongside.
//
// Pure (no I/O, no exit) so the precedence is unit-tested without standing a model up.
func guardLocalModelDecision(ggufRef, baseURL, remoteServe string, alongsideFlag bool) (local, alongside bool, conflict string) {
	if strings.TrimSpace(ggufRef) == "" {
		if alongsideFlag {
			return false, false, "--alongside requires --gguf <model> — it serves the in-kernel local model alongside the API upstream"
		}
		return false, false, ""
	}
	if strings.TrimSpace(remoteServe) != "" {
		return true, false, "--gguf (local in-kernel model) and --remote-serve are mutually exclusive — pass --gguf with --base-url/--alongside for a local model ALONGSIDE an API upstream, or --remote-serve alone"
	}
	if alongsideFlag || strings.TrimSpace(baseURL) != "" {
		return true, true, ""
	}
	return true, false, ""
}

// normalizeRemoteServe turns a --remote-serve operand (HOST or HOST:PORT, with or
// without a scheme) into the canonical base URL "http://HOST:PORT" the OpenAI-compatible
// wire expects, defaulting the port to 8080 (the documented `fak serve` addr). It is the
// one place the operand grammar lives, so the resolver, the preflight, and the banner all
// agree. "" in -> "" out (feature off). A malformed operand returns an error so cmdGuard
// fails loud before binding, rather than constructing a base URL that 404s mid-session.
func normalizeRemoteServe(operand string) (string, error) {
	s := strings.TrimSpace(operand)
	if s == "" {
		return "", nil
	}
	// Strip a scheme if the operator typed one; we always emit http:// (a remote fak serve
	// on a lab tailnet is plain HTTP — TLS is the gateway's job, not assumed here).
	s = strings.TrimPrefix(strings.TrimPrefix(s, "http://"), "https://")
	s = strings.TrimRight(s, "/")
	if s == "" {
		return "", fmt.Errorf("empty host in %q", operand)
	}
	host, port := s, "8080"
	// A bracketed IPv6 host always needs SplitHostPort; a plain host has a port only if it
	// contains a single colon (an unbracketed "::1" is an IPv6 literal, not host:port).
	if strings.HasPrefix(s, "[") || strings.Count(s, ":") == 1 {
		h, p, err := net.SplitHostPort(s)
		if err != nil {
			return "", fmt.Errorf("invalid host:port %q: %w", operand, err)
		}
		if strings.TrimSpace(h) == "" {
			return "", fmt.Errorf("empty host in %q", operand)
		}
		if n, perr := strconv.Atoi(p); perr != nil || n < 1 || n > 65535 {
			return "", fmt.Errorf("invalid port %q in %q", p, operand)
		}
		host, port = h, p
	}
	return "http://" + net.JoinHostPort(host, port), nil
}

// guardOpenAIV1Base appends the "/v1" the OpenAI-compatible wire expects to a bare remote
// base (http://HOST:PORT -> http://HOST:PORT/v1), so the proxy planner's
// adapter.Endpoint(base, model) lands on the remote `fak serve`'s registered
// /v1/chat/completions route instead of a 404'ing /chat/completions. It is the
// upstream-base twin of guardEnvValue (which adds /v1 to the CHILD's OPENAI_BASE_URL).
// Idempotent: a base that already ends in /v1 (e.g. an operator who typed the long-form
// --base-url http://HOST:PORT/v1 — though --remote-serve and --base-url are mutually
// exclusive, this keeps the helper safe to reuse) is returned unchanged. A trailing slash
// is trimmed first so "http://host:8080/" yields "http://host:8080/v1", not ".../v1".
func guardOpenAIV1Base(base string) string {
	if v, err := openaibase.V1Base(base); err == nil {
		return v
	}
	// Invalid or scheme-less input (for example "127.0.0.1:9999") cannot be normalized by the
	// owner, but it must still get the historical "/v1" append so the bare-base rule holds.
	b := strings.TrimRight(strings.TrimSpace(base), "/")
	if b == "" || strings.HasSuffix(b, "/v1") {
		return b
	}
	return b + "/v1"
}

// guardPreflightRemoteServe confirms a remote `fak serve` is actually answering — and that
// it exposes the OpenAI /v1 SURFACE the proxy hop will use — before guard binds its own
// gateway and execs the agent. A down box (not started, wrong port) is the most common
// --remote-serve failure, and a 404/502 on the first real turn is a far worse place to
// discover it than a one-line fail-loud here.
//
// It probes two routes off the BARE base (http://HOST:PORT, no /v1):
//
//  1. GET <base>/healthz — the root liveness route `fak serve` exposes. Any HTTP response
//     (even a 401) proves a live gateway; only a connection-level failure is fatal.
//  2. GET <base>/v1/models — the OpenAI route `fak serve` registers ALONGSIDE
//     /v1/chat/completions. This is the witness that the /v1 surface the proxy POSTs to is
//     actually mounted: a clean 404 here means the box answers health but does NOT serve
//     the /v1 routes (an older/mis-started serve, or not a fak serve at all), which is
//     exactly the silent "health passes, chat 404s mid-session" trap. Any non-404 response
//     (200, 401, 405) proves the route exists, so only a 404 — or a connection failure — is
//     fatal.
func guardPreflightRemoteServe(baseURL string) error {
	base := openaibase.Origin(baseURL)
	modelsURL, err := openaibase.Endpoint(baseURL, "models")
	if err != nil {
		return err
	}
	client := &http.Client{Timeout: 3 * time.Second}
	resp, err := client.Get(base + "/healthz")
	if err != nil {
		return err
	}
	_ = resp.Body.Close()
	// Confirm the /v1 surface the proxy hop will use is mounted, not just root health.
	mresp, merr := client.Get(modelsURL)
	if merr != nil {
		return merr
	}
	_ = mresp.Body.Close()
	if mresp.StatusCode == http.StatusNotFound {
		return fmt.Errorf("box answers /healthz but /v1/models is 404 — it is not serving the OpenAI /v1 surface (start it with `fak serve --gguf <weights>`, or check it is a fak serve)")
	}
	return nil
}

// guardEnvVar picks the env var that points the child agent at the gateway. An
// explicit --env override always wins; otherwise it is the provider's conventional
// base-URL variable: Anthropic clients (Claude Code, the Anthropic SDKs) read
// ANTHROPIC_BASE_URL; OpenAI-compatible clients read OPENAI_BASE_URL; Gemini CLI reads
// GOOGLE_GEMINI_BASE_URL on its native generateContent wire.
// It is dropin.EnvVar: the drop-in leaf owns the provider→base-URL-variable mapping, and the
// guard must inject the SAME variable the drop-in surface documents or a guarded child and an
// unguarded one point at different places. This used to be a byte-identical private copy.
func guardEnvVar(provider, override string) string { return dropin.EnvVar(provider, override) }

// guardTimeoutFloorS is the generous HTTP write / planner timeout (in seconds) a
// guarded session raises the gateway floors to, so a long frontier turn is never cut
// off mid-stream. It matches the value the always-on dogfood server doc documents.
const guardTimeoutFloorS = 600

// guardStallFloorS is the streaming IDLE-read deadline (in seconds) a guarded session pins
// — deliberately small and INDEPENDENT of guardTimeoutFloorS. It bounds how long a streamed
// upstream may go SILENT mid-turn before the read is aborted, so a stalled API fails fast
// instead of riding the 600s whole-request floor to a ten-minute hang. It must stay well
// under guardTimeoutFloorS and comfortably above the provider's ping/keepalive cadence.
const guardStallFloorS = 60

// guardEnsureTimeoutFloor sets env var `name` to `floorS` seconds ONLY when the
// operator has not already set it. An explicit value — including an explicit "0"
// (Go's no-timeout opt-out) — always wins, so this raises the default without ever
// clobbering a deliberate choice. It is the wiring behind the doc's promise that
// `fak guard` lifts the gateway's 90 s WriteTimeout floor for a wrapped session.
func guardEnsureTimeoutFloor(name string, floorS int) {
	if strings.TrimSpace(os.Getenv(name)) != "" {
		return // operator already chose a value; never clobber it.
	}
	_ = os.Setenv(name, strconv.Itoa(floorS))
}

// guardEnvValue is the base-URL VALUE injected into the child — and the two wires
// disagree on the /v1 suffix, which is the difference between a working session and a
// 404. Anthropic clients append "/v1/messages" and Gemini clients append their native
// versioned model route, so both receive the bare host. OpenAI-compatible clients
// (OpenCode, Codex, the OpenAI SDK, the Vercel AI SDK) treat OPENAI_BASE_URL as ending
// in "/v1" and append
// "/chat/completions" — so the value MUST carry the /v1 the gateway serves its OpenAI
// routes under. Without it the client calls "<host>/chat/completions" and the gateway
// (which exposes "/v1/chat/completions") 404s.
func guardEnvValue(provider, gwURL string) string {
	if provider == "anthropic" || provider == "gemini" {
		return gwURL
	}
	return guardOpenAIV1Base(gwURL)
}

// guardInjectedEnv lists the environment variables guard sets in the child to point it at
// the gateway. An explicit --env override yields exactly that one var (value follows the
// wire's /v1 convention). The Anthropic wire is ANTHROPIC_BASE_URL. The OpenAI-compatible
// wire gets the OpenAI base variables a client might read (OPENAI_BASE_URL and
// OPENAI_API_BASE), plus ANTHROPIC_BASE_URL pointed at the same guard. That last var is
// load-bearing for `fak guard --local -- claude`: the upstream proxy hop is OpenAI
// compatible, but Claude Code still speaks Anthropic Messages to the local guard. The
// Gemini wire gets GOOGLE_GEMINI_BASE_URL with the bare guard URL.
//
// The Anthropic wire additionally carries ENABLE_TOOL_SEARCH=true (#5049, Headroom
// GH#746): Claude Code stops DEFERRING its MCP/system tool schemas — materializing all
// ~35.8k tokens of them into context — when ANTHROPIC_BASE_URL is a custom host and
// ENABLE_TOOL_SEARCH is unset. Guard repoints the base URL, so it must also set the
// guard var or a plain `fak guard -- claude` silently pays the full tool-schema floor
// before the request even reaches the gateway. Client-side complement of the gateway's
// --defer-cold-tools (#3232) and fenced the same way — Anthropic wire only, since the
// deferred schemas fault in provider-side and a non-Anthropic upstream cannot serve the
// tool_search fault-in. An operator-set ENABLE_TOOL_SEARCH is never overridden, and an
// explicit --env override still yields exactly its one var.
func guardInjectedEnv(provider, override, gwURL string) [][2]string {
	val := guardEnvValue(provider, gwURL)
	primary := guardEnvVar(provider, override)
	pairs := [][2]string{{primary, val}}
	if strings.TrimSpace(override) == "" && primary == "OPENAI_BASE_URL" {
		pairs = append(pairs, [2]string{"OPENAI_API_BASE", val})
		pairs = append(pairs, [2]string{"ANTHROPIC_BASE_URL", guardEnvValue("anthropic", gwURL)})
	}
	if strings.TrimSpace(override) == "" && provider == "anthropic" &&
		strings.TrimSpace(os.Getenv(guardEnableToolSearchEnv)) == "" {
		pairs = append(pairs, [2]string{guardEnableToolSearchEnv, guardEnableToolSearchValue})
	}
	return pairs
}

// guardEnableToolSearchEnv preserves Claude Code's own tool-schema deferral across the
// base-URL repoint (#5049): with a custom ANTHROPIC_BASE_URL and this var unset, the
// client materializes every tool schema into context (Headroom GH#746).
const (
	guardEnableToolSearchEnv   = "ENABLE_TOOL_SEARCH"
	guardEnableToolSearchValue = "true"
)

const (
	guardClaudeAutoCompactWindowEnv    = "CLAUDE_CODE_AUTO_COMPACT_WINDOW"
	guardClaudeOneMillionCompactWindow = "1000000"
)

// guardClaudeAutoCompactWindowInjection applies Claude Code's 1M-context workaround only
// when the target model is statically known before the child process is spawned.
func guardClaudeAutoCompactWindowInjection(provider, guardModel string, command []string) [][2]string {
	if provider != "anthropic" || len(command) == 0 {
		return nil
	}
	switch guardAgentBaseName(command[0]) {
	case "claude", "claude-code":
	default:
		return nil
	}
	model := guardStaticClaudeModel(guardModel, command)
	if !guardClaudeOneMillionModel(model) {
		return nil
	}
	if strings.TrimSpace(os.Getenv(guardClaudeAutoCompactWindowEnv)) != "" {
		return nil
	}
	return [][2]string{{guardClaudeAutoCompactWindowEnv, guardClaudeOneMillionCompactWindow}}
}

// guardGitNonInteractiveEnv makes editor/pager-opening git forms FAIL FAST instead of
// silently wedging a headless worker. A `git commit` with no message source — including
// the observed dominant shape where a `-m "msg"` is placed AFTER the `--` pathspec
// separator, so git never parses it as the message flag — falls back to $EDITOR; with no
// TTY that is a hang until the ~2-min turn timeout. The trajectory audit (#2365) measured
// this as the single most expensive recurring worker stall (15 hangs / 12 sessions, one
// $96 session hit it 3x). The repo-guard PreToolUse rung already DETECTS these forms
// (internal/repoguard: INTERACTIVE_HANG) but only warns, so git still runs and hangs —
// the repo's own "detection without enforcement" anti-pattern. Injecting GIT_EDITOR=true /
// GIT_SEQUENCE_EDITOR=: / GIT_PAGER=cat turns the same form into an immediate
// "Aborting commit due to empty commit message" the model recovers from in the same turn,
// for every argument ordering, since the child agent's env propagates to its Bash-tool
// git subprocesses.
//
// Scoped to HEADLESS children only (guardChildInteractive == false): an attended human
// `fak guard -- claude` keeps its real editor and pager. An explicit inherited value is
// never overridden — the operator/author already routed around the editor.
func guardGitNonInteractiveEnv(command []string, getenv func(string) string) [][2]string {
	if guardChildInteractive(command) {
		return nil
	}
	var pairs [][2]string
	for _, kv := range [][2]string{
		{"GIT_EDITOR", "true"},
		{"GIT_SEQUENCE_EDITOR", ":"},
		{"GIT_PAGER", "cat"},
	} {
		if strings.TrimSpace(getenv(kv[0])) == "" {
			pairs = append(pairs, kv)
		}
	}
	return pairs
}

func guardStaticClaudeModel(guardModel string, command []string) string {
	if model := strings.TrimSpace(guardModel); model != "" {
		return model
	}
	for i := 1; i < len(command); i++ {
		arg := strings.TrimSpace(command[i])
		switch {
		case arg == "--":
			return ""
		case arg == "--model" || arg == "-m":
			if i+1 < len(command) {
				return strings.TrimSpace(command[i+1])
			}
			return ""
		case strings.HasPrefix(arg, "--model="):
			return strings.TrimSpace(strings.TrimPrefix(arg, "--model="))
		case strings.HasPrefix(arg, "-m="):
			return strings.TrimSpace(strings.TrimPrefix(arg, "-m="))
		}
	}
	return ""
}

func guardClaudeOneMillionModel(model string) bool {
	return strings.Contains(strings.ToLower(strings.TrimSpace(model)), "[1m]")
}

// guardWaitHealthy blocks until the gateway answers 200 on /healthz, the Serve
// goroutine returns early (its result is delivered on serveErr — e.g. a bound listener
// that fails before /healthz can answer), or the deadline passes. The listener is
// already bound (Serve got it pre-bound), so this normally returns on the first poll;
// the loop covers the goroutine-start gap WITHOUT waiting the full timeout on a dead
// gateway. The consumed return is true iff it drained serveErr (the early-exit case),
// so the caller knows not to drain it again.
func guardWaitHealthy(gwURL string, serveErr <-chan error, timeout time.Duration) (err error, consumed bool) {
	deadline := time.Now().Add(timeout)
	client := &http.Client{Timeout: 500 * time.Millisecond}
	var lastErr error
	for time.Now().Before(deadline) {
		// Did Serve already stop? Then the gateway is dead — fail now, do not poll a
		// corpse for the rest of the timeout.
		select {
		case se := <-serveErr:
			if se == nil {
				se = errors.New("gateway stopped before it became ready")
			}
			return se, true
		default:
		}
		resp, getErr := client.Get(gwURL + "/healthz")
		if getErr == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return nil, false
			}
			lastErr = fmt.Errorf("healthz returned %d", resp.StatusCode)
		} else {
			lastErr = getErr
		}
		time.Sleep(50 * time.Millisecond)
	}
	if lastErr == nil {
		lastErr = fmt.Errorf("timed out after %s", timeout)
	}
	return lastErr, false
}

func guardLoopbackOnly(addr string) bool { return gateway.LoopbackOnly(addr) }
