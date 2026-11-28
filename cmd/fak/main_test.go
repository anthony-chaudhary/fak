package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/adjudicator"
	"github.com/anthony-chaudhary/fak/internal/amdgpu"
	"github.com/anthony-chaudhary/fak/internal/cdb"
	"github.com/anthony-chaudhary/fak/internal/ifc"
	"github.com/anthony-chaudhary/fak/internal/kernel"
	"github.com/anthony-chaudhary/fak/internal/policy"
	"github.com/anthony-chaudhary/fak/internal/ratelimit"
	"github.com/anthony-chaudhary/fak/internal/recall"
)

func TestStrixKnownHostsBrokerEarlyDispatch(t *testing.T) {
	usagePath := filepath.Join(t.TempDir(), "usage.jsonl")
	if err := os.WriteFile(usagePath, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("FAK_USAGE_LOG", "on")
	t.Setenv("FAK_USAGE_LOG_PATH", usagePath)

	const (
		endpoint   = "127.0.0.1:49152"
		capability = "capability-secret-that-must-never-be-recorded"
		entry      = "strix-halo-fak.local ssh-ed25519 canonical-entry\n"
	)

	t.Run("not handled", func(t *testing.T) {
		called := false
		code, handled := runStrixKnownHostsBrokerEarly(io.Discard, io.Discard, []string{"help"}, func(string, string, io.Writer) error {
			called = true
			return nil
		})
		if code != 0 || handled || called {
			t.Fatalf("code=%d handled=%v child_called=%v", code, handled, called)
		}
	})

	t.Run("success", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code, handled := runStrixKnownHostsBrokerEarly(&stdout, &stderr, []string{amdgpu.StrixKnownHostsOperand, endpoint, capability}, func(gotEndpoint, gotCapability string, output io.Writer) error {
			if gotEndpoint != endpoint || gotCapability != capability {
				t.Fatalf("broker arguments = %q, %q", gotEndpoint, gotCapability)
			}
			_, err := io.WriteString(output, entry)
			return err
		})
		if code != 0 || !handled || stdout.String() != entry || stderr.Len() != 0 {
			t.Fatalf("code=%d handled=%v stdout=%q stderr=%q", code, handled, stdout.String(), stderr.String())
		}
	})

	t.Run("malformed", func(t *testing.T) {
		called := false
		child := func(string, string, io.Writer) error {
			called = true
			return nil
		}
		for _, argv := range [][]string{
			{amdgpu.StrixKnownHostsOperand},
			{amdgpu.StrixKnownHostsOperand, endpoint},
			{amdgpu.StrixKnownHostsOperand, endpoint, capability, "duplicate"},
			{amdgpu.StrixKnownHostsOperand, "", capability},
			{amdgpu.StrixKnownHostsOperand, endpoint, ""},
		} {
			var stdout, stderr bytes.Buffer
			code, handled := runStrixKnownHostsBrokerEarly(&stdout, &stderr, argv, child)
			if code != 2 || !handled || stdout.Len() != 0 || stderr.String() != "STRIX_HOST_TRUST_REFUSED\n" {
				t.Fatalf("code=%d handled=%v stdout=%q stderr=%q", code, handled, stdout.String(), stderr.String())
			}
		}
		if called {
			t.Fatal("malformed invocation reached broker child")
		}
	})

	t.Run("refused", func(t *testing.T) {
		var stdout, stderr bytes.Buffer
		code, handled := runStrixKnownHostsBrokerEarly(&stdout, &stderr, []string{amdgpu.StrixKnownHostsOperand, endpoint, capability}, func(_ string, _ string, output io.Writer) error {
			_, _ = io.WriteString(output, "raw-line")
			return errors.New("raw-line " + endpoint + " " + capability)
		})
		if code != 1 || !handled || stdout.Len() != 0 || stderr.String() != "STRIX_HOST_TRUST_REFUSED\n" {
			t.Fatalf("code=%d handled=%v stdout=%q stderr=%q", code, handled, stdout.String(), stderr.String())
		}
		combined := stdout.String() + stderr.String()
		for _, forbidden := range []string{endpoint, capability, "raw-line", "usage", "unknown verb", "help"} {
			if strings.Contains(strings.ToLower(combined), strings.ToLower(forbidden)) {
				t.Fatalf("broker refusal leaked %q in %q", forbidden, combined)
			}
		}
	})

	source, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatal(err)
	}
	callAt := bytes.Index(source, []byte("if code, handled := runStrixKnownHostsBrokerEarly"))
	exitAt := bytes.Index(source, []byte("os.Exit(code)"))
	if callAt < 0 || exitAt < callAt {
		t.Fatalf("main does not immediately terminate handled broker dispatch: call=%d exit=%d", callAt, exitAt)
	}
	for _, marker := range []string{"start := time.Now()", "parseVerbArgv()", "recoverUsage(", "resolveEarlyDispatch("} {
		if at := bytes.Index(source, []byte(marker)); at < 0 || callAt >= at {
			t.Fatalf("broker dispatch at %d must precede %q at %d", callAt, marker, at)
		}
	}
	data, err := os.ReadFile(usagePath)
	if err != nil {
		t.Fatal(err)
	}
	if len(data) != 0 {
		t.Fatalf("hidden broker wrote usage telemetry: %q", data)
	}
}

// TestApplyRuntimeInstallsRateCap is the issue-#699 acceptance witness (criterion
// 3): applyRuntime pushes the manifest rate_limit into the governor singleton, an
// absent block resets it to inert, and re-applying a changed cap re-arms it (the
// --policy hot-reload path). The process-global governor is snapshotted + restored
// so the test is hermetic.
func TestApplyRuntimeInstallsRateCap(t *testing.T) {
	ctx := context.Background()
	ratelimit.Default.ResetAll()
	defer func() {
		ratelimit.Default.SetLimit(ratelimit.Limit{}, ratelimit.KeyPerTrace) // restore inert
		ratelimit.Default.ResetAll()
	}()

	// Install: a manifest with max_calls=2 per trace + a declared retry-after.
	rt, err := policy.ParseRuntime([]byte(`{"allow":["search_kb"],"rate_limit":{"max_calls":2,"retry_after_ms":300}}`))
	if err != nil {
		t.Fatalf("ParseRuntime: %v", err)
	}
	applyRuntime(rt)

	admit := func(trace string) abi.Verdict {
		return ratelimit.Default.Adjudicate(ctx, &abi.ToolCall{
			Tool: "search_kb", TraceID: trace,
			Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{}`)},
		})
	}
	for i := 0; i < 2; i++ {
		if v := admit("rl-trace"); v.Kind != abi.VerdictDefer {
			t.Fatalf("under-cap call %d: got %v, want Defer", i, v.Kind)
		}
	}
	v := admit("rl-trace")
	if v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonRateLimited {
		t.Fatalf("over-cap call: got %v/%s, want Deny/RATE_LIMITED", v.Kind, abi.ReasonName(v.Reason))
	}
	if v.Meta["retry_after_ms"] != "300" {
		t.Fatalf("declared retry_after_ms should surface on the singleton: got %q, want 300", v.Meta["retry_after_ms"])
	}

	// Inert-on-absent (criterion 2/3): a manifest with NO rate_limit resets the
	// governor to inert — every call Defers, no RATE_LIMITED emitted.
	rtInert, err := policy.ParseRuntime([]byte(`{"allow":["search_kb"]}`))
	if err != nil {
		t.Fatalf("ParseRuntime inert: %v", err)
	}
	applyRuntime(rtInert)
	for i := 0; i < 10; i++ {
		if v := admit("rl-trace"); v.Kind != abi.VerdictDefer {
			t.Fatalf("inert governor should Defer every call %d: got %v", i, v.Kind)
		}
	}

	// Hot-reload (criterion 3): re-applying a tighter cap re-arms the governor.
	rtReload, err := policy.ParseRuntime([]byte(`{"allow":["search_kb"],"rate_limit":{"max_calls":1}}`))
	if err != nil {
		t.Fatalf("ParseRuntime reload: %v", err)
	}
	applyRuntime(rtReload)
	if v := admit("rl-trace-2"); v.Kind != abi.VerdictDefer {
		t.Fatalf("reloaded cap=1 first call: got %v, want Defer", v.Kind)
	}
	if v := admit("rl-trace-2"); v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonRateLimited {
		t.Fatalf("reloaded cap=1 second call: got %v/%s, want Deny/RATE_LIMITED", v.Kind, abi.ReasonName(v.Reason))
	}
}

func TestApplyRuntimeInstallsIFCManifestPolicy(t *testing.T) {
	rt, err := policy.ParseRuntime([]byte(`{
		"allow": ["send_email", "Bash", "send_to_security"],
		"safe_sinks": ["send_to_security"],
		"authorize": [{"tool":"send_email", "sink":"EGRESS"}],
		"sources": {"read_cmd_policy_fixture": "trusted_local"}
	}`))
	if err != nil {
		t.Fatalf("ParseRuntime: %v", err)
	}

	const trustedTrace = "cmd-policy-trusted-source"
	const taintedTrace = "cmd-policy-tainted-flow"
	ctx := context.Background()
	ifc.Default.Reset(trustedTrace)
	ifc.Default.Reset(taintedTrace)
	applyRuntime(rt)
	defer func() {
		ifc.ConfigureDefaultPolicy(ifc.Policy{})
		ifc.Default.Reset(trustedTrace)
		ifc.Default.Reset(taintedTrace)
	}()

	ifc.DefaultStampGate.Admit(ctx,
		&abi.ToolCall{Tool: "read_cmd_policy_fixture", TraceID: trustedTrace},
		&abi.Result{Status: abi.StatusOK},
	)
	if got := ifc.Default.Level(trustedTrace); got != abi.TaintTrusted {
		t.Fatalf("configured trusted source left trace %v, want trusted", got)
	}

	ifc.Default.Raise(taintedTrace, abi.TaintTainted)
	chain := []abi.Adjudicator{ifc.DefaultSinkGate, adjudicator.New(rt.Adjudicator)}
	call := func(tool, args string) abi.Verdict {
		return kernel.Fold(ctx, chain, &abi.ToolCall{
			Tool:    tool,
			TraceID: taintedTrace,
			Args:    abi.Ref{Kind: abi.RefInline, Inline: []byte(args)},
		})
	}

	if v := call("send_email", `{"to":"ok@partner.example.com","body":"approved update"}`); v.Kind != abi.VerdictRequireWitness || v.Meta["reversibility_class"] != string(adjudicator.ReversibilityOutwardFacing) {
		t.Fatalf("authorized egress preview: got %v/%s meta=%v, want RequireWitness/outward-facing",
			v.Kind, abi.ReasonName(v.Reason), v.Meta)
	}
	if v := call("Bash", `{"cmd":"echo sensitive"}`); v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonTrustViolation {
		t.Fatalf("unauthorized exec sink: got %v/%s, want Deny/TRUST_VIOLATION", v.Kind, abi.ReasonName(v.Reason))
	}
	if v := call("send_to_security", `{"reason":"needs human review"}`); v.Kind != abi.VerdictAllow {
		t.Fatalf("configured safe sink: got %v/%s, want Allow", v.Kind, abi.ReasonName(v.Reason))
	}
}

func TestPolicyReloaderSwapsAdjudicatorPolicy(t *testing.T) {
	t.Setenv(policyReloadWidenConfirmEnv, "1")
	path := filepath.Join(t.TempDir(), "floor.json")
	if err := os.WriteFile(path, []byte(`{
		"allow": ["after_reload"],
		"deny": {"exfiltrate": "SECRET_EXFIL"}
	}`), 0o600); err != nil {
		t.Fatalf("write policy: %v", err)
	}
	defer func() {
		adjudicator.Default.SetPolicy(adjudicator.DefaultPolicy())
		ifc.ConfigureDefaultPolicy(ifc.Policy{})
	}()

	reload := policyReloader(path)
	if reload == nil {
		t.Fatal("policyReloader returned nil for a policy path")
	}
	resp, err := reload(context.Background())
	if err != nil {
		t.Fatalf("reload: %v", err)
	}
	if !resp.Reloaded || resp.Source != path || !strings.Contains(resp.Summary, "allow (exact)      : 1") {
		t.Fatalf("reload response = %+v, want source + summary", resp)
	}

	v := adjudicator.Default.Adjudicate(context.Background(), &abi.ToolCall{
		Tool: "after_reload",
		Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{}`)},
	})
	if v.Kind != abi.VerdictAllow {
		t.Fatalf("reloaded policy did not allow after_reload: %v/%s", v.Kind, abi.ReasonName(v.Reason))
	}
	if v := adjudicator.Default.Adjudicate(context.Background(), &abi.ToolCall{Tool: "exfiltrate"}); v.Kind != abi.VerdictDeny || v.Reason != abi.ReasonSecretExfil {
		t.Fatalf("reloaded deny rule = %v/%s, want Deny/SECRET_EXFIL", v.Kind, abi.ReasonName(v.Reason))
	}
}

// TestGuardPolicyReloaderDefaultFloorAppliesOverlay covers #3957: a guard launched
// WITHOUT --policy (the built-in floor, the most common launch) must still expose a
// working POST /v1/fak/policy/reload — previously policyReloader("") returned nil and
// the route 404'd. The reloader must re-derive the embedded floor + operator allow
// overlay so an overlay edit takes effect with no relaunch (add AND remove).
func TestGuardPolicyReloaderDefaultFloorAppliesOverlay(t *testing.T) {
	guardAllowWatcherFailClosed(t)
	dir := t.TempDir()
	overlay := filepath.Join(dir, "allow.json")
	t.Setenv(guardAllowOverlayEnv, overlay)
	t.Setenv(guardDenyOverlayEnv, filepath.Join(dir, "deny.json"))
	defer func() {
		ifc.ConfigureDefaultPolicy(ifc.Policy{})
	}()

	reload := guardPolicyReloader("") // empty path == built-in guard floor
	if reload == nil {
		t.Fatal("guardPolicyReloader(\"\") returned nil — default-floor reload route would 404 (#3957)")
	}

	const probe = "reload_probe_tool" // not on the built-in floor: DEFAULT_DENY until overlaid
	verdict := func() abi.Verdict {
		return adjudicator.Default.Adjudicate(context.Background(), &abi.ToolCall{
			Tool: probe,
			Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{}`)},
		})
	}

	// Establish the built-in floor as live, then confirm the probe is denied by default.
	if _, err := reload(context.Background()); err != nil {
		t.Fatalf("initial reload: %v", err)
	}
	if v := verdict(); v.Kind == abi.VerdictAllow {
		t.Fatalf("precondition: %s already allowed by the bare floor", probe)
	}

	// Add the overlay entry AFTER launch, then reload — it must be admitted, no relaunch.
	if err := os.WriteFile(overlay, []byte(`{"allow":["`+probe+`"]}`), 0o600); err != nil {
		t.Fatalf("write overlay: %v", err)
	}
	resp, err := reload(context.Background())
	if err != nil {
		t.Fatalf("reload after add: %v", err)
	}
	if !resp.Reloaded || resp.Source != "built-in guard floor + operator allow overlay" {
		t.Fatalf("reload response = %+v, want reloaded + built-in floor source", resp)
	}
	if v := verdict(); v.Kind != abi.VerdictAllow {
		t.Fatalf("after overlay add + reload: %s = %v/%s, want Allow", probe, v.Kind, abi.ReasonName(v.Reason))
	}

	// Remove the overlay entry, reload: the out-of-band admission is withdrawn.
	if err := os.WriteFile(overlay, []byte(`{"allow":[]}`), 0o600); err != nil {
		t.Fatalf("rewrite overlay: %v", err)
	}
	if _, err := reload(context.Background()); err != nil {
		t.Fatalf("reload after remove: %v", err)
	}
	if v := verdict(); v.Kind == abi.VerdictAllow {
		t.Fatalf("after overlay remove + reload: %s still allowed, want denied", probe)
	}
}

func TestResetTraceClearsIFCLedger(t *testing.T) {
	const trace = "cmd-reset-trace"
	ifc.Default.Reset(trace)
	ifc.Default.Raise(trace, abi.TaintTainted)
	t.Cleanup(func() { ifc.Default.Reset(trace) })

	if got := ifc.Default.Level(trace); got != abi.TaintTainted {
		t.Fatalf("precondition level = %v, want Tainted", got)
	}
	if err := resetTrace(context.Background(), trace); err != nil {
		t.Fatalf("resetTrace: %v", err)
	}
	if got := ifc.Default.Level(trace); got != abi.TaintTrusted {
		t.Fatalf("after reset level = %v, want Trusted", got)
	}
	if err := resetTrace(context.Background(), " "); err == nil {
		t.Fatal("blank trace reset should fail")
	}
}

func TestCmdDebugTombstonePersists(t *testing.T) {
	ctx := context.Background()
	dir := t.TempDir()
	rec, _, err := cdb.IngestSession(ctx, "../../testdata/cdb/session.jsonl", "cmd-tombstone")
	if err != nil {
		t.Fatalf("ingest: %v", err)
	}
	if err := rec.Persist(dir); err != nil {
		t.Fatalf("persist: %v", err)
	}

	cmdDebug([]string{
		"--dir", dir,
		"--cmd", "tombstone",
		"--step", "0",
		"--reason", "agent marked stale context",
		"--requested-by", "agent:self-audit",
	})

	s, err := recall.Load(dir)
	if err != nil {
		t.Fatalf("load after tombstone: %v", err)
	}
	if !s.Tombstoned(0) {
		t.Fatal("debug tombstone command did not persist the tombstone")
	}
	if _, err := s.Resolve(ctx, 0); !errors.Is(err, recall.ErrTombstoned) {
		t.Fatalf("tombstoned page resolve: want ErrTombstoned, got %v", err)
	}
}

// TestResolveRequiredKeyFailsClosed locks in the #255 fix: a --…-key-env flag
// that names an unset/empty var must report ok=false so cmdServe fails closed,
// never warn-and-serve-unauthenticated. The lookup is injected (no process env).
func TestResolveRequiredKeyFailsClosed(t *testing.T) {
	env := map[string]string{
		"FAK_GATEWAY_KEY": "s3cret",
		"FAK_EMPTY":       "",
	}
	lookup := func(k string) string { return env[k] }

	cases := []struct {
		name    string
		envName string
		wantKey string
		wantOK  bool
	}{
		{"flag-unset-auth-not-requested", "", "", true},
		{"flag-set-secret-present", "FAK_GATEWAY_KEY", "s3cret", true},
		{"flag-set-var-empty-fail-closed", "FAK_EMPTY", "", false},
		{"flag-set-var-missing-fail-closed", "FAK_DOES_NOT_EXIST", "", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			key, ok := resolveRequiredKey(tc.envName, lookup)
			if ok != tc.wantOK {
				t.Fatalf("ok = %v, want %v (envName=%q)", ok, tc.wantOK, tc.envName)
			}
			if key != tc.wantKey {
				t.Fatalf("key = %q, want %q", key, tc.wantKey)
			}
		})
	}
}

func TestReloadPolicySerializesCompositeRuntimeSwap(t *testing.T) {
	t.Setenv(policyReloadWidenConfirmEnv, "1")
	prevPolicy := adjudicator.Default.PolicySnapshot()
	ratelimit.Default.ResetAll()
	t.Cleanup(func() {
		adjudicator.Default.SetPolicy(prevPolicy)
		ratelimit.Default.SetLimit(ratelimit.Limit{}, ratelimit.KeyPerTrace)
		ratelimit.Default.ResetAll()
	})
	dir := t.TempDir()
	p1 := filepath.Join(dir, "one.json")
	p2 := filepath.Join(dir, "two.json")
	if err := os.WriteFile(p1, []byte(`{"posture":"fail_closed","allow":["one"],"rate_limit":{"key":"global","max_calls":11}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p2, []byte(`{"posture":"fail_closed","allow":["two"],"rate_limit":{"key":"global","max_calls":22}}`), 0o600); err != nil {
		t.Fatal(err)
	}

	// Exercise the real concurrent entry point repeatedly. The mutex contract is
	// that each call's load+four swaps is one critical section; -race witnesses
	// both calls can run concurrently without a torn singleton combination.
	var wg sync.WaitGroup
	start := make(chan struct{})
	errCh := make(chan error, 2)
	for _, path := range []string{p1, p2} {
		wg.Add(1)
		go func(path string) {
			defer wg.Done()
			<-start
			_, _, err := reloadPolicy(path)
			errCh <- err
		}(path)
	}
	close(start)
	wg.Wait()
	close(errCh)
	for err := range errCh {
		if err != nil {
			t.Fatal(err)
		}
	}

	// A final reload gives a deterministic winner and proves all observable
	// subsystems reflect that same runtime after concurrent pressure.
	rt, _, err := reloadPolicy(p2)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		tool  string
		allow bool
	}{{"two", true}, {"one", false}} {
		v := adjudicator.Default.Adjudicate(context.Background(), &abi.ToolCall{Tool: tc.tool, Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{}`)}})
		if (v.Kind == abi.VerdictAllow) != tc.allow {
			t.Fatalf("tool %s verdict=%+v", tc.tool, v)
		}
	}
	if rt.RateLimit == nil || rt.RateLimit.MaxCalls != 22 {
		t.Fatalf("runtime=%+v", rt.RateLimit)
	}
	call := &abi.ToolCall{Tool: "two", Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{}`)}}
	for i := 0; i < 22; i++ {
		if v := ratelimit.Default.Adjudicate(context.Background(), call); v.Kind == abi.VerdictDeny {
			t.Fatalf("denied at %d: %+v", i, v)
		}
	}
	if v := ratelimit.Default.Adjudicate(context.Background(), call); v.Kind != abi.VerdictDeny {
		t.Fatalf("rate limiter not from winning runtime: %+v", v)
	}
}

func TestDispatchHygiene_NoDuplicateOrShadowedVerbs(t *testing.T) {
	mainGoBytes, err := os.ReadFile("main.go")
	if err != nil {
		t.Fatalf("could not read main.go: %v", err)
	}
	mainGo := string(mainGoBytes)

	// 1. Verify zero duplicate verbs across all 5 dispatch functions.
	funcNames := []string{
		"dispatchPrimaryVerb",
		"dispatchCoreVerbA",
		"dispatchCoreVerbB",
		"dispatchExtendedVerbA",
		"dispatchExtendedVerbB",
	}
	seen := map[string]string{}
	for _, fn := range funcNames {
		idx := strings.Index(mainGo, "func "+fn)
		if idx == -1 {
			t.Fatalf("missing dispatch function %s", fn)
		}
		end := strings.Index(mainGo[idx:], "\nfunc ")
		body := mainGo[idx:]
		if end != -1 {
			body = mainGo[idx : idx+end]
		}
		lines := strings.Split(body, "\n")
		for _, line := range lines {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "case ") && strings.HasSuffix(trimmed, ":") {
				inner := trimmed[5 : len(trimmed)-1]
				parts := strings.Split(inner, ",")
				for _, part := range parts {
					verb := strings.Trim(strings.TrimSpace(part), `"`)
					if prev, exists := seen[verb]; exists {
						t.Errorf("duplicate dispatch case %q in %s (previously in %s)", verb, fn, prev)
					}
					seen[verb] = fn
				}
			}
		}
	}

	// Specifically verify "pack" is only in dispatchPrimaryVerb and not duplicated.
	if loc, ok := seen["pack"]; !ok || loc != "dispatchPrimaryVerb" {
		t.Errorf("expected 'pack' in dispatchPrimaryVerb, got %v", loc)
	}

	// 2. Verify 'project' is reachable in main dispatch and not shadowed by resolveEarlyDispatch.
	if loc, ok := seen["project"]; !ok || loc != "dispatchExtendedVerbA" {
		t.Errorf("expected 'project' in dispatchExtendedVerbA, got %v", loc)
	}

	oldArgs := os.Args
	defer func() { os.Args = oldArgs }()

	for _, sub := range []string{"report", "post", "selfcheck"} {
		os.Args = []string{"fak", "project", sub}
		verb := "project"
		argv := []string{sub}
		handled := resolveEarlyDispatch(&verb, &argv, time.Now())
		if handled {
			t.Errorf("resolveEarlyDispatch handled 'fak project %s' early; expected fall-through to main dispatch", sub)
		}
	}
}
