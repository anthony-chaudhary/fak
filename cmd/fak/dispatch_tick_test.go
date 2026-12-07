package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/dispatchorder"
	"github.com/anthony-chaudhary/fak/internal/dispatchtick"
	"github.com/anthony-chaudhary/fak/internal/workerworktree"
)

// dispatchTickFixtureCores / dispatchTickFixtureRAMMB / dispatchTickFixtureThreads are the
// host-resource fixture every tick test runs against (both probe seams in the helper below
// return them). Cap terms derived from the host are therefore a property of the FIXTURE, and
// a test may assert them by derivation instead of by a literal that only holds on a
// 64-core box.
const (
	dispatchTickFixtureCores   = 64
	dispatchTickFixtureRAMMB   = 128000
	dispatchTickFixtureThreads = 1000
)

func withDispatchJSONHelper(t *testing.T, fn func(root string, args ...string) (map[string]any, error)) {
	t.Helper()
	installReadyDispatchWorkerPreflightProbe(t)
	// Pin the per-worker host budgets to their built-in defaults. The resource PROBE is
	// stubbed below, but the budgets the cap fold divides those resources BY are read from
	// the environment, and a live dogfood session exports a hand-calibrated set (e.g.
	// FAK_HOST_CORES_PER_WORKER=1, which doubles the fixture's host_cap from 32 to 64).
	// Pinning the defaults keeps every tick test's host_cap a function of the fixture alone,
	// so a local run agrees with CI instead of with the operator's shell. A test that wants a
	// different calibration overrides these after calling the helper.
	t.Setenv("FAK_HOST_CORES_PER_WORKER", strconv.Itoa(dispatchtick.HostCoresPerWorker))
	t.Setenv("FAK_HOST_RAM_MB_PER_WORKER", strconv.Itoa(dispatchtick.HostRAMMBPerWorker))
	t.Setenv("FAK_HOST_THREADS_PER_CORE", strconv.Itoa(dispatchtick.HostThreadsPerCore))
	t.Setenv("FAK_HOST_THREADS_PER_WORKER", strconv.Itoa(dispatchtick.HostThreadsPerWorker))
	t.Setenv("FLEET_WORKER_BACKEND", "claude")
	oldWorkerLoad := dispatchWorkerLoad
	dispatchWorkerLoad = &dispatchWorkerLoadSignal{}
	t.Cleanup(func() { dispatchWorkerLoad = oldWorkerLoad })
	old := dispatchRunJSON
	oldExternal := dispatchRunExternalJSON
	oldResources := dispatchProbeHostResources
	oldBuildResources := dispatchBuildHostResources
	oldWorkerCount := dispatchProbeWorkerCount
	oldProcesses := dispatchProbeProcesses
	oldFreshSeat := dispatchProbeFreshSeat
	oldReadAccountRoster := dispatchReadAccountRoster
	oldFetchIssue := dispatchFetchIssue
	oldRouteIssues := dispatchRouteIssues
	dispatchRunJSON = func(root string, _ io.Writer, _ time.Duration, args ...string) (map[string]any, error) {
		return fn(root, args...)
	}
	oldSessionRegistry := dispatchSessionRegistry
	dispatchSessionRegistry = func(root string, _ time.Duration) (map[string]any, error) {
		return fn(root, filepath.Join("tools", "fleet_sessions.py"), "registry")
	}
	dispatchRunExternalJSON = func(root string, _ time.Duration, name string, args ...string) (map[string]any, error) {
		if name == "dos" {
			return map[string]any{"alive": float64(0), "target": float64(3), "verdict": "FILLING"}, nil
		}
		return nil, fmt.Errorf("unexpected external helper %q %v", name, args)
	}
	hostFixture := dispatchtick.HostResources{
		Cores:        dispatchtick.IntPtr(dispatchTickFixtureCores),
		FreeRAMMB:    dispatchtick.IntPtr(dispatchTickFixtureRAMMB),
		TotalThreads: dispatchtick.IntPtr(dispatchTickFixtureThreads),
	}
	dispatchProbeHostResources = func() dispatchtick.HostResources { return hostFixture }
	dispatchBuildHostResources = func(dispatchtick.ProcGuardInput) dispatchtick.HostResources { return hostFixture }
	dispatchProbeWorkerCount = func(root, product string) int { return 0 }
	dispatchProbeProcesses = func() dispatchtick.ProcGuardInput {
		return dispatchtick.ProcGuardInput{
			Processes:  []dispatchtick.ProcInfo{{PID: 1, Name: "worker", Threads: dispatchtick.IntPtr(10)}},
			Thresholds: dispatchtick.DefaultProcGuardThresholds(),
		}
	}
	dispatchProbeFreshSeat = func(string, string) int { return 0 }
	dispatchReadAccountRoster = func(root string) ([]dispatchtick.AccountRow, error) {
		return []dispatchtick.AccountRow{
			{Account: ".claude-preflight", Tag: "acct-preflight", Product: "claude", Dir: filepath.Join(root, "acct"), Available: true, ModelTier: 1, Model: "claude"},
			{Account: ".claude-wave-b", Tag: "acct-wave-b", Product: "claude", Dir: filepath.Join(root, "acct-b"), Available: true, ModelTier: 1, Model: "claude"},
			{Account: ".claude-blocked", Tag: "blocked", Product: "claude", Dir: filepath.Join(root, "blocked"), Available: false, ModelTier: 1, Model: "claude", BlockReason: "usage limit"},
		}, nil
	}
	dispatchFetchIssue = func(root string, issue int) dispatchIssueInfo {
		return dispatchIssueInfo{
			Number: issue,
			Title:  "first-class fak dispatch verb",
			Body:   "Resolve the issue and keep literal braces like {\"ok\":true} intact.",
			Labels: []string{"cmd"},
		}
	}
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"cmd": {
					Tree: []string{"cmd/**"},
					// 1338 is the OLDEST (lowest) cmd issue, so the default oldest-first
					// pick selects it; a newer 1400 sits behind it on the same lane.
					Issues: []int{1400, 1338},
					Count:  2,
				},
				"docs": {
					Tree:   []string{"docs/**"},
					Issues: []int{12},
					Count:  1,
				},
			},
		}, nil
	}
	t.Cleanup(func() {
		dispatchRunJSON = old
		dispatchSessionRegistry = oldSessionRegistry
		dispatchRunExternalJSON = oldExternal
		dispatchProbeHostResources = oldResources
		dispatchBuildHostResources = oldBuildResources
		dispatchProbeWorkerCount = oldWorkerCount
		dispatchProbeProcesses = oldProcesses
		dispatchProbeFreshSeat = oldFreshSeat
		dispatchReadAccountRoster = oldReadAccountRoster
		dispatchFetchIssue = oldFetchIssue
		dispatchRouteIssues = oldRouteIssues
	})
}

func dispatchHappyHelper(t *testing.T) func(root string, args ...string) (map[string]any, error) {
	t.Helper()
	return func(root string, args ...string) (map[string]any, error) {
		t.Helper()
		if len(args) == 0 {
			return nil, fmt.Errorf("missing helper argv")
		}
		switch filepath.Base(args[0]) {
		case "fleet_sessions.py":
			return map[string]any{"ok": true}, nil
		case "fleet_accounts.py":
			return nil, fmt.Errorf("dispatch should use native account routing, not fleet_accounts.py %v", args)
		default:
			return nil, fmt.Errorf("unexpected helper %q (argv %v)", args[0], args)
		}
	}
}

func TestDispatchAccountRosterSnapshotServesOneAdjacentRead(t *testing.T) {
	oldBuild := dispatchRosterBuild
	dispatchRosterSnapshots.Lock()
	dispatchRosterSnapshots.byRoot = nil
	dispatchRosterSnapshots.Unlock()
	builds := 0
	dispatchRosterBuild = func(root string) ([]dispatchtick.AccountRow, error) {
		builds++
		return []dispatchtick.AccountRow{{Tag: "seat-a", Product: "claude"}}, nil
	}
	t.Cleanup(func() {
		dispatchRosterBuild = oldBuild
		dispatchRosterSnapshots.Lock()
		dispatchRosterSnapshots.byRoot = nil
		dispatchRosterSnapshots.Unlock()
	})
	root := t.TempDir()
	first, err := dispatchReadAccountRosterNative(root)
	if err != nil {
		t.Fatal(err)
	}
	first[0].Tag = "mutated"
	second, err := dispatchReadAccountRosterNative(root)
	if err != nil {
		t.Fatal(err)
	}
	if builds != 1 || second[0].Tag != "seat-a" {
		t.Fatalf("builds=%d second=%+v", builds, second)
	}
	if _, err := dispatchReadAccountRosterNative(root); err != nil {
		t.Fatal(err)
	}
	if builds != 2 {
		t.Fatalf("snapshot served more than one adjacent read: builds=%d", builds)
	}
}

func TestDispatchAccountRosterSnapshotDoesNotCacheErrors(t *testing.T) {
	oldBuild := dispatchRosterBuild
	dispatchRosterSnapshots.Lock()
	dispatchRosterSnapshots.byRoot = nil
	dispatchRosterSnapshots.Unlock()
	builds := 0
	dispatchRosterBuild = func(root string) ([]dispatchtick.AccountRow, error) {
		builds++
		if builds == 1 {
			return nil, fmt.Errorf("transient")
		}
		return []dispatchtick.AccountRow{{Tag: "seat-a", Product: "claude"}}, nil
	}
	t.Cleanup(func() {
		dispatchRosterBuild = oldBuild
		dispatchRosterSnapshots.Lock()
		dispatchRosterSnapshots.byRoot = nil
		dispatchRosterSnapshots.Unlock()
	})
	root := t.TempDir()
	if _, err := dispatchReadAccountRosterNative(root); err == nil {
		t.Fatal("expected transient build error")
	}
	if _, err := dispatchReadAccountRosterNative(root); err != nil {
		t.Fatalf("error was cached: %v", err)
	}
	if builds != 2 {
		t.Fatalf("builds=%d, want retry after error", builds)
	}
}

func TestDispatchTickPreflightRefusalSkipsIssueRouter(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	dispatchProbeWorkerCount = func(root, product string) int { return 1 }
	routed := false
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		routed = true
		return dispatchtick.RouterPayload{}, fmt.Errorf("router must not run after refusal")
	}
	root := t.TempDir()
	out, errb, code := runDispatchAt("tick", "--workspace", root, "--backend", "claude", "--max-workers", "1", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit=%d stderr=%s out=%s", code, errb, out)
	}
	if routed {
		t.Fatal("issue router ran after preflight refused capacity")
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatal(err)
	}
	if got["verdict"] != dispatchtick.PreflightRefuseAtCap || got["action"] != "refused" {
		t.Fatalf("payload=%v", got)
	}
	timings := mapAt(got, "timings_ms")
	if _, ok := timings["lane_pick"]; ok {
		t.Fatalf("refused tick recorded lane_pick: %v", timings)
	}
}

func TestDispatchPromptCarriesDevelopmentBranchRole(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "dos.toml"), []byte("[branch_roles]\ndevelopment_branch = \"dev\"\nrelease_branch = \"main\"\nrelease_source = \"dev\"\npublic_front_door = \"main\"\n"), 0o644); err != nil {
		t.Fatalf("write dos.toml: %v", err)
	}
	oldFetchIssue := dispatchFetchIssue
	dispatchFetchIssue = func(root string, issue int) dispatchIssueInfo {
		return dispatchIssueInfo{
			Number: issue,
			Title:  "branch-aware worker prompt",
			Body:   "Make ordinary issue workers use the development branch role.",
			Labels: []string{"dispatch"},
		}
	}
	t.Cleanup(func() { dispatchFetchIssue = oldFetchIssue })

	got, err := dispatchPrompt(root, io.Discard, 1699, "dispatchtick")
	if err != nil {
		t.Fatalf("dispatchPrompt: %v", err)
	}
	if got["development_branch"] != "dev" || got["branch_role_error"] != nil {
		t.Fatalf("branch role fields = %#v", got)
	}
	prompt := dispatchMapString(got, "prompt")
	for _, want := range []string{"configured development branch `dev`", "just commit on `dev`"} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("prompt missing %q:\n%s", want, prompt)
		}
	}
	for _, stale := range []string{"Work on `main` ONLY", "Just commit on main"} {
		if strings.Contains(prompt, stale) {
			t.Fatalf("prompt contains stale branch wording %q:\n%s", stale, prompt)
		}
	}
}

func TestDispatchPromptCarriesResumeWitnessState(t *testing.T) {
	root := t.TempDir()
	runsDir := filepath.Join(root, dispatchtick.RunsDirName)
	writeDispatchProgressRows(t, runsDir, []map[string]any{
		{"utc": "2026-07-01T00:00:00Z", "witnessed_numbers": []int{12}, "audit_error": "old audit unavailable"},
		{
			"utc": "2026-07-01T01:00:00Z",
			"close_result": map[string]any{
				"issue":          1794,
				"ok":             false,
				"verdict":        "NO_COMMIT",
				"blocker_reason": "no audited commit bound to #1794",
			},
		},
	})
	oldView := dispatchTickView
	dispatchTickView = "current"
	t.Cleanup(func() { dispatchTickView = oldView })
	oldFetchIssue := dispatchFetchIssue
	dispatchFetchIssue = func(root string, issue int) dispatchIssueInfo {
		return dispatchIssueInfo{
			Number: issue,
			Title:  "resume worker prompt",
			Body:   "Worker self-report: this is done.",
			Labels: []string{"dispatch"},
			State:  "OPEN",
		}
	}
	t.Cleanup(func() { dispatchFetchIssue = oldFetchIssue })

	got, err := dispatchPrompt(root, io.Discard, 1794, "cmd")
	if err != nil {
		t.Fatalf("dispatchPrompt: %v", err)
	}
	prompt := dispatchMapString(got, "prompt")
	for _, want := range []string{
		"resume witness state (independent; not worker self-report):",
		"- Last commit audit: commit-audit close_result ok=false verdict=NO_COMMIT reason=no audited commit bound to #1794",
		"- Last route decision: view=current lane=cmd target=#1794",
		"- Last issue status: OPEN",
	} {
		if !strings.Contains(prompt, want) {
			t.Fatalf("prompt missing resume witness row %q:\n%s", want, prompt)
		}
	}
	if strings.Index(prompt, "resume witness state") > strings.Index(prompt, "issue body (verbatim") {
		t.Fatalf("resume witness state should render before raw issue body:\n%s", prompt)
	}
}

func TestDispatchCodexProcessPIDsCollapseNodeWrapperAndNativeChild(t *testing.T) {
	rows := []dispatchCodexProcessRow{
		{
			PID:     10,
			PPID:    1,
			Name:    "node.exe",
			Cmdline: `C:\Program Files\nodejs\node.exe C:\Users\example\AppData\Roaming\npm\node_modules\@openai\codex\bin\codex.js`,
		},
		{PID: 11, PPID: 10, Name: "codex.exe", Cmdline: `C:\...\codex.exe`},
		{
			PID:     20,
			PPID:    1,
			Name:    "node",
			Cmdline: "/usr/bin/node /x/node_modules/@openai/codex/bin/codex.js",
		},
		{PID: 30, PPID: 1, Name: "node", Cmdline: "/usr/bin/node /x/not-codex.js"},
	}
	got := dispatchCodexProcessPIDs(rows)
	if len(got) != 2 || !got[11] || !got[20] {
		t.Fatalf("codex pids = %v, want native child 11 and orphan wrapper 20", got)
	}
}

func TestDispatchCodexProcessPIDsExcludeSidecarAncestorChild(t *testing.T) {
	rows := []dispatchCodexProcessRow{
		{
			PID:     10,
			PPID:    5,
			Name:    "node.exe",
			Cmdline: `C:\Program Files\nodejs\node.exe C:\Users\example\AppData\Roaming\npm\node_modules\@openai\codex\bin\codex.js`,
		},
		{PID: 11, PPID: 10, Name: "codex.exe", Cmdline: `C:\...\codex.exe`},
		{PID: 20, PPID: 1, Name: "codex.exe", Cmdline: `C:\...\codex.exe`},
	}
	got := dispatchCodexProcessPIDsExcludingParents(rows, map[int]bool{5: true})
	if len(got) != 1 || !got[20] {
		t.Fatalf("codex pids = %v, want only standalone native session 20", got)
	}
}

func TestDispatchCodexSeatIgnoresAmbientUIProcesses(t *testing.T) {
	t.Setenv("FAK_CODEX_OAUTH_SESSIONS", "10")
	oldCodex, oldWorkers := dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows
	rows := func() ([]dispatchCodexProcessRow, error) {
		return []dispatchCodexProcessRow{
			{PID: 42, Name: "codex.exe", Cmdline: `codex`},
			{PID: 43, Name: "node.exe", Cmdline: `node C:\npm\@openai\codex\bin\codex.js`},
			{PID: 44, PPID: 43, Name: "codex.exe", Cmdline: `codex`},
		}, nil
	}
	dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows = rows, rows
	t.Cleanup(func() {
		dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows = oldCodex, oldWorkers
	})

	seat := dispatchPreflightSeat(t.TempDir(), io.Discard, "codex")
	if seat.Total == nil || *seat.Total != 10 {
		t.Fatalf("codex seat total = %v, want 10", seat.Total)
	}
	if seat.Free == nil || *seat.Free != 10 || seat.Leased == nil || *seat.Leased != 0 || seat.Depleted {
		t.Fatalf("codex seat = %+v, want free=10 leased=0 not depleted", seat)
	}
	if got := dispatchProductWorkerCount(t.TempDir(), "codex"); got != 0 {
		t.Fatalf("codex product worker count = %d, want ambient UI processes excluded", got)
	}
}

func TestDispatchCodexSeatCountsMarkedWorker(t *testing.T) {
	t.Setenv("FAK_CODEX_OAUTH_SESSIONS", "10")
	oldCodex, oldWorkers := dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows
	rows := func() ([]dispatchCodexProcessRow, error) {
		return []dispatchCodexProcessRow{
			{PID: 42, Name: "codex.exe", Cmdline: `codex`},
			{PID: 50, Name: "codex.exe", Cmdline: `codex exec resolve GitHub issue #7827`},
		}, nil
	}
	dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows = rows, rows
	t.Cleanup(func() {
		dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows = oldCodex, oldWorkers
	})

	seat := dispatchPreflightSeat(t.TempDir(), io.Discard, "codex")
	if seat.Free == nil || *seat.Free != 9 || seat.Leased == nil || *seat.Leased != 1 || seat.Depleted {
		t.Fatalf("codex seat = %+v, want free=9 leased=1 not depleted", seat)
	}
}

func TestDispatchCodexAmbientOAuthBucketKeepsConfiguredCap(t *testing.T) {
	t.Setenv("FAK_CODEX_OAUTH_SESSIONS", "10")
	home := t.TempDir()
	if err := os.MkdirAll(filepath.Join(home, ".codex"), 0o755); err != nil {
		t.Fatalf("mkdir codex auth dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(home, ".codex", "auth.json"), []byte(`{"ok":true}`), 0o644); err != nil {
		t.Fatalf("write codex auth: %v", err)
	}
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("CODEX_HOME", filepath.Join(home, ".codex"))
	withDispatchJSONHelper(t, func(root string, args ...string) (map[string]any, error) {
		return map[string]any{"ok": true}, nil
	})
	// The shared helper's `dos loop` stub arms a kernel lease target of 3, which is
	// below the configured cap of 4 and would bind cap_terms as "lease" -- masking the
	// property under test. Raise the lease target above the configured cap so the only
	// terms left that could shrink the cap are the codex seat/worker census this test
	// is about (ambient UIs must consume neither).
	helperExternal := dispatchRunExternalJSON
	dispatchRunExternalJSON = func(root string, timeout time.Duration, name string, args ...string) (map[string]any, error) {
		if name == "dos" {
			return map[string]any{"alive": float64(0), "target": float64(10), "verdict": "FILLING"}, nil
		}
		return helperExternal(root, timeout, name, args...)
	}
	t.Cleanup(func() { dispatchRunExternalJSON = helperExternal })
	oldCodex, oldWorkers := dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows
	rows := func() ([]dispatchCodexProcessRow, error) {
		return []dispatchCodexProcessRow{
			{PID: 42, Name: "codex.exe", Cmdline: `codex`},
			{PID: 43, Name: "node.exe", Cmdline: `node C:\npm\@openai\codex\bin\codex.js`},
			{PID: 44, PPID: 43, Name: "codex.exe", Cmdline: `codex`},
		}, nil
	}
	dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows = rows, rows
	t.Cleanup(func() {
		dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows = oldCodex, oldWorkers
	})

	root := t.TempDir()
	if workers := dispatchProductWorkerCount(root, "codex"); workers != 0 {
		t.Fatalf("attributable codex workers = %d, want 0 for ambient UI processes", workers)
	}
	got, err := dispatchPreflight(root, io.Discard, 4, "engineering", "codex")
	if err != nil {
		t.Fatalf("dispatchPreflight: %v", err)
	}
	if got["verdict"] != dispatchtick.PreflightOKVerdict {
		t.Fatalf("verdict = %v, want SPAWN_OK; payload=%v", got["verdict"], got)
	}
	if got["cap"] != 4 {
		t.Fatalf("cap = %v, want configured cap 4; cap_terms=%v", got["cap"], got["cap_terms"])
	}
	if terms, _ := got["cap_terms"].(map[string]any); terms["limiting"] != "configured" {
		t.Fatalf("cap_terms.limiting = %v, want configured (ambient UIs must not bind a cap term); cap_terms=%v", terms["limiting"], terms)
	}
	if got["live"] != 0 || got["headroom"] != 4 {
		t.Fatalf("live=%v headroom=%v, want 0/4: ambient Codex UIs are not fleet workers", got["live"], got["headroom"])
	}
}

func TestDispatchReadAccountRosterNativeLoadsRegistryAndPolicyWeights(t *testing.T) {
	root := t.TempDir()
	t.Setenv("FLEET_REG_DIR", "")
	t.Setenv("FLEET_POLICY_PATH", "")
	t.Setenv("FLEET_POLICY_DIR", "")
	t.Setenv("FLEET_USER_HOME", filepath.Join(root, "empty-home"))
	t.Setenv("FLEET_CONFIG_HOME", filepath.Join(root, "empty-config"))
	writeDispatchJSONFixture(t, filepath.Join(root, "tools", "_registry", "sessions.json"), map[string]any{
		"accounts": []any{
			map[string]any{
				"account":         ".claude-day26",
				"tag":             "day26",
				"config_dir":      "C:\\Users\\U\\.claude-day26",
				"available":       true,
				"active_sessions": 8,
				"live_sessions":   2,
			},
			map[string]any{
				"account":    "opencode-zai2",
				"config_dir": "C:\\Users\\U\\opencode-zai2",
				"available":  true,
			},
			map[string]any{
				"account":    ".claude-hidden",
				"tag":        "hidden",
				"kind":       "excluded",
				"config_dir": "C:\\Users\\U\\.claude-hidden",
				"available":  true,
			},
			map[string]any{
				"account":      ".claude-needslogin",
				"tag":          "needslogin",
				"config_dir":   "C:\\Users\\U\\.claude-needslogin",
				"available":    true,
				"login_status": "needs_login",
				"can_serve":    false,
			},
		},
	})
	writeDispatchJSONFixture(t, filepath.Join(root, "tools", "_registry", "accounts_policy.json"), map[string]any{
		"route_weights": map[string]any{
			"claude:day26":  20,
			"opencode:zai2": 5,
		},
	})

	rows, err := dispatchReadAccountRosterNative(root)
	if err != nil {
		t.Fatalf("dispatchReadAccountRosterNative: %v", err)
	}
	byTag := map[string]dispatchtick.AccountRow{}
	for _, row := range rows {
		byTag[row.Tag] = row
	}
	if byTag["day26"].RouteWeight != 20 || byTag["day26"].Product != "claude" || byTag["day26"].ModelTier != 1 {
		t.Fatalf("day26 row = %+v, want policy-weighted tier-1 claude", byTag["day26"])
	}
	if byTag["zai2"].RouteWeight != 5 || byTag["zai2"].Product != "opencode" || byTag["zai2"].ModelTier != 2 {
		t.Fatalf("zai2 row = %+v, want policy-weighted inferred opencode tier 2", byTag["zai2"])
	}
	if byTag["needslogin"].Available || byTag["needslogin"].LoginStatus != "needs_login" ||
		byTag["needslogin"].BlockReason == "" {
		t.Fatalf("needslogin row = %+v, want login-gated blocked row", byTag["needslogin"])
	}
	route := dispatchtick.RouteAccount(dispatchtick.AccountRouteInput{Rows: rows, Product: "claude", WorkKind: "engineering"})
	if !route.OK || route.Account.Tag != "day26" {
		t.Fatalf("route = %+v, want day26 and not excluded hidden row", route)
	}
}

func TestDispatchReadAccountRosterNativePrefersAuthoritativeFleetAccounts(t *testing.T) {
	root := t.TempDir()
	home := filepath.Join(root, "home")
	configHome := filepath.Join(root, "config")
	t.Setenv("FLEET_REG_DIR", "")
	t.Setenv("FLEET_POLICY_PATH", "")
	t.Setenv("FLEET_POLICY_DIR", "")
	t.Setenv("FLEET_USER_HOME", home)
	t.Setenv("FLEET_CONFIG_HOME", configHome)
	writeDispatchClaudeAccount(t, home, ".claude-day26", "same-account", "day26@example.test")
	writeDispatchClaudeAccount(t, home, ".claude-day30", "same-account", "day26@example.test")
	writeDispatchClaudeAccount(t, home, ".claude-july2", "unique-account", "july2@example.test")
	writeDispatchJSONFixture(t, filepath.Join(root, "tools", "_registry", "sessions.json"), map[string]any{
		"accounts": []any{
			map[string]any{"account": ".claude-day30", "tag": "day30", "available": true, "active_sessions": 0},
		},
		"sessions": []any{},
	})
	writeDispatchJSONFixture(t, filepath.Join(root, "tools", "_registry", "accounts_policy.json"), map[string]any{
		"route_weights": map[string]any{
			"day30": 100,
			"july2": 10,
		},
	})

	rows, err := dispatchReadAccountRosterNative(root)
	if err != nil {
		t.Fatalf("dispatchReadAccountRosterNative: %v", err)
	}
	byTag := map[string]dispatchtick.AccountRow{}
	for _, row := range rows {
		byTag[row.Tag] = row
	}
	if byTag["day30"].IdentityRole != "duplicate" {
		t.Fatalf("day30 row = %+v, want duplicate identity from authoritative fleet account roster", byTag["day30"])
	}
	route := dispatchtick.RouteAccount(dispatchtick.AccountRouteInput{Rows: rows, Product: "claude", WorkKind: "engineering"})
	if !route.OK || route.Account.Tag != "july2" {
		t.Fatalf("route = %+v, want july2; duplicate day30 must not win despite higher weight", route)
	}
}

func writeDispatchClaudeAccount(t *testing.T, home, name, uuid, email string) {
	t.Helper()
	dir := filepath.Join(home, name)
	if err := os.MkdirAll(filepath.Join(dir, "projects"), 0o755); err != nil {
		t.Fatalf("mkdir account %s: %v", name, err)
	}
	writeDispatchJSONFixture(t, filepath.Join(dir, ".claude.json"), map[string]any{
		"oauthAccount": map[string]any{
			"accountUuid":  uuid,
			"emailAddress": email,
		},
	})
	if err := os.WriteFile(filepath.Join(dir, ".credentials.json"), []byte(`{}`), 0o644); err != nil {
		t.Fatalf("write credentials for %s: %v", name, err)
	}
}

func TestDispatchLiveSeatLeasesReadsLiveAccountSidecars(t *testing.T) {
	runsDir := t.TempDir()
	liveStem := filepath.Join(runsDir, "resolve-99-20000101-000000")
	if err := os.WriteFile(liveStem+".pid", []byte(fmt.Sprint(os.Getpid())), 0o644); err != nil {
		t.Fatalf("write live pid: %v", err)
	}
	writeDispatchJSONFixture(t, liveStem+dispatchtick.AccountSidecarSuffix, map[string]any{
		"tag": "acct",
		"dir": "C:\\Users\\U\\.claude-acct",
	})
	if err := os.WriteFile(filepath.Join(runsDir, "resolve-100-20000101-000000.pid"), []byte("0"), 0o644); err != nil {
		t.Fatalf("write stale pid: %v", err)
	}

	leases := dispatchLiveSeatLeases(runsDir)
	if len(leases) != 1 {
		t.Fatalf("leases = %+v, want one live lease", leases)
	}
	if leases[0].Worker != "resolve-99-20000101-000000" || leases[0].PID != os.Getpid() || leases[0].Tag != "acct" {
		t.Fatalf("lease = %+v, want live acct sidecar", leases[0])
	}
}

func TestDispatchLiveSeatLeasesReadsRepairWorkers(t *testing.T) {
	runsDir := t.TempDir()
	liveStem := filepath.Join(runsDir, "repair-1906-20000101-000000")
	if err := os.WriteFile(liveStem+".pid", []byte(fmt.Sprint(os.Getpid())), 0o644); err != nil {
		t.Fatalf("write live repair pid: %v", err)
	}
	writeDispatchJSONFixture(t, liveStem+dispatchtick.AccountSidecarSuffix, map[string]any{
		"tag": "repair-acct",
		"dir": "C:\\Users\\U\\.claude-repair",
	})

	leases := dispatchLiveSeatLeases(runsDir)
	if len(leases) != 1 {
		t.Fatalf("leases = %+v, want one live repair lease", leases)
	}
	if leases[0].Worker != "repair-1906-20000101-000000" || leases[0].PID != os.Getpid() || leases[0].Tag != "repair-acct" {
		t.Fatalf("repair lease = %+v, want live repair account sidecar", leases[0])
	}
}

func TestDispatchProductWorkerCountIncludesRepairAndGoalBreadcrumbs(t *testing.T) {
	oldRows := dispatchProbeWorkerProcessRows
	t.Cleanup(func() { dispatchProbeWorkerProcessRows = oldRows })

	root := t.TempDir()
	runsDir := filepath.Join(root, dispatchtick.RunsDirName)
	if err := os.MkdirAll(runsDir, 0o755); err != nil {
		t.Fatalf("mkdir runs dir: %v", err)
	}
	repairStem := filepath.Join(runsDir, "repair-1906-20000101-000000")
	if err := os.WriteFile(repairStem+".pid", []byte(fmt.Sprint(os.Getpid())), 0o644); err != nil {
		t.Fatalf("write repair pid: %v", err)
	}
	if err := os.WriteFile(repairStem+".backend", []byte("claude"), 0o644); err != nil {
		t.Fatalf("write repair backend: %v", err)
	}

	if got := dispatchProductWorkerCount(root, "claude"); got != 1 {
		t.Fatalf("claude worker count with repair sidecar = %d, want 1", got)
	}
	if got := dispatchProductWorkerCount(root, "opencode"); got != 0 {
		t.Fatalf("opencode worker count with claude repair sidecar = %d, want 0", got)
	}

	if err := os.Remove(repairStem + ".pid"); err != nil {
		t.Fatalf("remove repair pid: %v", err)
	}
	goalDir := filepath.Join(root, dispatchGoalRunsDirName)
	if err := os.MkdirAll(goalDir, 0o755); err != nil {
		t.Fatalf("mkdir goal runs dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(goalDir, "resolve-tickets-20000101-000000.pid"), []byte(fmt.Sprint(os.Getpid())), 0o644); err != nil {
		t.Fatalf("write goal pid: %v", err)
	}
	dispatchProbeWorkerProcessRows = func() ([]dispatchCodexProcessRow, error) {
		return []dispatchCodexProcessRow{{PID: os.Getpid(), Name: "claude.exe", Cmdline: "claude -p"}}, nil
	}
	if got := dispatchProductWorkerCount(root, "claude"); got != 1 {
		t.Fatalf("claude worker count with goal breadcrumb = %d, want 1", got)
	}
	if got := dispatchProductWorkerCount(root, "opencode"); got != 0 {
		t.Fatalf("opencode worker count with claude goal breadcrumb = %d, want 0", got)
	}
}

func TestDispatchProductWorkerCountRejectsStaleGoalBreadcrumbReusedBySystemProcess(t *testing.T) {
	oldRows := dispatchProbeWorkerProcessRows
	dispatchProbeWorkerProcessRows = func() ([]dispatchCodexProcessRow, error) {
		return []dispatchCodexProcessRow{{PID: os.Getpid(), Name: "svchost.exe", Cmdline: ""}}, nil
	}
	t.Cleanup(func() { dispatchProbeWorkerProcessRows = oldRows })

	root := t.TempDir()
	goalDir := filepath.Join(root, dispatchGoalRunsDirName)
	if err := os.MkdirAll(goalDir, 0o755); err != nil {
		t.Fatalf("mkdir goal runs dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(goalDir, "old-goal-20000101-000000.pid"), []byte(fmt.Sprint(os.Getpid())), 0o644); err != nil {
		t.Fatalf("write stale goal pid: %v", err)
	}
	if got := dispatchProductWorkerCount(root, "claude"); got != 0 {
		t.Fatalf("stale goal breadcrumb reused by system process counted as %d worker(s), want 0", got)
	}
}

func TestDispatchProductWorkerCountIncludesCmdlineWorkersByProduct(t *testing.T) {
	oldRows := dispatchProbeWorkerProcessRows
	dispatchProbeWorkerProcessRows = func() ([]dispatchCodexProcessRow, error) {
		return []dispatchCodexProcessRow{
			{PID: 101, Name: "claude.exe", Cmdline: "claude -p resolve GitHub issue #101"},
			{PID: 102, Name: "opencode.exe", Cmdline: "opencode run dos-dispatch-loop --lane docs"},
			{PID: 103, Name: "powershell.exe", Cmdline: "powershell resolve GitHub issue #103"},
			{PID: 104, Name: "claude.exe", Cmdline: "claude ordinary chat"},
		}, nil
	}
	t.Cleanup(func() { dispatchProbeWorkerProcessRows = oldRows })

	root := t.TempDir()
	if got := dispatchProductWorkerCount(root, "claude"); got != 1 {
		t.Fatalf("claude worker count = %d, want one claude command-line worker", got)
	}
	if got := dispatchProductWorkerCount(root, "opencode"); got != 1 {
		t.Fatalf("opencode worker count = %d, want one opencode command-line worker", got)
	}
}

// TestLiveResolutionLanesDropsDeadBannerNoopWorker is the #1398 witness: a docs lane
// "held" only by an exited opencode banner-no-op worker must report FREE, not busy.
// An exited opencode worker runs as a `node` image, so AFTER it exits a recycled
// `node` pid that lands in the spawn window passes the weak liveness gate
// (dispatchPIDAlive) and would pin `docs` at LANE_BUSY forever behind a dead
// 122-byte no-op. The banner-no-op log (under the 512-byte stub floor, "> build ·
// glm-…") must be dropped so the lane reports FREE and `fak dispatch tick --lane docs`
// returns WOULD_SPAWN rather than LANE_BUSY.
func TestLiveResolutionLanesDropsDeadBannerNoopWorker(t *testing.T) {
	runsDir := t.TempDir()
	stem := filepath.Join(runsDir, "resolve-1398-20260629-101010")
	// header + the documented opencode/glm banner-only no-op, well under the 512-byte
	// stub floor (the real #1398 holders were 122 bytes).
	if err := os.WriteFile(stem+".log",
		[]byte("# fak-spawn 20260629-101010 issue=1398 lane=docs backend=opencode argv0=node\n> build · glm-4.5-air\n"),
		0o644); err != nil {
		t.Fatalf("write banner log: %v", err)
	}
	// a recycled, still-LIVE pid (our own) -- exactly what passes dispatchPIDAlive.
	if err := os.WriteFile(stem+".pid", []byte(fmt.Sprint(os.Getpid())), 0o644); err != nil {
		t.Fatalf("write live pid: %v", err)
	}
	if held := liveResolutionLanes(runsDir); len(held) != 0 {
		t.Fatalf("held lanes = %v, want none (a dead banner no-op holds no lane)", held)
	}
}

// TestLiveResolutionLanesKeepsLiveStreamingWorker is the safety side of #1398: a
// genuinely live worker streams past the 512-byte stub floor within seconds (even
// though its log opens with the same banner), so it never classifies as a no-op and
// its lane stays held -- the banner-no-op reap must not free a lane with real work.
func TestLiveResolutionLanesKeepsLiveStreamingWorker(t *testing.T) {
	runsDir := t.TempDir()
	stem := filepath.Join(runsDir, "resolve-1398-20260629-101011")
	body := "# fak-spawn 20260629-101011 issue=1398 lane=docs backend=opencode argv0=node\n> build · glm-4.5-air\n" +
		strings.Repeat("streaming real work output line\n", 40) // well past the 512-byte floor
	if err := os.WriteFile(stem+".log", []byte(body), 0o644); err != nil {
		t.Fatalf("write streaming log: %v", err)
	}
	if err := os.WriteFile(stem+".pid", []byte(fmt.Sprint(os.Getpid())), 0o644); err != nil {
		t.Fatalf("write live pid: %v", err)
	}
	if held := liveResolutionLanes(runsDir); !held["docs"] {
		t.Fatalf("held lanes = %v, want docs held (a live streaming worker holds its lane)", held)
	}
}

// TestDispatchTickDryRunHoldsGuardedSelfModifyLane is the #1397 witness: a dry-run
// dispatch that lands on a lane rooted in fak's own running source (here the cmd lane,
// tree cmd/**) reports the SELF_MODIFY_HOLD rather than would_spawn -- a guarded worker
// can investigate but never SHIP an edit to cmd/** or internal/**. The guard wrapper and
// account are still resolved (the hold is a pre-route, not a guard/account failure), so
// the operator sees exactly why the doomed worker was not launched.
//
// The lane is named EXPLICITLY (--lane adjudicator): the #1397 fix skips trust-critical
// lanes from the guarded AUTO-pick (so a default tick lands on a shippable lane), but an
// operator who explicitly names a trust-critical lane -- the referee's own trees -- must
// still reach the post-pick SELF_MODIFY hold -- that is exactly the safety-net this test
// pins. (A merely-self-source lane like cmd is NOT held: the worker guard permits it.)
func TestDispatchTickDryRunHoldsGuardedSelfModifyLane(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"adjudicator": {Tree: []string{"internal/adjudicator/**"}, Issues: []int{1338}, Count: 1},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })
	root := t.TempDir()

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--backend", "claude", "--lane", "adjudicator", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (a self-modify hold is a benign scheduler hold) (stderr: %s)", code, errb)
	}

	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["action"] != "self_modify_hold" || got["verdict"] != "SELF_MODIFY_HOLD" || got["ok"] != false {
		t.Fatalf("dispatch tick result = action %v verdict %v ok %v, want self_modify_hold/SELF_MODIFY_HOLD/false", got["action"], got["verdict"], got["ok"])
	}
	if got["lane"] != "adjudicator" || got["self_modify_tree"] != "internal/adjudicator/**" || got["target_issue"] != float64(1338) {
		t.Fatalf("lane/tree/target = %v/%v/%v, want adjudicator/internal/adjudicator/**/1338", got["lane"], got["self_modify_tree"], got["target_issue"])
	}
	if guarded, _ := got["guarded"].(bool); !guarded {
		t.Fatalf("the hold must still resolve the guard wrapper (that is WHY it holds): %#v", got)
	}
	launch := stringAnySlice(got["launch_command"])
	if len(launch) < 6 || launch[1] != "guard" || !containsString(launch, "--audit") || !containsString(launch, "claude") {
		t.Fatalf("launch command is not guarded claude argv: %#v", launch)
	}
}

// TestDispatchTickDryRunHoldsGuardedMisroutedSelfSourceIssue is the second #1397
// witness: an issue that ROUTED to a safe lane (tools, tree tools/**) but whose own text
// targets fak's own running source (cmd/** + internal/**) still reports SELF_MODIFY_HOLD
// rather than would_spawn. This is the exact failure #1338/#1397 name -- a
// `fix(dispatch):` title aliases to the tools lane carrying ZERO extracted paths, so the
// lane tree alone never reveals the self-modify hazard; the issue-text arm catches it.
func TestDispatchTickDryRunHoldsGuardedMisroutedSelfSourceIssue(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	oldRoute := dispatchRouteIssues
	oldFetch := dispatchFetchIssue
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"tools": {Tree: []string{"tools/**", "scripts/**"}, Issues: []int{1397}, Count: 1},
			},
		}, nil
	}
	dispatchFetchIssue = func(root string, issue int) dispatchIssueInfo {
		return dispatchIssueInfo{
			Number: issue,
			Title:  "fix(dispatch): pre-route referee-own-code issues away from self-guarded workers",
			Body:   "the real work lives in `internal/policy/` -- a self-guarded worker must not rewrite its own policy loader.",
			Labels: nil,
		}
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute; dispatchFetchIssue = oldFetch })
	root := t.TempDir()

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--lane", "tools", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (a self-modify hold is a benign scheduler hold) (stderr: %s)", code, errb)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["action"] != "self_modify_hold" || got["verdict"] != "SELF_MODIFY_HOLD" || got["ok"] != false {
		t.Fatalf("mis-routed tools issue = action %v verdict %v ok %v, want self_modify_hold/SELF_MODIFY_HOLD/false", got["action"], got["verdict"], got["ok"])
	}
	if got["lane"] != "tools" || got["self_modify_tree"] != "internal/policy/" || got["target_issue"] != float64(1397) {
		t.Fatalf("lane/tree/target = %v/%v/%v, want tools/internal/policy//1397", got["lane"], got["self_modify_tree"], got["target_issue"])
	}
	if guarded, _ := got["guarded"].(bool); !guarded {
		t.Fatalf("the hold must still resolve the guard wrapper (that is WHY it holds): %#v", got)
	}
}

// TestDispatchTickDryRunPlansGuardedWorkerOnShippableLane pins the OTHER half of #1397:
// the self-modify hold is SELECTIVE. A guarded worker pinned to a non-self-modify lane
// (docs) still plans normally -- would_spawn -- because docs/** is shippable under guard.
func TestDispatchTickDryRunPlansGuardedWorkerOnShippableLane(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	t.Setenv("FAK_FLEET_TARGET_IPH", "")
	t.Setenv(dispatchtick.SetpointConcurrencyEnv, "")
	root := t.TempDir()
	initDispatchGit(t, root)
	if err := os.WriteFile(filepath.Join(root, "dirty.txt"), []byte("peer work in progress\n"), 0o644); err != nil {
		t.Fatalf("write dirty fixture: %v", err)
	}

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--backend", "claude", "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}

	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["action"] != "would_spawn" || got["verdict"] != "WOULD_SPAWN" || got["lane"] != "docs" || got["target_issue"] != float64(12) {
		t.Fatalf("docs lane result = action %v verdict %v lane %v target %v, want would_spawn/docs/12", got["action"], got["verdict"], got["lane"], got["target_issue"])
	}
	if guarded, _ := got["guarded"].(bool); !guarded {
		t.Fatalf("dry-run launch should still be fak guard-fronted on a shippable lane: %#v", got)
	}
	launch := stringAnySlice(got["launch_command"])
	if len(launch) < 6 || launch[1] != "guard" || !containsString(launch, "--audit") || !containsString(launch, "claude") {
		t.Fatalf("launch command is not guarded claude argv: %#v", launch)
	}
	launchLine := strings.Join(launch, " ")
	if strings.Contains(launchLine, root) || strings.Contains(launchLine, "acct-preflight") {
		t.Fatalf("launch command shape leaked workspace/account detail: %#v", launch)
	}
	if !strings.Contains(launchLine, "<workspace>") {
		t.Fatalf("launch command shape did not preserve redacted workspace marker: %#v", launch)
	}
	acct, _ := got["account"].(map[string]any)
	if acct["tag"] != "acct-preflight" {
		t.Fatalf("account = %#v, want acct-preflight", acct)
	}
	bundle := mapAt(got, "startup_bundle")
	if bundle["schema"] != dispatchStartupBundleSchema {
		t.Fatalf("startup bundle schema = %v, want %s", bundle["schema"], dispatchStartupBundleSchema)
	}
	route := mapAt(bundle, "route")
	if route["lane"] != "docs" || route["target_issue"] != float64(12) {
		t.Fatalf("startup route = %#v, want docs/#12", route)
	}
	capFact := mapAt(bundle, "cap")
	if dispatchMapInt(capFact, "cap") != 3 || dispatchMapInt(capFact, "live") != 0 {
		t.Fatalf("startup cap = %#v, want cap=3 live=0", capFact)
	}
	terms := mapAt(capFact, "cap_terms")
	// host_cap is a property of the stubbed host FIXTURE, not of the box running the test:
	// cores bind (64 cores / 2 cores-per-worker = 32, well under the fixture's RAM and thread
	// components), so derive it the way the fold does. A literal 32 would false-fail on any
	// differently-sized machine and would silently rot if the built-in budget moved --
	// the same reason configured_cap is compared against DefaultMaxWorkers rather than 20.
	wantHostCap := dispatchTickFixtureCores / dispatchtick.HostCoresPerWorker
	if dispatchMapInt(terms, "configured_cap") != dispatchtick.DefaultMaxWorkers || dispatchMapInt(terms, "lease_cap") != 3 ||
		dispatchMapInt(terms, "host_cap") != wantHostCap || dispatchMapInt(terms, "seat_cap") < 3 ||
		dispatchMapInt(terms, "effective_cap") != 3 || dispatchMapString(terms, "limiting") != "lease" {
		t.Fatalf("startup cap terms = %#v, want configured=%d lease=3 host=%d seat>=3 effective=3 limiting=lease",
			terms, dispatchtick.DefaultMaxWorkers, wantHostCap)
	}
	preflight := mapAt(got, "preflight")
	if dispatchMapString(mapAt(preflight, "cap_terms"), "limiting") != "lease" {
		t.Fatalf("tick preflight cap terms = %#v, want limiting=lease", preflight)
	}
	seat := mapAt(bundle, "seat")
	if dispatchMapInt(seat, "total") < 3 || dispatchMapInt(seat, "free") <= 0 {
		t.Fatalf("startup seat = %#v, want at least three total seats and positive free seats", seat)
	}
	lease := mapAt(bundle, "lease")
	if dispatchMapString(lease, "id") != "resolve-docs" {
		t.Fatalf("startup lease = %#v, want resolve-docs id", lease)
	}
	if tree := stringAnySlice(lease["tree"]); len(tree) != 1 || tree[0] != "docs/**" {
		t.Fatalf("startup lease tree = %#v, want docs/**", tree)
	}
	dirty := mapAt(bundle, "dirty_tree")
	if dirty["available"] != true || dirty["clean"] != false || dispatchMapInt(dirty, "dirty_total") == 0 {
		t.Fatalf("startup dirty tree = %#v, want available dirty tree fact", dirty)
	}
	broker := mapAt(got, "spawn_broker")
	if broker["allow"] != true || dispatchMapString(broker, "agent_run_id") == "" ||
		!strings.HasPrefix(dispatchMapString(broker, "policy_digest"), "policy-sha256:") {
		t.Fatalf("spawn broker metadata = %#v, want allowed AgentRun/PolicyDigest metadata", broker)
	}
	if b, _ := json.Marshal(broker); strings.Contains(string(b), root) || strings.Contains(string(b), "acct-preflight") {
		t.Fatalf("spawn broker metadata leaked raw workspace/account detail: %s", b)
	}
}

// TestDispatchTickNarrowsTargetClaimToDeclaredPaths pins the single-target claim seam:
// when the chosen target issue declares its OWN file scope (router.Issues[*].Paths) and
// the operator pinned neither --lease-id nor --lease-tree, the tick narrows its whole
// claim to that issue -- a per-issue lease id (resolve-<lane>-<issue>) over the declared
// tree -- instead of claiming the coarse lane tree. This is what lets two issues of one
// lane with DISJOINT declared scopes co-run (regionadmit admits disjoint sub-regions) and
// what stops the pre-acquire tree-collision gate from serializing them. The narrowed
// id+tree must flow to BOTH the top-level lease sidecar and the startup bundle lease (the
// sidecar the live worker's lease acquire + live-scan readback actually consume).
//
// The negative control -- an issue that declared NO scope -- keeps the coarse lane claim
// (resolve-<lane> over the lane tree), byte-identical to before this seam, so an unscoped
// issue never loses its lane-level serialization.
func TestDispatchTickNarrowsTargetClaimToDeclaredPaths(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	oldRoute := dispatchRouteIssues
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })
	// Keep the issue text benign-docs so neither self-modify arm fires on the narrowed
	// docs/alpha.md tree -- we want the plain would_spawn path.
	oldFetch := dispatchFetchIssue
	dispatchFetchIssue = func(root string, issue int) dispatchIssueInfo {
		return dispatchIssueInfo{Number: issue, Title: "docs: clarify alpha page", Body: "edit docs/alpha.md wording", Labels: []string{"docs"}}
	}
	t.Cleanup(func() { dispatchFetchIssue = oldFetch })

	runTick := func(t *testing.T, router dispatchtick.RouterPayload) map[string]any {
		t.Helper()
		dispatchRouteIssues = func(string, io.Writer) (dispatchtick.RouterPayload, error) { return router, nil }
		root := t.TempDir()
		out, errb, code := runDispatchAt("tick", "--workspace", root, "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--json")
		if code != 0 {
			t.Fatalf("exit = %d, want 0 (stderr: %s)\n%s", code, errb, out)
		}
		var got map[string]any
		if err := json.Unmarshal([]byte(out), &got); err != nil {
			t.Fatalf("bad json: %v\n%s", err, out)
		}
		return got
	}

	// Scoped target: declares docs/alpha.md -> per-issue lease over just that file.
	t.Run("scoped_target_narrows", func(t *testing.T) {
		got := runTick(t, dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes:  map[string]dispatchtick.RouterLaneGroup{"docs": {Tree: []string{"docs/**"}, Issues: []int{101}, Count: 1}},
			Issues: []dispatchtick.IssueRoute{{Number: 101, Title: "docs alpha", Lane: "docs", Confidence: "path-confirmed", Paths: []string{"docs/alpha.md"}}},
		})
		if got["action"] != "would_spawn" || got["target_issue"] != float64(101) {
			t.Fatalf("scoped tick = action %v target %v, want would_spawn/101", got["action"], got["target_issue"])
		}
		if got["lease_id"] != "resolve-docs-101" {
			t.Fatalf("scoped lease_id = %v, want resolve-docs-101 (narrowed per-issue id)", got["lease_id"])
		}
		if tree := stringAnySlice(got["lease_tree"]); len(tree) != 1 || tree[0] != "docs/alpha.md" {
			t.Fatalf("scoped lease_tree = %#v, want [docs/alpha.md] (narrowed, not the docs/** lane tree)", tree)
		}
		// The narrowed id+tree must also reach the startup bundle lease -- that sidecar,
		// not the top-level echo, is what the worker's lease acquire + live-scan consume.
		lease := mapAt(mapAt(got, "startup_bundle"), "lease")
		if dispatchMapString(lease, "id") != "resolve-docs-101" {
			t.Fatalf("startup bundle lease id = %v, want resolve-docs-101", lease["id"])
		}
		if tree := stringAnySlice(lease["tree"]); len(tree) != 1 || tree[0] != "docs/alpha.md" {
			t.Fatalf("startup bundle lease tree = %#v, want [docs/alpha.md]", tree)
		}
		// Per-phase tick timing is recorded on every tick (additive observability, folded
		// into the loop ledger); assert the map is present with the always-stamped total.
		if tm := mapAt(got, "timings_ms"); len(tm) == 0 || tm["total"] == nil {
			t.Fatalf("timings_ms = %#v, want a non-empty per-phase map including total", got["timings_ms"])
		}
	})

	// Unscoped target: declares no paths -> coarse lane claim (unchanged pre-seam).
	t.Run("unscoped_target_keeps_lane_claim", func(t *testing.T) {
		got := runTick(t, dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes:  map[string]dispatchtick.RouterLaneGroup{"docs": {Tree: []string{"docs/**"}, Issues: []int{12}, Count: 1}},
			// No router.Issues entry for #12 -> no declared scope -> no narrowing.
		})
		if got["action"] != "would_spawn" || got["target_issue"] != float64(12) {
			t.Fatalf("unscoped tick = action %v target %v, want would_spawn/12", got["action"], got["target_issue"])
		}
		if got["lease_id"] != "resolve-docs" {
			t.Fatalf("unscoped lease_id = %v, want resolve-docs (coarse lane id)", got["lease_id"])
		}
		if tree := stringAnySlice(got["lease_tree"]); len(tree) != 1 || tree[0] != "docs/**" {
			t.Fatalf("unscoped lease_tree = %#v, want [docs/**] (coarse lane tree)", tree)
		}
	})
}

func TestDispatchTickLiveBrokerDenyDoesNotSpawnWorker(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	root := t.TempDir()

	oldBroker := launchSpawnBroker
	oldSpawner := dispatchIssueWorkerSpawner
	var brokerCalls int
	spawned := false
	launchSpawnBroker = func(a launchBrokerAttempt) launchBrokerGrant {
		brokerCalls++
		if a.Surface != "dispatch_tick" || a.Metadata.AgentRunID == "" || a.Metadata.PolicyDigest == "" {
			t.Fatalf("broker attempt = %+v, want dispatch_tick with AgentRun/PolicyDigest metadata", a)
		}
		return denyLaunchBrokerGrant(a, "unit-test-deny")
	}
	dispatchIssueWorkerSpawner = func(command []string, env map[string]string, cwd, runsDir string, issue int, lane, backend, leaseID string, tree []string, account dispatchtick.Account, membership *dispatchtick.Membership, baseSHA, stdinPayload string, probeS float64) (dispatchSpawnResult, error) {
		spawned = true
		return dispatchSpawnResult{PID: 999, Issue: issue, Lane: lane, Backend: backend}, nil
	}
	t.Cleanup(func() {
		launchSpawnBroker = oldBroker
		dispatchIssueWorkerSpawner = oldSpawner
	})

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--live", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 for broker denial scheduler hold (stderr: %s)\n%s", code, errb, out)
	}
	if spawned {
		t.Fatal("dispatch worker spawner was called after broker denial")
	}
	if brokerCalls == 0 {
		t.Fatal("spawn broker was not consulted")
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["action"] != "broker_denied" || got["verdict"] != "SPAWN_BROKER_DENIED" || got["ok"] != false {
		t.Fatalf("dispatch broker denial = action %v verdict %v ok %v", got["action"], got["verdict"], got["ok"])
	}
	broker := mapAt(got, "spawn_broker")
	if broker["allow"] != false || dispatchMapString(broker, "reason") != "unit-test-deny" {
		t.Fatalf("spawn broker payload = %#v, want denied unit-test reason", broker)
	}
}

func TestDispatchCodexLoopGateRefusesCurrentDirectThread(t *testing.T) {
	home, threadID := codexLauncherCurrentThreadFixture(t)
	t.Setenv("CODEX_THREAD_ID", threadID)
	gate, refused, err := dispatchCodexLoopGateForTick(dispatchTickOptions{
		Live:          true,
		Backend:       "codex",
		CodexLoopGate: "loop",
	}, dispatchtick.Account{Dir: home})
	if err != nil {
		t.Fatalf("dispatchCodexLoopGateForTick: %v", err)
	}
	if !refused {
		t.Fatalf("current direct thread was not refused: %#v", gate)
	}
	if dispatchMapString(gate, "source") != "current_thread" ||
		dispatchMapString(gate, "fail_on") != "unguarded" ||
		dispatchMapString(gate, "threshold") != "loop" ||
		dispatchMapString(gate, "verdict") != "OK" ||
		dispatchMapString(gate, "reason") != "codex_session_bypassed_fak_guard" ||
		dispatchMapString(gate, "session_id") != threadID ||
		dispatchMapString(gate, "model_provider") != "openai" {
		t.Fatalf("current-thread gate payload = %#v", gate)
	}
}

// installDispatchManagedFixture supplies only the preparation dependency of a
// spawn-policy test. The real admission fold still runs, and the spawner remains fake.
func installDispatchManagedFixture(t *testing.T, root string) func(map[string]any) {
	t.Helper()
	// Exercise the default, independent of an operator's explicit compatibility mode.
	t.Setenv("FLEET_WORKER_WORKTREE", "")
	if err := os.Unsetenv("FLEET_WORKER_WORKTREE"); err != nil {
		t.Fatal(err)
	}
	// An operator's shared Go cache would redirect the worker GOCACHE out of the worktree.
	t.Setenv(workerworktree.SharedGoCacheEnv, "")
	roles := "[branch_roles]\ndevelopment_branch = \"dev\"\nrelease_branch = \"main\"\nrelease_source = \"dev\"\npublic_front_door = \"main\"\n"
	if err := os.WriteFile(filepath.Join(root, "dos.toml"), []byte(roles), 0o644); err != nil {
		t.Fatal(err)
	}
	workerDir := filepath.Join(root, "prepared-worker")
	if err := os.MkdirAll(workerDir, 0o755); err != nil {
		t.Fatal(err)
	}
	const preparedBase = "1234567890123456789012345678901234567890"
	calls := 0
	oldPrepare := prepareManagedWorkerWorktreeFunc
	prepareManagedWorkerWorktreeFunc = func(gotRoot, lane, key, baseSHA, wtRoot string, git workerworktree.GitRunner) workerworktree.Result {
		calls++
		// The worktree root argument carries the acquired lane lease id (#11398
		// managed-worktree canary): "resolve-docs" when a lease was acquired, "" when
		// the test runs without one. Both are the intended inputs.
		if gotRoot != root || lane != "docs" || key != "12" || baseSHA != "" || (wtRoot != "" && wtRoot != "resolve-docs") || git != nil {
			t.Fatalf("prepare inputs = root %q lane %q key %q base %q worktree root %q custom git %t", gotRoot, lane, key, baseSHA, wtRoot, git != nil)
		}
		// Successful preparation includes an owner stamp; exercise the real handoff.
		ownerPath := workerworktree.OwnerStampPath(workerDir)
		if err := os.MkdirAll(filepath.Dir(ownerPath), 0o755); err != nil {
			t.Fatal(err)
		}
		stamp := `{"schema":"fak-worker-worktree-owner/1","pid":101,"lease_id":"resolve-docs","created_at":"2026-09-12T00:00:00Z"}`
		if err := os.WriteFile(ownerPath, []byte(stamp), 0o600); err != nil {
			t.Fatal(err)
		}
		return workerworktree.Result{OK: true, Path: workerDir, BaseSHA: preparedBase}
	}
	t.Cleanup(func() { prepareManagedWorkerWorktreeFunc = oldPrepare })
	return func(receipt map[string]any) {
		t.Helper()
		if calls != 1 || receipt["worker_worktree"] != workerDir || receipt["worker_worktree_base_sha"] != preparedBase {
			t.Fatalf("preparation receipt: calls=%d path=%v base=%v", calls, receipt["worker_worktree"], receipt["worker_worktree_base_sha"])
		}
		if receipt["worker_worktree_mode"] != worktreeModeManagedDefault || receipt["worker_worktree_unsafe_shared"] == true {
			t.Fatalf("managed admission changed: mode=%v unsafe=%v", receipt["worker_worktree_mode"], receipt["worker_worktree_unsafe_shared"])
		}
		if pid := receipt["worker_owner_pid"]; pid == nil || pid != mapAt(receipt, "spawned")["pid"] {
			t.Fatalf("owner handoff pid = %v, want fake spawned pid %v", pid, mapAt(receipt, "spawned")["pid"])
		}
		if receipt["branch_role_error"] != nil || receipt["development_branch"] != "dev" {
			t.Fatalf("branch-role fixture: branch=%v error=%v", receipt["development_branch"], receipt["branch_role_error"])
		}
	}
}

func assertDispatchManagedFixtureSpawn(t *testing.T, root, cwd string, env map[string]string) {
	t.Helper()
	workerDir := filepath.Join(root, "prepared-worker")
	if cwd != workerDir {
		t.Fatalf("spawn cwd = %q, want prepared worker %q", cwd, workerDir)
	}
	for key, want := range map[string]string{
		"DISPATCH_WORKSPACE":          workerDir,
		workerworktree.WorktreeDirEnv: workerDir,
		"GOCACHE":                     filepath.Join(workerDir, ".gocache"),
		"GOTMPDIR":                    filepath.Join(workerDir, ".gotmp"),
	} {
		if env[key] != want {
			t.Errorf("spawn env %s = %q, want %q", key, env[key], want)
		}
	}
}

func TestDispatchTickLiveFailsNonzeroEarlyExitAndPinsClaudeAccountEnv(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	root := t.TempDir()
	assertPrepared := installDispatchManagedFixture(t, root)
	t.Setenv("CLAUDE_CODE_OAUTH_TOKEN", "ambient-token-must-not-leak")

	oldBroker := launchSpawnBroker
	oldSpawner := dispatchIssueWorkerSpawner
	var capturedEnv map[string]string
	var capturedAccount dispatchtick.Account
	launchSpawnBroker = func(a launchBrokerAttempt) launchBrokerGrant {
		return allowLaunchBrokerGrant(a, "unit-test-allow")
	}
	dispatchIssueWorkerSpawner = func(command []string, env map[string]string, cwd, runsDir string, issue int, lane, backend, leaseID string, tree []string, account dispatchtick.Account, membership *dispatchtick.Membership, baseSHA, stdinPayload string, probeS float64) (dispatchSpawnResult, error) {
		assertDispatchManagedFixtureSpawn(t, root, cwd, env)
		capturedEnv = copyStringMap(env)
		capturedAccount = account
		if account.Tag != "acct-preflight" {
			t.Fatalf("spawn account = %+v, want acct-preflight", account)
		}
		logPath := filepath.Join(runsDir, "resolve-12-20000101-000000.log")
		if err := os.MkdirAll(filepath.Dir(logPath), 0o755); err != nil {
			t.Fatalf("mkdir runs dir: %v", err)
		}
		// A genuine login wall — a NON-switchable early-exit, so this stays a
		// SPAWN_FAILED test (a usage_cap class would instead trigger Layer-2 re-dispatch).
		body := []byte("# fak-spawn\nNot logged in. Please run /login\n")
		if err := os.WriteFile(logPath, body, 0o644); err != nil {
			t.Fatalf("write early-exit log: %v", err)
		}
		return dispatchSpawnResult{
			PID:     4242,
			Log:     logPath,
			Issue:   issue,
			Lane:    lane,
			Backend: backend,
			LeaseID: leaseID,
			Tree:    tree,
			Account: dispatchtick.AccountSidecar(account),
			EarlyExit: map[string]any{
				"checked":    true,
				"alive":      false,
				"wait_s":     probeS,
				"silent":     false,
				"returncode": 1,
				"log_bytes":  int64(len(body)),
				"class":      dispatchtick.NoCommitAuthWall,
				"summary":    dispatchEarlyExitSummary(dispatchtick.NoCommitAuthWall),
			},
		}, nil
	}
	t.Cleanup(func() {
		launchSpawnBroker = oldBroker
		dispatchIssueWorkerSpawner = oldSpawner
	})

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--backend", "claude", "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--live", "--json")
	if code != 1 {
		t.Fatalf("exit = %d, want nonzero early-exit refusal (stderr: %s)\n%s", code, errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	assertPrepared(got)
	if got["action"] != "spawn_failed" || got["verdict"] != "SPAWN_FAILED" || got["ok"] != false {
		t.Fatalf("early-exit result = action %v verdict %v ok %v", got["action"], got["verdict"], got["ok"])
	}
	reason := dispatchMapString(got, "reason")
	if !strings.Contains(reason, "exited within 5.0s with code 1") || !strings.Contains(reason, "login/auth wall") {
		t.Fatalf("reason = %q, want timed code-1 login/auth classification", reason)
	}
	if capturedEnv["CLAUDE_CONFIG_DIR"] != capturedAccount.Dir {
		t.Fatalf("CLAUDE_CONFIG_DIR = %q, want selected account dir %q", capturedEnv["CLAUDE_CONFIG_DIR"], capturedAccount.Dir)
	}
	if _, ok := capturedEnv["CLAUDE_CODE_OAUTH_TOKEN"]; ok {
		t.Fatalf("ambient CLAUDE_CODE_OAUTH_TOKEN leaked into worker env: %#v", capturedEnv)
	}
	if acct := mapAt(got, "account"); dispatchMapString(acct, "tag") != capturedAccount.Tag || dispatchMapString(acct, "dir") != capturedAccount.Dir {
		t.Fatalf("payload account = %#v, want selected account %+v", acct, capturedAccount)
	}
	spawned := mapAt(got, "spawned")
	if early := mapAt(spawned, "early_exit"); dispatchMapString(early, "class") != dispatchtick.NoCommitAuthWall {
		t.Fatalf("spawned early_exit = %#v, want auth_wall class", early)
	}
	startupPath := dispatchMapString(spawned, "startup_bundle")
	if startupPath == "" {
		t.Fatalf("spawned payload missing startup bundle path: %#v", spawned)
	}
	var sidecar map[string]any
	raw, err := os.ReadFile(startupPath)
	if err != nil {
		t.Fatalf("read startup sidecar %s: %v", startupPath, err)
	}
	if err := json.Unmarshal(raw, &sidecar); err != nil {
		t.Fatalf("bad startup sidecar json: %v\n%s", err, raw)
	}
	if acct := mapAt(sidecar, "account"); dispatchMapString(acct, "tag") != capturedAccount.Tag || dispatchMapString(acct, "dir") != capturedAccount.Dir {
		t.Fatalf("startup account = %#v, want selected account %+v", acct, capturedAccount)
	}
}

// stageDispatchAmbientCodexLogin makes a `--backend codex` tick hermetic. The codex
// preflight admits against the ambient Codex login (CODEX_HOME, else ~/.codex) and the
// host process table, not the stubbed claude roster, so without this the verdict is a
// property of the machine: a dev box with `codex login` done passes, a clean CI/WSL
// host refuses REFUSE_NO_ACCOUNT before the spawn path under test is ever reached.
func stageDispatchAmbientCodexLogin(t *testing.T) {
	t.Helper()
	codexHome := t.TempDir()
	if err := os.WriteFile(filepath.Join(codexHome, "auth.json"), []byte(`{"ok":true}`), 0o600); err != nil {
		t.Fatalf("write codex auth fixture: %v", err)
	}
	t.Setenv("CODEX_HOME", codexHome)
	t.Setenv("FAK_CODEX_OAUTH_SESSIONS", "10")
	oldCodex, oldWorkers := dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows
	noRows := func() ([]dispatchCodexProcessRow, error) { return nil, nil }
	dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows = noRows, noRows
	t.Cleanup(func() {
		dispatchProbeCodexProcessRows, dispatchProbeWorkerProcessRows = oldCodex, oldWorkers
	})
}

// TestDispatchTickRefusesSpawnedWhenPromptFuelMissingLate pins #11491 outcome B: a
// guarded codex worker that refuses on PROMPT_FUEL_MISSING AFTER the 5s spawn probe
// window has closed (early_exit.alive=true) must NOT be reported as durable launch
// success. The receipt must be SPAWN_FAILED with the fuel token named.
func TestDispatchTickRefusesSpawnedWhenPromptFuelMissingLate(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	stageDispatchAmbientCodexLogin(t)
	root := t.TempDir()
	// Isolate the fixture workspace from this checkout's git ancestry: on a shared
	// worktree t.TempDir() lands under the repo, letting `git rev-parse HEAD` ascend
	// to the real trunk and feed a non-empty base SHA the managed fixture does not
	// expect. A ceiling at the fixture's parent restores CI's /tmp isolation.
	t.Setenv("GIT_CEILING_DIRECTORIES", filepath.Dir(root))
	assertPrepared := installDispatchManagedFixture(t, root)

	oldBroker := launchSpawnBroker
	oldSpawner := dispatchIssueWorkerSpawner
	launchSpawnBroker = func(a launchBrokerAttempt) launchBrokerGrant {
		return allowLaunchBrokerGrant(a, "unit-test-allow")
	}
	// The probe saw the process ALIVE at 5s (the lie), but the durable log already
	// carries the guard's late refusal. The receipt must re-read the log and refuse.
	dispatchIssueWorkerSpawner = func(command []string, env map[string]string, cwd, runsDir string, issue int, lane, backend, leaseID string, tree []string, account dispatchtick.Account, membership *dispatchtick.Membership, baseSHA, stdinPayload string, probeS float64) (dispatchSpawnResult, error) {
		logPath := filepath.Join(runsDir, "resolve-11491-000000.log")
		if err := os.MkdirAll(filepath.Dir(logPath), 0o755); err != nil {
			t.Fatalf("mkdir runs dir: %v", err)
		}
		body := []byte("# fak-spawn\nfak guard: could not run \"codex\": PROMPT_FUEL_MISSING: guarded codex received empty prompt fuel\n")
		if err := os.WriteFile(logPath, body, 0o644); err != nil {
			t.Fatalf("write fuel-refusal log: %v", err)
		}
		return dispatchSpawnResult{
			PID:     5150,
			Log:     logPath,
			Issue:   issue,
			Lane:    lane,
			Backend: backend,
			LeaseID: leaseID,
			Tree:    tree,
			Account: dispatchtick.AccountSidecar(account),
			// alive=true models the probe returning before the guard died.
			EarlyExit: map[string]any{"checked": true, "alive": true, "wait_s": probeS},
		}, nil
	}
	t.Cleanup(func() {
		launchSpawnBroker = oldBroker
		dispatchIssueWorkerSpawner = oldSpawner
	})

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--backend", "codex", "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--live", "--json")
	if code == 0 {
		t.Fatalf("exit = 0, want nonzero prompt-fuel refusal (stderr: %s)\n%s", errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	assertPrepared(got)
	if got["action"] == "spawned" || got["verdict"] == "SPAWNED" {
		t.Fatalf("late prompt-fuel refusal reported durable launch success: action %v verdict %v", got["action"], got["verdict"])
	}
	if got["action"] != "spawn_failed" || got["verdict"] != "SPAWN_FAILED" || got["ok"] != false {
		t.Fatalf("prompt-fuel result = action %v verdict %v ok %v", got["action"], got["verdict"], got["ok"])
	}
	if reason := dispatchMapString(got, "reason"); !strings.Contains(reason, promptFuelMissingReason) {
		t.Fatalf("reason = %q, want it to name %s", reason, promptFuelMissingReason)
	}
	if klass := dispatchMapString(got, "spawn_prompt_fuel"); klass != dispatchtick.NoCommitPromptFuel {
		t.Fatalf("spawn_prompt_fuel = %q, want %q", klass, dispatchtick.NoCommitPromptFuel)
	}
}

// TestDispatchTickDoesNotMisfireOnWorkerEditingFuelToken pins the #11491
// self-classification guard: a HEALTHY codex worker whose assigned task is to fix
// prompt-fuel transport prints the bare token from source/grep/commit text in its log
// tail. That must NOT be graded as a guard refusal, or dispatch would refuse the very
// worker fixing the bug.
func TestDispatchTickDoesNotMisfireOnWorkerEditingFuelToken(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	stageDispatchAmbientCodexLogin(t)
	root := t.TempDir()
	t.Setenv("GIT_CEILING_DIRECTORIES", filepath.Dir(root))
	assertPrepared := installDispatchManagedFixture(t, root)

	oldBroker := launchSpawnBroker
	oldSpawner := dispatchIssueWorkerSpawner
	launchSpawnBroker = func(a launchBrokerAttempt) launchBrokerGrant {
		return allowLaunchBrokerGrant(a, "unit-test-allow")
	}
	dispatchIssueWorkerSpawner = func(command []string, env map[string]string, cwd, runsDir string, issue int, lane, backend, leaseID string, tree []string, account dispatchtick.Account, membership *dispatchtick.Membership, baseSHA, stdinPayload string, probeS float64) (dispatchSpawnResult, error) {
		logPath := filepath.Join(runsDir, "resolve-11491-healthy.log")
		if err := os.MkdirAll(filepath.Dir(logPath), 0o755); err != nil {
			t.Fatalf("mkdir runs dir: %v", err)
		}
		// A healthy worker editing the fuel-transport source: the bare token appears,
		// but there is no guard `could not run` refusal frame.
		body := []byte("# fak-spawn\ncmd/fak/guard_prompt_transport.go:19: promptFuelMissingReason = \"PROMPT_FUEL_MISSING\"\ncommitted fix(dispatch): handle PROMPT_FUEL_MISSING on relaunch\n")
		if err := os.WriteFile(logPath, body, 0o644); err != nil {
			t.Fatalf("write healthy log: %v", err)
		}
		return dispatchSpawnResult{
			PID:       6161,
			Log:       logPath,
			Issue:     issue,
			Lane:      lane,
			Backend:   backend,
			LeaseID:   leaseID,
			Tree:      tree,
			Account:   dispatchtick.AccountSidecar(account),
			EarlyExit: map[string]any{"checked": true, "alive": true, "wait_s": probeS},
		}, nil
	}
	t.Cleanup(func() {
		launchSpawnBroker = oldBroker
		dispatchIssueWorkerSpawner = oldSpawner
	})

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--backend", "codex", "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--live", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 for a healthy token-editing worker (stderr: %s)\n%s", code, errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	assertPrepared(got)
	if got["action"] != "spawned" || got["verdict"] != "SPAWNED" || got["ok"] != true {
		t.Fatalf("healthy token-editing worker = action %v verdict %v ok %v, want SPAWNED", got["action"], got["verdict"], got["ok"])
	}
	if _, misfired := got["spawn_prompt_fuel"]; misfired {
		t.Fatalf("healthy worker misfired as prompt-fuel refusal: %#v", got["spawn_prompt_fuel"])
	}
}

func TestLaunchBrokerMetadataRedactsRawSecrets(t *testing.T) {
	attempt := newLaunchBrokerAttempt("accounts_launch", "claude",
		[]string{"claude", "--api-key", "sk-raw-argv", "--base-url=https://oauth-token@example.test/v1?api_key=sk-query"},
		map[string]string{
			"ANTHROPIC_API_KEY": "sk-env-secret",
			"BEARER_TOKEN":      "bearer-secret",
			"PATH":              "set",
		},
		`C:\Users\example\.claude-secret`,
	)
	grant := allowLaunchBrokerGrant(attempt, "allowed")
	blob, err := json.Marshal(launchBrokerGrantMap(grant))
	if err != nil {
		t.Fatal(err)
	}
	text := string(blob)
	for _, leak := range []string{"sk-raw-argv", "oauth-token", "sk-query", "sk-env-secret", "bearer-secret", `.claude-secret`} {
		if strings.Contains(text, leak) {
			t.Fatalf("broker metadata leaked %q: %s", leak, text)
		}
	}
	joinedArgv := strings.Join(grant.SanitizedArgv, " ")
	for _, leak := range []string{"sk-raw-argv", "oauth-token", "sk-query"} {
		if strings.Contains(joinedArgv, leak) {
			t.Fatalf("sanitized argv leaked %q: %#v", leak, grant.SanitizedArgv)
		}
	}
}

func TestDispatchTickDryRunShowsStaleBaseWarningAndFreshAfterRefresh(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	root := t.TempDir()
	initDispatchGit(t, root)
	if err := os.MkdirAll(filepath.Join(root, "docs"), 0o755); err != nil {
		t.Fatalf("mkdir docs: %v", err)
	}
	if err := os.WriteFile(filepath.Join(root, "docs", "shared.md"), []byte("base\n"), 0o644); err != nil {
		t.Fatalf("write base docs file: %v", err)
	}
	runDispatchGit(t, root, "add", "docs/shared.md")
	commitDispatchGit(t, root, "base")
	runDispatchGit(t, root, "update-ref", "refs/remotes/origin/main", "HEAD")

	if err := os.WriteFile(filepath.Join(root, "docs", "shared.md"), []byte("origin change\n"), 0o644); err != nil {
		t.Fatalf("write upstream docs file: %v", err)
	}
	runDispatchGit(t, root, "add", "docs/shared.md")
	commitDispatchGit(t, root, "origin change")
	runDispatchGit(t, root, "update-ref", "refs/remotes/origin/main", "HEAD")
	runDispatchGit(t, root, "update-ref", "refs/heads/main", "HEAD~1")

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("stale-base dry run exit = %d, want 0 (stderr: %s)\n%s", code, errb, out)
	}
	var staleGot map[string]any
	if err := json.Unmarshal([]byte(out), &staleGot); err != nil {
		t.Fatalf("bad stale json: %v\n%s", err, out)
	}
	if staleGot["action"] != "would_spawn" || staleGot["verdict"] != "WOULD_SPAWN" {
		t.Fatalf("stale-base tick = action %v verdict %v, want dispatchable WOULD_SPAWN", staleGot["action"], staleGot["verdict"])
	}
	stale := mapAt(staleGot, "stale_base")
	if stale["available"] != true || stale["stale"] != true || dispatchMapInt(stale, "changed_count") != 1 {
		t.Fatalf("stale_base = %#v, want available stale changed_count=1", stale)
	}
	if !strings.Contains(dispatchMapString(staleGot, "worker_preflight_warning"), "stale base") {
		t.Fatalf("worker preflight warning missing stale-base text: %#v", staleGot)
	}
	bundleStale := mapAt(mapAt(staleGot, "startup_bundle"), "stale_base")
	if bundleStale["stale"] != true {
		t.Fatalf("startup bundle stale_base = %#v, want stale=true", bundleStale)
	}

	runDispatchGit(t, root, "update-ref", "refs/heads/main", "refs/remotes/origin/main")
	out, errb, code = runDispatchAt("tick", "--workspace", root, "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("fresh dry run exit = %d, want 0 (stderr: %s)\n%s", code, errb, out)
	}
	var freshGot map[string]any
	if err := json.Unmarshal([]byte(out), &freshGot); err != nil {
		t.Fatalf("bad fresh json: %v\n%s", err, out)
	}
	fresh := mapAt(freshGot, "stale_base")
	if fresh["available"] != true || fresh["stale"] != false || dispatchMapInt(fresh, "changed_count") != 0 {
		t.Fatalf("fresh stale_base = %#v, want available stale=false changed_count=0", fresh)
	}
	if dispatchMapString(freshGot, "worker_preflight_warning") != "" {
		t.Fatalf("fresh run should not carry stale-base warning: %#v", freshGot)
	}
}

// dispatchWriteResolveWorker writes a resolver worker's .log + .pid sidecars into a
// workspace's .dispatch-runs dir so an end-to-end `fak dispatch tick` sees it exactly as a
// live host would. The pid is the test process's own (alive) -- the recycled-pid case the
// #1398 reap must survive: an exited opencode worker runs as a `node` image, so its pid can
// be reused by another live process and pass the weak liveness gate.
func dispatchWriteResolveWorker(t *testing.T, root, stem, header, body string) {
	t.Helper()
	runsDir := filepath.Join(root, dispatchtick.RunsDirName)
	if err := os.MkdirAll(runsDir, 0o755); err != nil {
		t.Fatalf("mkdir runs dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(runsDir, stem+".log"), []byte(header+body), 0o644); err != nil {
		t.Fatalf("write worker log: %v", err)
	}
	if err := os.WriteFile(filepath.Join(runsDir, stem+".pid"), []byte(fmt.Sprint(os.Getpid())), 0o644); err != nil {
		t.Fatalf("write worker pid: %v", err)
	}
}

func TestDispatchTickRendersCooldownStatusForCoolingAndReadyIssues(t *testing.T) {
	root := t.TempDir()
	runsDir := filepath.Join(root, dispatchtick.RunsDirName)
	if err := os.MkdirAll(runsDir, 0o755); err != nil {
		t.Fatalf("mkdir runs dir: %v", err)
	}
	now := time.Unix(1700000000, 0).UTC()
	writeAttempt := func(issue int, stamp string, mod time.Time) {
		t.Helper()
		path := filepath.Join(runsDir, fmt.Sprintf("resolve-%d-%s.log", issue, stamp))
		if err := os.WriteFile(path, []byte("# fak-spawn\n"), 0o644); err != nil {
			t.Fatalf("write attempt log: %v", err)
		}
		if err := os.Chtimes(path, mod, mod); err != nil {
			t.Fatalf("chtime attempt log: %v", err)
		}
	}
	writeAttempt(1775, "20260701-010000", now.Add(-30*time.Minute))
	writeAttempt(1776, "20260701-000000", now.Add(-3*time.Hour))

	rows := cooldownIssueRowsAt(runsDir, 120, now)
	if len(rows) != 2 || !rows[0].Cooling || rows[1].Cooling {
		t.Fatalf("cooldown rows = %+v, want first cooling and second ready", rows)
	}
	cooled := recentlyAttemptedIssuesAt(runsDir, 120, now)
	if !cooled[1775] || cooled[1776] {
		t.Fatalf("recently attempted = %#v, want only #1775 cooling", cooled)
	}
	status := make([]map[string]any, 0, len(rows))
	for _, row := range rows {
		status = append(status, row.Map())
	}
	out := renderDispatchTick(map[string]any{
		"verdict":         "WOULD_SPAWN",
		"ok":              true,
		"backend":         "claude",
		"live":            false,
		"preflight":       map[string]any{"verdict": "SPAWN_OK", "live": 0, "cap": 4},
		"account":         map[string]any{"tag": "acct", "tier": 1, "model": "claude"},
		"lane":            "docs",
		"target_issue":    1777,
		"issue_title":     "cooldown render",
		"reason":          "safe to spawn",
		"cooldown_status": status,
	})
	for _, want := range []string{
		"cooldowns : issue age_s remaining_s next_eligible_utc state",
		"#1775 1800 5400 2023-11-14T23:43:20Z cooling",
		"#1776 10800 0 2023-11-14T21:13:20Z ready",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("rendered cooldown status missing %q:\n%s", want, out)
		}
	}
}

// TestDispatchTickDocsLaneHeldOnlyByDeadNoopReturnsWouldSpawn is the #1398 END-TO-END
// witness: the full `fak dispatch tick --lane docs` verb -- not just the liveResolutionLanes
// helper -- must return WOULD_SPAWN, NOT LANE_BUSY, when the docs lane is "held" only by an
// exited opencode banner-no-op worker whose recycled `node` pid still passes the weak
// liveness gate. This is the exact repro in the issue ("docs stayed LANE_BUSY behind dead
// 122-byte no-ops while real docs work could not dispatch"): the helper-level test
// (TestLiveResolutionLanesDropsDeadBannerNoopWorker) proves the reap drops the lane, this
// pins that the reap actually clears the LANE_BUSY gate through the real dispatch verb.
func TestDispatchTickDocsLaneHeldOnlyByDeadNoopReturnsWouldSpawn(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	root := t.TempDir()
	// header carries lane=docs (what laneFromSpawnHeader keys on); the body is the
	// documented opencode/glm banner-only no-op, well under the 512-byte stub floor (the
	// real #1398 holders were 122 bytes). Numbered 1398 (not the docs issue 12) so the
	// no-op is a lane holder, not the lane's pickable work.
	dispatchWriteResolveWorker(t, root, "resolve-1398-20260629-101010",
		"# fak-spawn 20260629-101010 issue=1398 lane=docs backend=opencode argv0=node\n",
		"> build · glm-4.5-air\n")

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (a dead no-op holder must not wedge the lane) (stderr: %s)\n%s", code, errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["verdict"] != "WOULD_SPAWN" || got["action"] != "would_spawn" || got["lane"] != "docs" || got["target_issue"] != float64(12) {
		t.Fatalf("dead-no-op docs tick = verdict %v action %v lane %v target %v, want WOULD_SPAWN/would_spawn/docs/12 (not LANE_BUSY)", got["verdict"], got["action"], got["lane"], got["target_issue"])
	}
	if held := stringAnySlice(got["held_lanes"]); len(held) != 0 {
		t.Fatalf("held_lanes = %v, want none (a dead banner no-op holds no lane)", held)
	}
}

// TestDispatchTickDocsLaneHeldByLiveStreamingWorkerStaysLaneBusy is the selectivity side of
// the #1398 end-to-end witness: the reap must NOT free a lane that carries real work. A
// genuinely live worker streams past the 512-byte stub floor (even though its log opens with
// the same banner), so the full `fak dispatch tick --lane docs` still returns LANE_BUSY --
// proving the WOULD_SPAWN above comes from the no-op reap, not from the lane never being held.
func TestDispatchTickDocsLaneHeldByLiveStreamingWorkerStaysLaneBusy(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	root := t.TempDir()
	dispatchWriteResolveWorker(t, root, "resolve-1398-20260629-101011",
		"# fak-spawn 20260629-101011 issue=1398 lane=docs backend=opencode argv0=node\n",
		"> build · glm-4.5-air\n"+strings.Repeat("streaming real work output line\n", 40))

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (lane busy is a benign scheduler hold) (stderr: %s)\n%s", code, errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["verdict"] != "LANE_BUSY" || got["action"] != "lane_busy" {
		t.Fatalf("live-streaming docs tick = verdict %v action %v, want LANE_BUSY/lane_busy (a live worker holds the lane)", got["verdict"], got["action"])
	}
	if held := stringAnySlice(got["held_lanes"]); len(held) != 1 || held[0] != "docs" {
		t.Fatalf("held_lanes = %v, want [docs] (a live streaming worker holds its lane)", held)
	}
}

// TestDispatchTickRefusesSameFileLiveWorkerCollision is the #1763 witness: the tick must
// compare the candidate issue's file scope with already-live resolver workers before spawn.
// A generic lane-busy answer is not enough for the fleet scheduler; it needs the named
// COLLISION_RISK reason and the overlapping live worker evidence so the second candidate is
// left unspawned for the right reason.
func TestDispatchTickRefusesSameFileLiveWorkerCollision(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"docs": {Tree: []string{"docs/shared.md"}, Issues: []int{1763}, Count: 1},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })
	root := t.TempDir()
	runsDir := filepath.Join(root, dispatchtick.RunsDirName)
	stem := "resolve-1762-20260701-101011"
	dispatchWriteResolveWorker(t, root, stem,
		"# fak-spawn 20260701-101011 issue=1762 lane=docs backend=claude argv0=claude\n",
		strings.Repeat("streaming real work output line\n", 40))
	writeDispatchJSONFixture(t, filepath.Join(runsDir, stem+dispatchLeaseTreeSidecarSuffix), []string{"docs/shared.md"})

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (same-file collision is a benign scheduler hold) (stderr: %s)\n%s", code, errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["verdict"] != dispatchorder.ReasonCollisionRisk || got["action"] != "collision_risk" || got["ok"] != false {
		t.Fatalf("collision tick = verdict %v action %v ok %v, want COLLISION_RISK/collision_risk/false", got["verdict"], got["action"], got["ok"])
	}
	if got["target_issue"] != float64(1763) || got["lane"] != "docs" {
		t.Fatalf("target/lane = %v/%v, want 1763/docs", got["target_issue"], got["lane"])
	}
	collision := mapAt(got, "live_collision")
	if dispatchMapInt(collision, "issue") != 1762 || dispatchMapString(collision, "lane") != "docs" {
		t.Fatalf("live_collision = %#v, want issue 1762 on docs", collision)
	}
	if tree := stringAnySlice(collision["tree"]); len(tree) != 1 || tree[0] != "docs/shared.md" {
		t.Fatalf("live_collision.tree = %v, want [docs/shared.md]", tree)
	}
}

// TestDispatchTickRefusesInFlightDuplicateIssue is the #1766 witness: when the
// selected issue already has a live resolver worker, the tick must refuse the duplicate
// issue by name with worker/lease evidence instead of falling through to generic
// LANE_BUSY or NO_ISSUE.
func TestDispatchTickRefusesInFlightDuplicateIssue(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"docs": {Tree: []string{"docs/**"}, Issues: []int{1766}, Count: 1},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })
	root := t.TempDir()
	runsDir := filepath.Join(root, dispatchtick.RunsDirName)
	stem := "resolve-1766-20260701-111111"
	dispatchWriteResolveWorker(t, root, stem,
		"# fak-spawn 20260701-111111 issue=1766 lane=docs backend=claude argv0=claude\n",
		strings.Repeat("streaming real work output line\n", 40))
	if err := os.WriteFile(filepath.Join(runsDir, stem+dispatchLeaseIDSidecarSuffix), []byte("resolve-docs"), 0o644); err != nil {
		t.Fatalf("write lease-id sidecar: %v", err)
	}

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--lane", "docs", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (in-flight duplicate is a benign scheduler hold) (stderr: %s)\n%s", code, errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["verdict"] != "IN_FLIGHT_DUPLICATE" || got["action"] != "in_flight_duplicate" || got["target_issue"] != float64(1766) {
		t.Fatalf("duplicate tick = verdict %v action %v target %v, want IN_FLIGHT_DUPLICATE/in_flight_duplicate/1766", got["verdict"], got["action"], got["target_issue"])
	}
	dup := mapAt(got, "in_flight_duplicate")
	if dispatchMapInt(dup, "issue") != 1766 || dispatchMapString(dup, "worker") != stem || dispatchMapString(dup, "lease_id") != "resolve-docs" {
		t.Fatalf("in_flight_duplicate = %#v, want issue 1766 worker %s lease resolve-docs", dup, stem)
	}
	if dispatchMapInt(dup, "pid") == 0 || dispatchMapString(dup, "log") == "" {
		t.Fatalf("in_flight_duplicate missing pid/log evidence: %#v", dup)
	}
}

// TestDispatchTickDefaultPicksOldestIssue / WithPreferNewestPicksNewest pin the
// backlog-draining policy: by default the tick picks the OLDEST open issue on the
// busiest lane (#1338 here), and --prefer-newest restores the historical newest-first
// pick (#1400). The fixture's cmd lane carries {1400, 1338}.
func TestDispatchTickDefaultPicksOldestIssue(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	// Disable the guard so this test isolates the pick-ORDER policy from the #1397
	// self-modify hold (cmd/** is fak's own source, so a GUARDED tick would hold here).
	t.Setenv("FLEET_DOGFOOD_GUARD", "0")
	root := t.TempDir()
	out, errb, code := runDispatchAt("tick", "--workspace", root, "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["target_issue"] != float64(1338) {
		t.Fatalf("default target = %v, want 1338 (oldest on the lane)", got["target_issue"])
	}
}

func TestDispatchTickPreferNewestPicksNewest(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	// Disable the guard so this test isolates the pick-ORDER policy from the #1397
	// self-modify hold (cmd/** is fak's own source, so a GUARDED tick would hold here).
	t.Setenv("FLEET_DOGFOOD_GUARD", "0")
	root := t.TempDir()
	out, errb, code := runDispatchAt("tick", "--workspace", root, "--no-refresh", "--no-loop-ledger", "--prefer-newest", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["target_issue"] != float64(1400) {
		t.Fatalf("--prefer-newest target = %v, want 1400 (newest on the lane)", got["target_issue"])
	}
}

func TestDispatchTickHighPriorityGoalPicksPriorityLaneAcrossBacklog(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"docs": {
					Tree:       []string{"docs/**"},
					Issues:     []int{10},
					Count:      1,
					StepBudget: 30,
				},
				"examples": {
					Tree:       []string{"examples/**"},
					Issues:     []int{20},
					Count:      1,
					StepBudget: 1,
					Priority:   map[int]int{20: dispatchtick.PriorityWeightP0},
				},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })
	root := t.TempDir()

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--goal", "high-priority", "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["goal"] != "high-priority" || got["goal_profile"] != "high-priority" {
		t.Fatalf("goal fields = %v/%v, want high-priority/high-priority", got["goal"], got["goal_profile"])
	}
	if got["lane"] != "examples" || got["target_issue"] != float64(20) {
		t.Fatalf("high-priority pick = lane %v target %v, want examples/#20 over higher-throughput docs lane", got["lane"], got["target_issue"])
	}

	out, errb, code = runDispatchAt("tick", "--workspace", root, "--no-refresh", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("default exit = %d, want 0 (stderr: %s)", code, errb)
	}
	got = map[string]any{}
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad default json: %v\n%s", err, out)
	}
	if got["lane"] != "docs" || got["target_issue"] != float64(10) {
		t.Fatalf("throughput pick = lane %v target %v, want docs/#10 by step budget", got["lane"], got["target_issue"])
	}
}

func TestDispatchTickGoalScopesLoopLedgerIdentity(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"docs": {Tree: []string{"docs/**"}, Issues: []int{20}, Count: 1, StepBudget: 1},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })
	root := t.TempDir()

	out, errb, code := runDispatchAt("tick", "--workspace", root, "--backend", "claude", "--goal", "high-priority", "--loop-ledger", "loops.jsonl", "--no-refresh", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	ledger, _ := got["loop_ledger"].(map[string]any)
	if ledger["loop_id"] != "issue-resolve-dispatch/claude/high-priority" {
		t.Fatalf("loop_id = %v, want goal-scoped loop id", ledger["loop_id"])
	}
	if runID := fmt.Sprint(ledger["run_id"]); !strings.Contains(runID, "high-priority") {
		t.Fatalf("run_id = %q, want goal token included", runID)
	}

	if got := dispatchTickLoopID("claude", "throughput"); got != "issue-resolve-dispatch/claude/throughput" {
		t.Fatalf("throughput loop id = %q, want named throughput suffix", got)
	}
	if got := dispatchTickLoopID("claude", ""); got != "issue-resolve-dispatch/claude" {
		t.Fatalf("empty-goal loop id = %q, want legacy id", got)
	}
}

func TestDispatchLeaseHolderCarriesGoalIdentity(t *testing.T) {
	t.Setenv("FAK_LEASE_OWNER", "owner-a")
	if got := dispatchLeaseHolderForGoal("high priority"); got != "owner-a goal=high-priority" {
		t.Fatalf("holder = %q, want goal-qualified holder", got)
	}
	if got := dispatchLeaseHolderForGoal(""); got != "owner-a" {
		t.Fatalf("empty-goal holder = %q, want base holder", got)
	}
}

func TestDispatchGoalNaturalAliasesNormalizeProfiles(t *testing.T) {
	goal, profile, err := normalizeDispatchGoal("high priority", "")
	if err != nil {
		t.Fatalf("normalize high priority: %v", err)
	}
	if goal != dispatchGoalProfileHighPriority || profile != dispatchGoalProfileHighPriority {
		t.Fatalf("high priority normalized to %q/%q, want high-priority/high-priority", goal, profile)
	}

	goal, profile, err = normalizeDispatchGoal("open tasks", "")
	if err != nil {
		t.Fatalf("normalize open tasks: %v", err)
	}
	if goal != dispatchGoalProfileThroughput || profile != dispatchGoalProfileThroughput {
		t.Fatalf("open tasks normalized to %q/%q, want throughput/throughput", goal, profile)
	}
}

func TestDispatchWaveDryRunAllocatesAccountsAndPlansFirstTick(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	// Disable the guard so this test exercises account allocation + pricing without the
	// #1397 self-modify hold firing on the cmd lane (cmd/** is fak's own source); the
	// hold itself is witnessed by TestDispatchTickDryRunHoldsGuardedSelfModifyLane.
	t.Setenv("FLEET_DOGFOOD_GUARD", "0")
	root := t.TempDir()

	out, errb, code := runDispatchAt("wave", "--workspace", root, "--backend", "claude", "--fresh-start-cap", "2", "--count", "2", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}

	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if !strings.HasPrefix(fmt.Sprint(got["wave_id"]), "wave-") || got["granted"] != float64(2) || got["spawned"] != float64(0) {
		t.Fatalf("wave header = %#v", got)
	}
	if got["verdict"] != "WOULD_WAVE" || got["action"] != "would_wave" || got["approval_ready"] != true {
		t.Fatalf("wave outcome = verdict %v action %v approval_ready %v, want WOULD_WAVE/would_wave/true", got["verdict"], got["action"], got["approval_ready"])
	}
	if strings.Contains(out, "should-not-render") || strings.Contains(out, "oauth_token") {
		t.Fatalf("wave output leaked allocator token material:\n%s", out)
	}
	price, _ := got["price"].(map[string]any)
	runLanes := stringAnySlice(price["run_lanes"])
	if len(runLanes) != 2 || runLanes[0] != "cmd" || runLanes[1] != "docs" {
		t.Fatalf("priced run lanes = %#v, want cmd/docs full dry-run plan", runLanes)
	}
	if price["collisions_avoided"] != float64(0) || price["lanes_utilized"] != float64(2) {
		t.Fatalf("price metrics = %#v, want zero collisions and two utilized lanes", price)
	}
	if price["action"] != "LAUNCH_ALL" || price["safe_concurrency_pct"] != float64(100) ||
		price["scope_coverage_pct"] != float64(0) || price["same_lane_parallelism"] != float64(0) {
		t.Fatalf("price action/score = %#v, want launch-all with full safe concurrency and no scoped same-lane work", price)
	}
	ticks, _ := got["ticks"].([]any)
	if len(ticks) != 1 {
		t.Fatalf("dry-run wave should plan exactly one tick, got %d", len(ticks))
	}
	tick, _ := ticks[0].(map[string]any)
	acct, _ := tick["account"].(map[string]any)
	if tick["action"] != "would_spawn" || acct["tag"] != "acct-preflight" {
		t.Fatalf("tick/account = %#v / %#v, want would_spawn/acct-preflight", tick, acct)
	}
}

func TestDispatchWaveDryRunHoldStopReasonDoesNotInviteLive(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	t.Setenv("FLEET_DOGFOOD_GUARD", "1")
	// The whole eligible backlog is a TRUST-CRITICAL lane (the referee's own
	// adjudicator tree) -- the only shape a guarded --count 1 wave still holds
	// after 1116dd1d narrowed the ship-hold. A merely-self-source lane (cmd/**,
	// internal/gateway/**) is guard-shippable now and would NOT hold.
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"adjudicator": {Tree: []string{"internal/adjudicator/**"}, Issues: []int{20}, Count: 1},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })
	root := t.TempDir()

	out, errb, code := runDispatchAt("wave", "--workspace", root, "--backend", "claude", "--count", "1", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 for a typed dry-run hold (stderr: %s)", code, errb)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["approval_ready"] != false || got["verdict"] != "SELF_MODIFY_HOLD" {
		t.Fatalf("wave hold = approval_ready %v verdict %v, want false/SELF_MODIFY_HOLD", got["approval_ready"], got["verdict"])
	}
	reason := dispatchMapString(got, "stop_reason")
	if !strings.Contains(reason, "prelaunch execution audit refused:") ||
		strings.Contains(reason, "--live") ||
		strings.Contains(reason, "re-run") {
		t.Fatalf("stop_reason = %q, want audit refusal without live-rerun hint", reason)
	}
}

func TestDispatchWaveDryRunUsesReadySubsetAfterMixedPrelaunchAudit(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	t.Setenv("FLEET_DOGFOOD_GUARD", "1")
	// A MIXED backlog: one TRUST-CRITICAL lane (adjudicator, held) and one
	// shippable lane (docs, ready). After 1116dd1d only the trust-critical tree
	// holds, so the ready subset is exactly the docs lane -- the mixed-hold shape
	// this test pins.
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"adjudicator": {Tree: []string{"internal/adjudicator/**"}, Issues: []int{20}, Count: 1},
				"docs":        {Tree: []string{"docs/**"}, Issues: []int{12}, Count: 1},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })
	root := t.TempDir()

	out, errb, code := runDispatchAt("wave", "--workspace", root, "--backend", "claude", "--fresh-start-cap", "2", "--count", "2", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 for a mixed ready/held dry-run (stderr: %s)\n%s", code, errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["approval_ready"] != true || got["approval_action"] != "LAUNCH_READY" || got["verdict"] != "WOULD_WAVE" {
		t.Fatalf("mixed prelaunch = approval_ready %v action %v verdict %v, want true/LAUNCH_READY/WOULD_WAVE", got["approval_ready"], got["approval_action"], got["verdict"])
	}
	ready, _ := got["ready_execution_plan"].([]any)
	if len(ready) != 1 {
		t.Fatalf("ready_execution_plan len = %d, want one ready target after holding cmd self-modify", len(ready))
	}
	readyTarget := mapAt(ready[0].(map[string]any), "target")
	if dispatchMapString(readyTarget, "lane") != "docs" {
		t.Fatalf("ready target = %#v, want docs lane", readyTarget)
	}
	ticks, _ := got["ticks"].([]any)
	if len(ticks) != 1 {
		t.Fatalf("dry-run ticks len = %d, want one ready tick", len(ticks))
	}
	tick, _ := ticks[0].(map[string]any)
	if tick["action"] != "would_spawn" || tick["lane"] != "docs" {
		t.Fatalf("dry-run tick = %#v, want would_spawn on docs ready subset", tick)
	}
	if reason := dispatchMapString(got, "stop_reason"); !strings.Contains(reason, "--live") {
		t.Fatalf("stop_reason = %q, want ordinary live-rerun hint for ready subset", reason)
	}
}

func TestDispatchWaveDryRunNoSeatsReturnsTypedHold(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	root := t.TempDir()

	oldRoster := dispatchReadAccountRoster
	reads := 0
	dispatchReadAccountRoster = func(root string) ([]dispatchtick.AccountRow, error) {
		reads++
		available := reads <= 2 // preflight account + seat checks see capacity; allocation sees the race.
		row := dispatchtick.AccountRow{
			Account:   ".claude-race",
			Tag:       "acct-race",
			Product:   "claude",
			Dir:       filepath.Join(root, "acct-race"),
			Available: available,
			ModelTier: 1,
			Model:     "claude",
		}
		if !available {
			row.BlockReason = "session slot consumed after preflight"
		}
		return []dispatchtick.AccountRow{row}, nil
	}
	t.Cleanup(func() { dispatchReadAccountRoster = oldRoster })

	out, errb, code := runDispatchAt("wave", "--workspace", root, "--count", "1", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 for a typed no-seat dry-run hold (stderr: %s)\n%s", code, errb, out)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["verdict"] != "WAVE_NO_SEATS" || got["action"] != "no_seats" || got["approval_ready"] != false {
		t.Fatalf("no-seat wave = verdict %v action %v approval_ready %v, want WAVE_NO_SEATS/no_seats/false", got["verdict"], got["action"], got["approval_ready"])
	}
	if got["granted"] != float64(0) || got["allocation_requested"] != float64(1) {
		t.Fatalf("allocation fields = granted %v allocation_requested %v, want 0/1", got["granted"], got["allocation_requested"])
	}
	if reason := dispatchMapString(got, "stop_reason"); !strings.Contains(reason, "no available account for a wave") {
		t.Fatalf("stop_reason = %q, want allocator no-seat reason", reason)
	}
}

func TestDispatchWaveHighPriorityGoalPricesAndForwardsGoal(t *testing.T) {
	router := dispatchtick.RouterPayload{
		Schema: dispatchtick.RouterSchema,
		OK:     true,
		Lanes: map[string]dispatchtick.RouterLaneGroup{
			"docs": {
				Tree:       []string{"docs/**"},
				Issues:     []int{10},
				Count:      1,
				StepBudget: 40,
			},
			"examples": {
				Tree:       []string{"examples/**"},
				Issues:     []int{20},
				Count:      1,
				StepBudget: 1,
				Priority:   map[int]int{20: dispatchtick.PriorityWeightP0},
			},
		},
	}
	root := t.TempDir()
	price, err := priceDispatchWavePayload(root, router, 1, 1, "", nil, 0, dispatchGoalProfileHighPriority)
	if err != nil {
		t.Fatalf("priceDispatchWavePayload: %v", err)
	}
	if len(price.RunTargets) != 1 || price.RunTargets[0].Lane != "examples" || price.RunTargets[0].Issue != 20 {
		t.Fatalf("high-priority run targets = %+v, want examples/#20", price.RunTargets)
	}

	plan := dispatchWaveExecutionPlans(root, "claude", "engineering", "high-priority", dispatchGoalProfileHighPriority, "wave-goal", 0, price.RunTargets, []dispatchtick.AccountWaveLane{
		{Tag: "acct-a", ConfigDir: filepath.Join(root, "acct-a"), ModelTier: 1, Model: "claude", Product: "claude"},
	}, true, dispatchCodexLoopGateDefaultThreshold(), dispatchCodexLoopGateDefaultSinceHoursValue(), dispatchCodexLoopGateDefaultLimitValue())
	if len(plan) != 1 {
		t.Fatalf("plan len = %d, want 1", len(plan))
	}
	args := plan[0].DispatchTickArgs
	for _, want := range []string{"--goal", "high-priority", "--goal-profile", "high-priority"} {
		if !containsString(args, want) {
			t.Fatalf("dispatch tick args = %#v, missing %q", args, want)
		}
	}
	if plan[0].Goal != "high-priority" || plan[0].GoalProfile != dispatchGoalProfileHighPriority {
		t.Fatalf("plan goal fields = %q/%q", plan[0].Goal, plan[0].GoalProfile)
	}
}

func TestRenderDispatchWaveShowsExecutionPlanMembership(t *testing.T) {
	rec := map[string]any{
		"live":              false,
		"requested":         2,
		"granted":           2,
		"spawned":           0,
		"backend":           "claude",
		"wave_id":           "wave-visible",
		"execution_plan_id": "plan-visible",
		"prelaunch_gate": dispatchWavePrelaunchGate{
			OK:              true,
			Action:          "LAUNCH",
			ExecutionPlanID: "plan-visible",
			TargetCount:     2,
			ReadyCount:      2,
		},
		"execution_plan": []dispatchWaveExecutionPlan{
			{
				Rank:     0,
				WaveID:   "wave-visible",
				WaveSize: 2,
				Target: dispatchLaunchTarget{
					ID:      "cmd#42",
					Lane:    "cmd",
					LeaseID: "resolve-cmd-42",
					Issue:   42,
				},
				Account: map[string]any{
					"tag":          "acct-a",
					"session_slot": 1,
					"session_cap":  4,
				},
			},
			{
				Rank:     1,
				WaveID:   "wave-visible",
				WaveSize: 2,
				Target: dispatchLaunchTarget{
					ID:      "docs#43",
					Lane:    "docs",
					LeaseID: "resolve-docs-43",
					Issue:   43,
				},
				Account: map[string]any{
					"tag":          "acct-b",
					"session_slot": 2,
					"session_cap":  4,
				},
			},
		},
	}
	dispatchWaveAnnotateOutcome(rec)
	text := renderDispatchWave(rec)
	for _, want := range []string{
		"issue-dispatch-wave: dry-run  verdict=WOULD_WAVE action=would_wave",
		"execution_plan_id: plan-visible",
		"approval: ready=true verdict=WOULD_WAVE action=LAUNCH",
		"prelaunch_gate: action=LAUNCH ready=2 refused=0 errors=0 target_count=2",
		"rank=0 wave=wave-visible size=2 target=cmd#42 lane=cmd lease=resolve-cmd-42 account=acct-a slot=1/4",
		"rank=1 wave=wave-visible size=2 target=docs#43 lane=docs lease=resolve-docs-43 account=acct-b slot=2/4",
		"(dry-run - re-run with --live to spawn the wave)",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("rendered wave text missing %q:\n%s", want, text)
		}
	}
}

func TestRenderDispatchWaveShowsReadyExecutionSubset(t *testing.T) {
	full := []dispatchWaveExecutionPlan{
		{
			Rank:     0,
			WaveID:   "wave-mixed",
			WaveSize: 2,
			Target: dispatchLaunchTarget{
				ID:      "cmd#42",
				Lane:    "cmd",
				LeaseID: "resolve-cmd-42",
				Issue:   42,
			},
			Account: map[string]any{"tag": "acct-a"},
		},
		{
			Rank:     1,
			WaveID:   "wave-mixed",
			WaveSize: 2,
			Target: dispatchLaunchTarget{
				ID:      "docs#43",
				Lane:    "docs",
				LeaseID: "resolve-docs-43",
				Issue:   43,
			},
			Account: map[string]any{"tag": "acct-b"},
		},
	}
	rec := map[string]any{
		"live":                 false,
		"requested":            2,
		"granted":              2,
		"spawned":              0,
		"backend":              "claude",
		"execution_plan":       full,
		"ready_execution_plan": []dispatchWaveExecutionPlan{full[1]},
		"prelaunch_gate": dispatchWavePrelaunchGate{
			OK:           true,
			Action:       "LAUNCH_READY",
			ReadyCount:   1,
			RefusedCount: 1,
			TargetCount:  2,
		},
	}
	dispatchWaveAnnotateOutcome(rec)
	text := renderDispatchWave(rec)
	for _, want := range []string{
		"approval: ready=true verdict=WOULD_WAVE action=LAUNCH_READY",
		"ready_execution_plan:",
		"rank=1 wave=wave-mixed size=2 target=docs#43 lane=docs lease=resolve-docs-43 account=acct-b",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("rendered mixed wave missing %q:\n%s", want, text)
		}
	}
}

func TestDispatchWaveOutcomeReflectsPrelaunchHold(t *testing.T) {
	rec := map[string]any{
		"live":              false,
		"requested":         1,
		"granted":           1,
		"spawned":           0,
		"backend":           "claude",
		"execution_plan_id": "plan-held",
		"prelaunch_gate": dispatchWavePrelaunchGate{
			OK:              false,
			Action:          "HOLD",
			ExecutionPlanID: "plan-held",
			TargetCount:     1,
			RefusedCount:    1,
			Refused: []dispatchWavePrelaunchRefusal{
				{Rank: 0, Target: "cmd#42", Action: "self_modify_hold", Verdict: "SELF_MODIFY_HOLD"},
			},
		},
	}
	dispatchWaveAnnotateOutcome(rec)
	if rec["approval_ready"] != false || rec["approval_verdict"] != "SELF_MODIFY_HOLD" {
		t.Fatalf("approval fields = ready %v verdict %v", rec["approval_ready"], rec["approval_verdict"])
	}
	if rec["verdict"] != "SELF_MODIFY_HOLD" || rec["action"] != "hold" {
		t.Fatalf("outcome = verdict %v action %v, want SELF_MODIFY_HOLD/hold", rec["verdict"], rec["action"])
	}
	text := renderDispatchWave(rec)
	if !strings.Contains(text, "issue-dispatch-wave: dry-run  verdict=SELF_MODIFY_HOLD action=hold") {
		t.Fatalf("rendered hold missing header verdict/action:\n%s", text)
	}
	if !strings.Contains(text, "approval: ready=false verdict=SELF_MODIFY_HOLD action=HOLD") {
		t.Fatalf("rendered hold missing approval state:\n%s", text)
	}
	if !strings.Contains(text, "(dry-run held - resolve the refusal before using --live)") ||
		strings.Contains(text, "(dry-run - re-run with --live to spawn the wave)") {
		t.Fatalf("rendered hold has unsafe dry-run footer:\n%s", text)
	}
}

func TestDispatchWaveOutcomeReflectsEarlyCapacityRefusals(t *testing.T) {
	tests := []struct {
		name    string
		rec     map[string]any
		verdict string
		action  string
	}{
		{
			name: "preflight-at-cap",
			rec: map[string]any{
				"live":                 false,
				"requested":            2,
				"allocation_requested": 0,
				"granted":              0,
				"stop_reason":          "preflight headroom exhausted before account allocation",
				"preflight": map[string]any{
					"verdict": "REFUSE_AT_CAP",
				},
			},
			verdict: "REFUSE_AT_CAP",
			action:  "refused",
		},
		{
			name: "no-account-seats",
			rec: map[string]any{
				"live":                 false,
				"requested":            2,
				"allocation_requested": 2,
				"granted":              0,
				"stop_reason":          "no account session slots available",
			},
			verdict: "WAVE_NO_SEATS",
			action:  "no_seats",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dispatchWaveAnnotateOutcome(tt.rec)
			if tt.rec["verdict"] != tt.verdict || tt.rec["action"] != tt.action {
				t.Fatalf("outcome = verdict %v action %v, want %s/%s", tt.rec["verdict"], tt.rec["action"], tt.verdict, tt.action)
			}
			if tt.rec["approval_ready"] != false || tt.rec["approval_verdict"] != tt.verdict || tt.rec["approval_action"] != tt.action {
				t.Fatalf("approval fields = ready %v verdict %v action %v, want false/%s/%s", tt.rec["approval_ready"], tt.rec["approval_verdict"], tt.rec["approval_action"], tt.verdict, tt.action)
			}
			text := renderDispatchWave(tt.rec)
			want := fmt.Sprintf("verdict=%s action=%s", tt.verdict, tt.action)
			if !strings.Contains(text, want) {
				t.Fatalf("rendered refusal missing %q:\n%s", want, text)
			}
			wantApproval := fmt.Sprintf("approval: ready=false verdict=%s action=%s", tt.verdict, tt.action)
			if !strings.Contains(text, wantApproval) {
				t.Fatalf("rendered refusal missing %q:\n%s", wantApproval, text)
			}
			if !strings.Contains(text, "(dry-run held - resolve the refusal before using --live)") ||
				strings.Contains(text, "(dry-run - re-run with --live to spawn the wave)") {
				t.Fatalf("rendered refusal has unsafe dry-run footer:\n%s", text)
			}
		})
	}
}

func TestDispatchWaveNoSeatsHoldIsBenign(t *testing.T) {
	rec := map[string]any{
		"ok":                   false,
		"live":                 false,
		"requested":            2,
		"allocation_requested": 2,
		"granted":              0,
		"backend":              "claude",
		"stop_reason":          "no available account for a wave (target tier 1, product claude)",
	}
	dispatchWaveAnnotateOutcome(rec)
	if rec["verdict"] != "WAVE_NO_SEATS" || rec["action"] != "no_seats" || rec["approval_ready"] != false {
		t.Fatalf("no-seat outcome = verdict %v action %v approval_ready %v, want WAVE_NO_SEATS/no_seats/false", rec["verdict"], rec["action"], rec["approval_ready"])
	}
	if !dispatchWaveExitBenign(rec) {
		t.Fatalf("no-seat wave hold should be a benign scheduler exit")
	}
	var stdout, stderr bytes.Buffer
	if code := writeDispatchWaveResult(&stdout, &stderr, rec, false); code != 0 {
		t.Fatalf("writeDispatchWaveResult exit = %d, want 0 (stderr: %s)\n%s", code, stderr.String(), stdout.String())
	}
	text := stdout.String()
	if !strings.Contains(text, "approval: ready=false verdict=WAVE_NO_SEATS action=no_seats") {
		t.Fatalf("no-seat render missing approval state:\n%s", text)
	}
	if !strings.Contains(text, "(dry-run held - resolve the refusal before using --live)") ||
		strings.Contains(text, "(dry-run - re-run with --live to spawn the wave)") {
		t.Fatalf("no-seat render has unsafe dry-run footer:\n%s", text)
	}
}

func TestDispatchWavePlannerSelectsNextFiveNonCollidingIssues(t *testing.T) {
	router := dispatchtick.RouterPayload{
		Schema: dispatchtick.RouterSchema,
		OK:     true,
		Lanes: map[string]dispatchtick.RouterLaneGroup{
			"bench":   {Tree: []string{"internal/bench/**"}, Issues: []int{105}, Count: 1},
			"docs":    {Tree: []string{"docs/**"}, Issues: []int{101, 90}, Count: 2},
			"gateway": {Tree: []string{"internal/gateway/**"}, Issues: []int{102}, Count: 1},
			"model":   {Tree: []string{"internal/model/**"}, Issues: []int{103}, Count: 1},
			"policy":  {Tree: []string{"internal/policy/**"}, Issues: []int{104}, Count: 1},
		},
		Issues: []dispatchtick.IssueRoute{
			{Number: 101, Title: "docs alpha", Lane: "docs", Confidence: "path-confirmed", Paths: []string{"docs/alpha.md"}},
			{Number: 102, Title: "gateway http", Lane: "gateway", Confidence: "path-confirmed", Paths: []string{"internal/gateway/http.go"}},
			{Number: 103, Title: "model planner", Lane: "model", Confidence: "path-confirmed", Paths: []string{"internal/model/planner.go"}},
			{Number: 104, Title: "policy rules", Lane: "policy", Confidence: "path-confirmed", Paths: []string{"internal/policy/rules.go"}},
			{Number: 105, Title: "bench run", Lane: "bench", Confidence: "path-confirmed", Paths: []string{"internal/bench/run.go"}},
			{Number: 90, Title: "older docs alpha", Lane: "docs", Confidence: "path-confirmed", Paths: []string{"docs/alpha.md"}},
		},
	}

	price, err := priceDispatchWavePayload(t.TempDir(), router, 5, 5, "", nil, 0)
	if err != nil {
		t.Fatalf("priceDispatchWavePayload: %v", err)
	}
	if price.EffectiveCap != 5 || len(price.RunTargets) != 5 || price.SafeConcurrency != 5 {
		t.Fatalf("wave cap/run/safe = %d/%d/%d, want 5/5/5; price=%+v",
			price.EffectiveCap, len(price.RunTargets), price.SafeConcurrency, price)
	}

	selected := map[int]dispatchWaveCandidate{}
	for _, target := range price.RunTargets {
		selected[target.Issue] = target
		if !target.Selected || !target.Scoped || len(target.Tree) != 1 {
			t.Fatalf("run target = %+v, want selected issue-scoped one-path target", target)
		}
	}
	for _, want := range []int{101, 102, 103, 104, 105} {
		if _, ok := selected[want]; !ok {
			t.Fatalf("selected issues = %#v, missing #%d", selected, want)
		}
	}
	if _, ok := selected[90]; ok {
		t.Fatalf("selected colliding older issue #90: %#v", selected[90])
	}
	for a, left := range price.RunTargets {
		for b, right := range price.RunTargets {
			if a >= b {
				continue
			}
			if dispatchorder.TreesOverlap(left.Tree, right.Tree) {
				t.Fatalf("selected targets overlap: %+v and %+v", left, right)
			}
		}
	}

	var skipped dispatchWaveCandidate
	for _, cand := range price.Candidates {
		if cand.Issue == 90 {
			skipped = cand
			break
		}
	}
	if skipped.Issue != 90 || skipped.Selected || skipped.Reason != dispatchorder.ReasonCollisionRisk {
		t.Fatalf("skipped #90 = %+v, want unselected collision-risk candidate", skipped)
	}

	out := renderDispatchWave(map[string]any{
		"live":      false,
		"requested": 5,
		"granted":   5,
		"spawned":   0,
		"backend":   "claude",
		"price":     price,
		"ok":        true,
	})
	for _, want := range []string{
		"effective_cap=5",
		"selected_targets:",
		"issue=#105 lane=bench",
		"issue=#101 lane=docs",
		"skipped_candidates:",
		"issue=#90 lane=docs",
		"reason=COLLISION_RISK",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("rendered planner missing %q:\n%s", want, out)
		}
	}
}

func TestDispatchWavePriceUsesStepBudgetBeforeIssueCount(t *testing.T) {
	router := dispatchtick.RouterPayload{
		Schema: dispatchtick.RouterSchema,
		OK:     true,
		Lanes: map[string]dispatchtick.RouterLaneGroup{
			"docs": {
				Tree:       []string{"docs/**"},
				Issues:     []int{10, 11, 12},
				Count:      3,
				StepBudget: 3,
			},
			"gateway": {
				Tree:       []string{"internal/gateway/**"},
				Issues:     []int{20, 21},
				Count:      2,
				StepBudget: 9,
			},
		},
	}
	price, err := priceDispatchWavePayload(t.TempDir(), router, 1, 1, "", nil, 0)
	if err != nil {
		t.Fatalf("priceDispatchWavePayload: %v", err)
	}
	if strings.Join(price.RunLanes, ",") != "gateway" {
		t.Fatalf("run lanes = %#v, want gateway because it has the larger step budget", price.RunLanes)
	}
	if price.RunStepBudget != 9 || price.CandidateStepBudget != 12 {
		t.Fatalf("step budgets = run %d candidate %d, want 9/12", price.RunStepBudget, price.CandidateStepBudget)
	}
	if len(price.RunTargets) != 1 || price.RunTargets[0].StepBudget != 9 {
		t.Fatalf("run targets = %+v, want one gateway target with step_budget=9", price.RunTargets)
	}
	if len(price.Candidates) < 2 || price.Candidates[0].Lane != "gateway" {
		t.Fatalf("candidate order = %+v, want gateway first by step budget", price.Candidates)
	}
}

func TestDispatchWavePriceSerializesCollidingLaneBeforeLaunch(t *testing.T) {
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"gateway": {
					Tree:   []string{"internal/gateway/**"},
					Issues: []int{10},
					Count:  3,
				},
				"gateway-http": {
					Tree:   []string{"internal/gateway/http.go"},
					Issues: []int{11},
					Count:  2,
				},
				"docs": {
					Tree:   []string{"docs/**"},
					Issues: []int{12},
					Count:  1,
				},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })

	price, err := priceDispatchWave(t.TempDir(), io.Discard, 3, 3, "", nil, 0)
	if err != nil {
		t.Fatalf("priceDispatchWave: %v", err)
	}
	if price.CollisionsAvoided != 1 || price.SerializationWasted != 1 || price.SafeConcurrency != 2 {
		t.Fatalf("price metrics = avoided %d wasted %d safe %d, want 1/1/2",
			price.CollisionsAvoided, price.SerializationWasted, price.SafeConcurrency)
	}
	if price.Action != "LAUNCH_SAFE_SET" || price.SafeConcurrencyPct != 67 ||
		price.ScopeCoveragePct != 0 || price.SameLaneParallelism != 0 {
		t.Fatalf("price action/score = action %s safe_pct %d scope_pct %d same_lane %d, want safe-set 67/0/0",
			price.Action, price.SafeConcurrencyPct, price.ScopeCoveragePct, price.SameLaneParallelism)
	}
	if strings.Join(price.RunLanes, ",") != "gateway,docs" {
		t.Fatalf("run lanes = %#v, want gateway/docs safe set", price.RunLanes)
	}
	if len(price.Repartition) != 1 || price.Repartition[0].Action != "narrow_to_issue_paths" {
		t.Fatalf("repartition advice = %+v, want one narrow_to_issue_paths row", price.Repartition)
	}
	var serialized dispatchWaveCandidate
	for _, cand := range price.Candidates {
		if cand.Lane == "gateway-http" {
			serialized = cand
		}
	}
	if serialized.Disposition != dispatchorder.DispCollisionRisk || serialized.Reason != dispatchorder.ReasonCollisionRisk {
		t.Fatalf("gateway-http candidate = %+v, want collision-risk", serialized)
	}
}

func TestDispatchWavePriceAllowsDisjointIssueScopesInsideOneLane(t *testing.T) {
	oldRoute := dispatchRouteIssues
	dispatchRouteIssues = func(root string, _ io.Writer) (dispatchtick.RouterPayload, error) {
		return dispatchtick.RouterPayload{
			Schema: dispatchtick.RouterSchema,
			OK:     true,
			Lanes: map[string]dispatchtick.RouterLaneGroup{
				"gateway": {
					Tree:   []string{"internal/gateway/**"},
					Issues: []int{10, 11},
					Count:  2,
				},
			},
			Issues: []dispatchtick.IssueRoute{
				{Number: 10, Title: "gateway http", Lane: "gateway", Confidence: "path-confirmed", Paths: []string{"internal/gateway/http.go"}},
				{Number: 11, Title: "gateway mcp", Lane: "gateway", Confidence: "path-confirmed", Paths: []string{"internal/gateway/mcp.go"}},
			},
		}, nil
	}
	t.Cleanup(func() { dispatchRouteIssues = oldRoute })

	price, err := priceDispatchWave(t.TempDir(), io.Discard, 2, 2, "", nil, 0)
	if err != nil {
		t.Fatalf("priceDispatchWave: %v", err)
	}
	if price.CollisionsAvoided != 0 || price.SerializationWasted != 0 || price.SafeConcurrency != 2 {
		t.Fatalf("price metrics = avoided %d wasted %d safe %d, want 0/0/2",
			price.CollisionsAvoided, price.SerializationWasted, price.SafeConcurrency)
	}
	if price.Action != "LAUNCH_ALL" || price.SafeConcurrencyPct != 100 ||
		price.ScopeCoveragePct != 100 || price.SameLaneParallelism != 1 {
		t.Fatalf("price action/score = action %s safe_pct %d scope_pct %d same_lane %d, want launch-all 100/100/1",
			price.Action, price.SafeConcurrencyPct, price.ScopeCoveragePct, price.SameLaneParallelism)
	}
	if len(price.RunTargets) != 2 || price.RunTargets[0].Lane != "gateway" || price.RunTargets[1].Lane != "gateway" {
		t.Fatalf("run targets = %+v, want two gateway issue targets", price.RunTargets)
	}
	if len(price.Repartition) != 0 {
		t.Fatalf("repartition advice = %+v, want none for disjoint scoped targets", price.Repartition)
	}
	if price.RunTargets[0].LeaseID == price.RunTargets[1].LeaseID {
		t.Fatalf("scoped targets share lease id: %+v", price.RunTargets)
	}
	for _, target := range price.RunTargets {
		if !target.Scoped || len(target.Tree) != 1 {
			t.Fatalf("target = %+v, want scoped one-path target", target)
		}
	}
}

func TestDispatchRouteJSONUsesNativeRouterPayload(t *testing.T) {
	withDispatchJSONHelper(t, dispatchHappyHelper(t))
	root := t.TempDir()

	out, errb, code := runDispatchAt("route", "--workspace", root, "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}
	var got dispatchtick.RouterPayload
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got.Schema != dispatchtick.RouterSchema || !got.OK {
		t.Fatalf("route header = schema %q ok %v, want native router payload ok", got.Schema, got.OK)
	}
	if got.Lanes["cmd"].Count != 2 || len(got.Lanes["cmd"].Issues) != 2 {
		t.Fatalf("cmd lane = %+v, want two routed issues", got.Lanes["cmd"])
	}
	if strings.Contains(out, "issue_lane_router.py") {
		t.Fatalf("route output should not mention legacy Python router:\n%s", out)
	}
}

func TestDispatchProgressSnapshotWritesBaselineLogAndLedger(t *testing.T) {
	withDispatchProgressStubs(t, 483, nil, map[string]any{
		"issues": []any{
			map[string]any{"number": 491, "bucket": "OPEN_WITNESSED"},
			map[string]any{"number": 492, "bucket": "OPEN"},
			map[string]any{"number": 493, "bucket": "OPEN_WITNESSED"},
		},
	})
	root := t.TempDir()

	out, errb, code := runDispatchAt("progress", "--workspace", root, "--target", "50", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["schema"] != dispatchProgressSchema || got["open_now"] != float64(483) || got["baseline_open"] != float64(483) {
		t.Fatalf("progress header = %#v", got)
	}
	if got["resolved_toward_target"] != float64(0) || got["target_remaining"] != float64(50) || got["witnessed_open"] != float64(2) {
		t.Fatalf("progress math = resolved %v remaining %v witnessed %v", got["resolved_toward_target"], got["target_remaining"], got["witnessed_open"])
	}
	assertJSONField(t, filepath.Join(root, dispatchProgressRunsDir, dispatchProgressBaseline), "baseline_open", float64(483))
	assertFileContains(t, filepath.Join(root, dispatchProgressRunsDir, dispatchProgressLogName), dispatchProgressSchema)
	ledger, _ := got["loop_ledger"].(map[string]any)
	events, _ := ledger["events"].([]any)
	if ledger["loop_id"] != dispatchProgressLoopID || len(events) != 4 {
		t.Fatalf("loop ledger = %#v, want four native progress events", ledger)
	}
}

func TestDispatchProgressBaselineDropAndAuditError(t *testing.T) {
	withDispatchProgressStubs(t, 479, nil, map[string]any{"_error": "dos not found"})
	root := t.TempDir()
	writeDispatchJSONFixture(t, filepath.Join(root, dispatchProgressRunsDir, dispatchProgressBaseline), map[string]any{"baseline_open": 483})
	if err := os.WriteFile(filepath.Join(root, dispatchProgressRunsDir, dispatchProgressLogName), []byte("{\"closed_now\":2}\n{\"closed_now\":3}\n"), 0o644); err != nil {
		t.Fatalf("write progress log: %v", err)
	}

	out, errb, code := runDispatchAt("progress", "--workspace", root, "--target", "50", "--no-loop-ledger", "--json")
	if code != 0 {
		t.Fatalf("exit = %d, want 0 (stderr: %s)", code, errb)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["resolved_toward_target"] != float64(4) || got["target_remaining"] != float64(46) {
		t.Fatalf("resolved/remaining = %v/%v, want 4/46", got["resolved_toward_target"], got["target_remaining"])
	}
	if got["closed_by_loop_total"] != float64(5) || got["audit_error"] != "dos not found" || got["ok"] != true {
		t.Fatalf("history/audit/ok = %v/%v/%v, want 5/audit-error/true", got["closed_by_loop_total"], got["audit_error"], got["ok"])
	}
}

func TestDispatchProgressOpenCountFailureFailsSnapshot(t *testing.T) {
	withDispatchProgressStubs(t, 0, fmt.Errorf("gh down"), map[string]any{"issues": []any{}})
	root := t.TempDir()

	out, _, code := runDispatchAt("progress", "--workspace", root, "--no-loop-ledger", "--json")
	if code != 1 {
		t.Fatalf("exit = %d, want 1", code)
	}
	var got map[string]any
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("bad json: %v\n%s", err, out)
	}
	if got["ok"] != false || !strings.Contains(fmt.Sprint(got["open_error"]), "gh down") {
		t.Fatalf("failure payload = %#v", got)
	}
}

func withDispatchProgressStubs(t *testing.T, openNow int, openErr error, audit map[string]any) {
	t.Helper()
	oldOpen := dispatchProgressOpenCount
	oldAudit := dispatchProgressAudit
	oldNow := dispatchProgressNow
	dispatchProgressOpenCount = func(root string) (int, error) { return openNow, openErr }
	dispatchProgressAudit = func(root string, _ io.Writer, maxCommits int, auditJSON string) (map[string]any, error) {
		return audit, nil
	}
	dispatchProgressNow = func() time.Time {
		return time.Date(2026, 6, 29, 12, 0, 0, 0, time.UTC)
	}
	t.Cleanup(func() {
		dispatchProgressOpenCount = oldOpen
		dispatchProgressAudit = oldAudit
		dispatchProgressNow = oldNow
	})
}

func TestLastJSONObjectIgnoresBracesInsideStrings(t *testing.T) {
	got, err := lastJSONObject([]byte("prefix log\n{\"old\":true}\nnoise\n{\"ok\":true,\"prompt\":\"keep {braces} and {\\\"json\\\":true}\"}\n"))
	if err != nil {
		t.Fatalf("lastJSONObject: %v", err)
	}
	if got["ok"] != true || got["prompt"] == "" || got["old"] != nil {
		t.Fatalf("got %#v, want the final object with the prompt string", got)
	}
}

func TestSpawnDispatchIssueWorkerWritesAuditSidecars(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	runsDir := t.TempDir()
	env := envMap(os.Environ())
	env["FAK_DISPATCH_SPAWN_HELPER"] = "1"
	membership := dispatchtick.Membership{Rank: 1, WaveID: "wave-test", Size: 2, Shortfall: 0}
	account := dispatchtick.Account{Tag: "acct-a", Tier: float64(1), Model: "claude", Dir: filepath.Join(t.TempDir(), "acct-a")}

	spawned, err := spawnDispatchIssueWorker(
		[]string{exe, "-test.run=^$"},
		env,
		t.TempDir(),
		runsDir,
		1338,
		"cmd",
		"claude",
		"resolve-cmd",
		[]string{"cmd/fak/dispatch_tick.go"},
		account,
		&membership,
		"abc123",
		"",
		5,
	)
	if err != nil {
		t.Fatalf("spawnDispatchIssueWorker: %v", err)
	}
	stem := strings.TrimSuffix(spawned.Log, filepath.Ext(spawned.Log))
	assertFileContains(t, stem+".backend", "claude")
	assertFileContains(t, stem+dispatchLeaseIDSidecarSuffix, "resolve-cmd")
	assertFileContains(t, stem+dispatchtick.BaseSHASidecarSuffix, "abc123")
	assertFileContains(t, stem+dispatchLeaseTreeSidecarSuffix, "cmd/fak/dispatch_tick.go")
	assertJSONField(t, stem+dispatchtick.AccountSidecarSuffix, "tag", "acct-a")
	assertJSONField(t, stem+dispatchtick.WaveSidecarSuffix, "wave_id", "wave-test")
	if early := spawned.EarlyExit; early["checked"] != true || early["silent"] == true {
		t.Fatalf("early-exit probe = %#v, want checked and non-silent", early)
	}
}

func TestSpawnDispatchIssueWorkerPipesCodexPromptOnStdin(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}
	runsDir := t.TempDir()
	env := envMap(os.Environ())
	env["FAK_DISPATCH_SPAWN_HELPER"] = "1"
	env["FAK_DISPATCH_EXPECT_STDIN"] = "1"

	spawned, err := spawnDispatchIssueWorker(
		[]string{exe, "-test.run=^$"},
		env,
		t.TempDir(),
		runsDir,
		1420,
		"tools",
		"codex",
		"resolve-tools",
		[]string{"tools/**"},
		dispatchtick.Account{},
		nil,
		"base-sha",
		"prompt through stdin",
		5,
	)
	if err != nil {
		t.Fatalf("spawnDispatchIssueWorker: %v", err)
	}
	assertFileContains(t, spawned.Log, "stdin:prompt through stdin")
	if early := spawned.EarlyExit; early["checked"] != true || early["silent"] == true {
		t.Fatalf("early-exit probe = %#v, want checked and non-silent", early)
	}
}

func TestWriteDispatchStartupBundleSidecar(t *testing.T) {
	dir := t.TempDir()
	logPath := filepath.Join(dir, "resolve-1784-20260701-120000.log")
	if err := os.WriteFile(logPath, []byte("# fak-spawn\n"), 0o644); err != nil {
		t.Fatalf("write log fixture: %v", err)
	}
	path := writeDispatchStartupBundleSidecar(logPath, map[string]any{
		"schema":     dispatchStartupBundleSchema,
		"route":      map[string]any{"lane": "docs", "target_issue": 1784},
		"cap":        map[string]any{"cap": 3, "live": 0},
		"seat":       map[string]any{"total": 3, "free": 2},
		"lease":      map[string]any{"id": "resolve-docs", "tree": []string{"docs/**"}},
		"dirty_tree": map[string]any{"available": true, "clean": false, "dirty_total": 1},
	})
	if path == "" || !strings.HasSuffix(path, dispatchStartupBundleSidecarSuffix) {
		t.Fatalf("startup sidecar path = %q, want *%s", path, dispatchStartupBundleSidecarSuffix)
	}
	assertFileContains(t, path, dispatchStartupBundleSchema)
	assertFileContains(t, path, "dirty_tree")
}

func runDispatchSpawnHelper() {
	if os.Getenv("FAK_DISPATCH_SPAWN_HELPER") != "1" {
		return
	}
	if os.Getenv("FAK_DISPATCH_EXPECT_STDIN") == "1" {
		b, err := io.ReadAll(os.Stdin)
		if err != nil {
			fmt.Printf("read stdin error: %v\n", err)
			os.Exit(0)
		}
		fmt.Printf("stdin:%s\n", string(b))
		os.Exit(0)
	}
	fmt.Println("worker helper wrote output")
	os.Exit(0)
}

func stringAnySlice(v any) []string {
	raw, _ := v.([]any)
	out := make([]string, 0, len(raw))
	for _, item := range raw {
		if s, ok := item.(string); ok {
			out = append(out, s)
		}
	}
	return out
}

func containsString(values []string, needle string) bool {
	for _, v := range values {
		if v == needle {
			return true
		}
	}
	return false
}

func initDispatchGit(t *testing.T, root string) {
	t.Helper()
	runDispatchGit(t, root, "init")
	runDispatchGit(t, root, "checkout", "-B", "main")
}

func commitDispatchGit(t *testing.T, root, message string) {
	t.Helper()
	runDispatchGit(t, root, "-c", "user.email=fak@example.invalid", "-c", "user.name=fak test", "commit", "-m", message)
}

func runDispatchGit(t *testing.T, root string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = root
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %s: %v\n%s", strings.Join(args, " "), err, out)
	}
	return string(out)
}

func writeDispatchJSONFixture(t *testing.T, path string, doc any) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		t.Fatalf("marshal fixture %s: %v", path, err)
	}
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatalf("write fixture %s: %v", path, err)
	}
}

func assertFileContains(t *testing.T, path, want string) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	if !strings.Contains(string(b), want) {
		t.Fatalf("%s = %q, want to contain %q", path, string(b), want)
	}
}

func assertJSONField(t *testing.T, path, key string, want any) {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var got map[string]any
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatalf("decode %s: %v\n%s", path, err, b)
	}
	if got[key] != want {
		t.Fatalf("%s[%s] = %#v, want %#v", path, key, got[key], want)
	}
}

func TestDispatchStampSubBuckets(t *testing.T) {
	m := map[string]int64{}
	dispatchStampMs(m, "collision_scan", time.Now().Add(-2*time.Millisecond))
	dispatchStampMs(m, "lease", time.Now().Add(-3*time.Millisecond))
	if m["collision_scan"] <= 0 || m["lease"] <= 0 {
		t.Fatalf("timings=%v", m)
	}
}

func TestRecordDispatchPayloadPersistsRepoPulsePerLaunch(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, ".dispatch-runs")
	commonDir := filepath.Join(root, ".git")
	oldCommonDir := dispatchRepoPulseCommonDir
	dispatchRepoPulseCommonDir = func(string) string { return commonDir }
	t.Cleanup(func() { dispatchRepoPulseCommonDir = oldCommonDir })
	payload := map[string]any{"schema": "fleet-issue-resolve-dispatch/1", "action": "spawned", "spawned": map[string]any{"issue": 123, "pid": 456}, "repo_pulse_receipt": map[string]any{"schema": "fak-dispatch-repo-pulse-receipt/1", "saved_tokens": 900, "tool_turns_skipped": 2, "journal_rows": 3}}
	recordDispatchPayload(dir, "codex", payload)
	path := filepath.Join(dir, "repo-pulse-launch-123-456.json")
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), `"saved_tokens": 900`) {
		t.Fatalf("sidecar=%s", b)
	}
	durablePath := filepath.Join(commonDir, "fak-repo-pulse", filepath.Base(path))
	if _, err := os.Stat(durablePath); err != nil {
		t.Fatalf("durable receipt: %v", err)
	}
	if err := os.RemoveAll(dir); err != nil {
		t.Fatal(err)
	}
	totals := foldDispatchRepoPulseReceipts(dir)
	if totals.Launches != 1 || totals.SavedTokens != 900 || totals.ToolTurnsSkipped != 2 {
		t.Fatalf("totals after run archive removal = %+v", totals)
	}
	recordDispatchPayload(dir, "codex", map[string]any{"issue": 124, "pid": 457})
	if _, err := os.Stat(filepath.Join(dir, "repo-pulse-launch-124-457.json")); !os.IsNotExist(err) {
		t.Fatalf("legacy/no-receipt sidecar err=%v", err)
	}
}

func TestRecordDispatchPayloadPersistsInProcessLaunchOnce(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, ".dispatch-runs")
	commonDir := filepath.Join(root, ".git")
	oldCommonDir := dispatchRepoPulseCommonDir
	dispatchRepoPulseCommonDir = func(string) string { return commonDir }
	t.Cleanup(func() { dispatchRepoPulseCommonDir = oldCommonDir })

	payload := map[string]any{
		"schema":       "fleet-issue-resolve-dispatch/1",
		"action":       "enrolled",
		"target_issue": 3805,
		"launch_id":    "micro-3805-test-launch",
		"host_enrollment": map[string]any{
			"agent_id": "resolve-compute-3805",
			"issue":    3805,
		},
		"repo_pulse_receipt": map[string]any{
			"schema":             "fak-dispatch-repo-pulse-receipt/1",
			"saved_tokens":       2870,
			"tool_turns_skipped": 2,
			"journal_rows":       3,
		},
	}
	recordDispatchPayload(dir, "micro", payload)

	name := dispatchRepoPulseSidecarName(payload)
	if name == "" || strings.Contains(name, "3805-0") {
		t.Fatalf("in-process sidecar name = %q, want opaque non-PID launch identity", name)
	}
	for _, path := range []string{
		filepath.Join(dir, "last-resolve-tick-micro.json"),
		filepath.Join(dir, "last-resolve-tick.json"),
		filepath.Join(dir, name),
		filepath.Join(commonDir, "fak-repo-pulse", name),
	} {
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("receipt %s: %v", path, err)
		}
	}
	totals := foldDispatchRepoPulseReceipts(dir)
	if totals.Launches != 1 || totals.SavedTokens != 2870 || totals.ToolTurnsSkipped != 2 || totals.JournalRows != 3 || totals.DuplicateRows != 3 {
		t.Fatalf("aliases plus immutable receipts = %+v, want one launch and three duplicates", totals)
	}

	if err := os.RemoveAll(dir); err != nil {
		t.Fatal(err)
	}
	totals = foldDispatchRepoPulseReceipts(dir)
	if totals.Launches != 1 || totals.SavedTokens != 2870 || totals.ToolTurnsSkipped != 2 || totals.JournalRows != 3 {
		t.Fatalf("totals after run archive removal = %+v", totals)
	}
}

func TestDispatchShouldRerouteLeasedLaneMatchesDryAndLive(t *testing.T) {
	pick := dispatchLanePick{Lane: "cmd"}
	for _, live := range []bool{false, true} {
		if !dispatchShouldRerouteLeasedLane(dispatchTickOptions{Live: live}, pick) {
			t.Fatalf("live=%v automatic pick did not reroute", live)
		}
	}
	if dispatchShouldRerouteLeasedLane(dispatchTickOptions{Live: true, Lane: "cmd"}, pick) {
		t.Fatal("explicit live lane rerouted")
	}
	if dispatchShouldRerouteLeasedLane(dispatchTickOptions{}, dispatchLanePick{}) {
		t.Fatal("empty pick rerouted")
	}
}
