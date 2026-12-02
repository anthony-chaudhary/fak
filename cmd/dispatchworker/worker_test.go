// worker_test.go — parity witness for the Go dispatch-worker port, ported 1:1 from
// tools/dispatch_worker_test.py. Hermetic: the launch path uses an injected runner.
package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/sessionregistry"
)

func TestResolveBackendFlagBeatsEnvBeatsDefault(t *testing.T) {
	// Empty/nil env falls through to the process env (Python's `env or os.environ`),
	// so unset FLEET_WORKER_BACKEND for the default assertion.
	saved, had := os.LookupEnv("FLEET_WORKER_BACKEND")
	_ = os.Unsetenv("FLEET_WORKER_BACKEND")
	defer func() {
		if had {
			_ = os.Setenv("FLEET_WORKER_BACKEND", saved)
		}
	}()

	if b, _ := resolveBackend("claude", map[string]string{"FLEET_WORKER_BACKEND": "opencode"}); b != "claude" {
		t.Errorf("flag must beat env: got %q", b)
	}
	if b, _ := resolveBackend("", map[string]string{"FLEET_WORKER_BACKEND": "opencode"}); b != "opencode" {
		t.Errorf("env must be used: got %q", b)
	}
	if b, err := resolveBackend("", map[string]string{}); err != nil || b != "claude" {
		t.Errorf("empty env -> default claude: got %q err=%v", b, err)
	}
}

func TestResolveBackendRejectsUnknown(t *testing.T) {
	if _, err := resolveBackend("cursor", nil); err == nil {
		t.Error("unknown explicit backend must error")
	}
	if _, err := resolveBackend("", map[string]string{"FLEET_WORKER_BACKEND": "nope"}); err == nil {
		t.Error("unknown env backend must error")
	}
}

func TestClaudeCommandShapeMatchesDosTomlReference(t *testing.T) {
	cmd, err := buildCommand("adjudicator", "claude")
	if err != nil {
		t.Fatal(err)
	}
	// The permission posture is resolved by claudeprofile; this shape test runs under
	// the interactive profile (see TestMain), which emits no permission flags.
	if cmd[0] != "claude" || cmd[1] != "-p" {
		t.Errorf("claude prefix wrong: %v", cmd)
	}
	if cmd[len(cmd)-1] != "/dos-dispatch-loop --lane adjudicator" {
		t.Errorf("claude prompt = %q", cmd[len(cmd)-1])
	}
}

func TestOpencodeCommandUsesDispatchAgentAndSkipPermissions(t *testing.T) {
	cmd, err := buildCommand("agent", "opencode")
	if err != nil {
		t.Fatal(err)
	}
	if cmd[0] != "opencode" {
		t.Errorf("opencode[0] = %q", cmd[0])
	}
	if !contains(cmd, "--dangerously-skip-permissions") {
		t.Error("opencode must skip permissions")
	}
	if !contains(cmd, "--print-logs") {
		t.Error("opencode must print run logs for unattended quota/error diagnosis")
	}
	if idx := indexOf(cmd, "--agent"); idx < 0 || cmd[idx+1] != "dos-dispatch" {
		t.Errorf("opencode agent wrong: %v", cmd)
	}
	if cmd[len(cmd)-1] != "dispatch lane agent" {
		t.Errorf("opencode message = %q", cmd[len(cmd)-1])
	}
}

func TestBuildCommandRejectsEmptyLane(t *testing.T) {
	if _, err := buildCommand("", "claude"); err == nil {
		t.Error("empty lane must error")
	}
}

func TestChildEnvStampsAssignmentAndPassesThrough(t *testing.T) {
	env := childEnv("canon", "claude", "C:/work/fleet", map[string]string{"PATH": "x", "KEEP_ME": "1"})
	if env["DISPATCH_LANE"] != "canon" || env["DISPATCH_BACKEND"] != "claude" || env["DISPATCH_WORKSPACE"] != "C:/work/fleet" {
		t.Errorf("assignment not stamped: %v", env)
	}
	if env["KEEP_ME"] != "1" {
		t.Error("base env must be preserved")
	}
}

func TestNormalizeTimeoutCapsByDefaultAndOptsOutAtZero(t *testing.T) {
	if d, bounded := normalizeTimeout(defaultTimeoutS); !bounded || int(d.Seconds()) != defaultTimeoutS {
		t.Errorf("default must be bounded: %v bounded=%v", d, bounded)
	}
	if d, bounded := normalizeTimeout(60); !bounded || int(d.Seconds()) != 60 {
		t.Errorf("60 -> bounded 60s: %v bounded=%v", d, bounded)
	}
	for _, v := range []int{0, -5} {
		if _, bounded := normalizeTimeout(v); bounded {
			t.Errorf("%d must be unbounded", v)
		}
	}
	if defaultTimeoutS <= 0 {
		t.Error("default must be a real positive bound")
	}
}

func TestLiveLaunchCallsRunnerWithResolvedCommandAndEnv(t *testing.T) {
	var seen [][]string
	runner := func(cmd []string, cwd string, env map[string]string) launchResult {
		seen = append(seen, cmd)
		if env["DISPATCH_LANE"] != "recall" || env["DISPATCH_BACKEND"] != "opencode" {
			t.Errorf("runner env wrong: %v", env)
		}
		return launchResult{ReturnCode: 0}
	}
	command, _ := buildCommand("recall", "opencode")
	env := childEnv("recall", "opencode", "C:/work/fleet", map[string]string{})
	res := launch(command, "C:/work/fleet", env, runner, 0, false)
	if res.ReturnCode != 0 || len(seen) != 1 || seen[0][0] != "opencode" {
		t.Errorf("runner not called as expected: res=%v seen=%v", res, seen)
	}
}

func TestLiveNonzeroReturncodePropagatesToPayloadOkFalse(t *testing.T) {
	runner := func(_ []string, _ string, _ map[string]string) launchResult {
		return launchResult{ReturnCode: 1, Stderr: "boom"}
	}
	cmd, _ := buildCommand("x", "claude")
	res := launch(cmd, ".", map[string]string{}, runner, 0, false)
	p := buildPayload("x", "claude", ".", false, &res, "", nil, false)
	if p.OK {
		t.Error("nonzero returncode must make payload ok=false")
	}
}

func TestResolveExeFallsBackToNameWhenNotFound(t *testing.T) {
	if got := resolveExe("definitely-not-a-real-backend-xyz"); got != "definitely-not-a-real-backend-xyz" {
		t.Errorf("unresolvable name must fall back to itself, got %q", got)
	}
}

func TestDryRunPayloadDoesNotLaunch(t *testing.T) {
	p := buildPayload("docs", "claude", "C:/work/fleet", true, nil, "", nil, false)
	if !p.OK || !p.DryRun || p.Result != nil || p.Backend != "claude" {
		t.Errorf("dry-run payload wrong: %+v", p)
	}
}

func TestReflexProfileDefaultModelAndEnv(t *testing.T) {
	// 1. Profile reflex sets default worker model to glm-4.5-air when unset
	model, env := applyProfile("reflex", "", map[string]string{})
	if model != "glm-4.5-air" {
		t.Errorf("model = %q, want glm-4.5-air", model)
	}
	if env["FAK_PROFILE"] != "reflex" {
		t.Errorf("FAK_PROFILE = %q, want reflex", env["FAK_PROFILE"])
	}
	if env["DISPATCH_PROFILE"] != "reflex" {
		t.Errorf("DISPATCH_PROFILE = %q, want reflex", env["DISPATCH_PROFILE"])
	}
	if env["FAK_MAX_TURNS"] != "3" {
		t.Errorf("FAK_MAX_TURNS = %q, want 3", env["FAK_MAX_TURNS"])
	}
	if env["DISPATCH_MAX_TURNS"] != "3" {
		t.Errorf("DISPATCH_MAX_TURNS = %q, want 3", env["DISPATCH_MAX_TURNS"])
	}

	// 2. Explicit worker model is preserved under reflex profile
	modelExplicit, _ := applyProfile("reflex", "qwen3.8-7b", nil)
	if modelExplicit != "qwen3.8-7b" {
		t.Errorf("explicit model = %q, want qwen3.8-7b", modelExplicit)
	}

	// 3. ChildEnv applies reflex profile settings
	cEnv := childEnv("gateway", "claude", "/tmp/ws", map[string]string{"EXISTING": "1"}, "reflex")
	if cEnv["FAK_PROFILE"] != "reflex" || cEnv["DISPATCH_PROFILE"] != "reflex" {
		t.Errorf("childEnv missing reflex profile: %v", cEnv)
	}
	if cEnv["FAK_MAX_TURNS"] != "3" || cEnv["DISPATCH_MAX_TURNS"] != "3" {
		t.Errorf("childEnv missing max turns: %v", cEnv)
	}
	if cEnv["EXISTING"] != "1" {
		t.Errorf("childEnv dropped existing env: %v", cEnv)
	}

	// 4. BuildPayload stamps profile and reflex env
	p := buildPayload("gateway", "claude", "/tmp/ws", true, nil, "", nil, false, "reflex")
	if p.Profile != "reflex" {
		t.Errorf("payload profile = %q, want reflex", p.Profile)
	}
	if p.Env["FAK_PROFILE"] != "reflex" || p.Env["DISPATCH_PROFILE"] != "reflex" {
		t.Errorf("payload env missing reflex profile: %v", p.Env)
	}
	if p.Env["FAK_MAX_TURNS"] != "3" || p.Env["DISPATCH_MAX_TURNS"] != "3" {
		t.Errorf("payload env missing max turns: %v", p.Env)
	}
}

// TestNewLaunchCmdWiresTreeKillAndWaitDelay witnesses the runaway-containment
// wiring without spawning a process: every launched worker cmd carries a Cancel
// hook (configureProcTree's process-tree reaper) and the WaitDelay backstop, so a
// timed-out worker can't leave grandchildren holding the box and blocking the fleet.
func TestNewLaunchCmdWiresTreeKillAndWaitDelay(t *testing.T) {
	cmd := newLaunchCmd(context.Background(), []string{"go", "version"}, "", map[string]string{})
	if cmd.Cancel == nil {
		t.Error("launch cmd must set a Cancel hook (process-tree kill on timeout)")
	}
	if cmd.WaitDelay != launchWaitDelay {
		t.Errorf("launch cmd WaitDelay = %v, want %v (portable straggler backstop)", cmd.WaitDelay, launchWaitDelay)
	}
}

func contains(xs []string, want string) bool {
	return indexOf(xs, want) >= 0
}

func indexOf(xs []string, want string) int {
	for i, x := range xs {
		if x == want {
			return i
		}
	}
	return -1
}

func TestLaunchRegisteredPersistsBeforeRunnerAndTerminalizes(t *testing.T) {
	store := sessionregistry.Store{Path: filepath.Join(t.TempDir(), "registry.jsonl")}
	rec, err := sessionregistry.New(sessionregistry.NewInput{RegistrationID: "child", AttemptID: "attempt", LaunchKind: "headless_worker", Runtime: "claude", Lane: "docs", Now: time.Now()})
	if err != nil {
		t.Fatal(err)
	}
	called := false
	runner := func(_ []string, _ string, gotEnv map[string]string) launchResult {
		called = true
		if gotEnv["FAK_REGISTRATION_ID"] != "child" {
			t.Fatalf("child env registration=%q", gotEnv["FAK_REGISTRATION_ID"])
		}
		rows, err := store.ReadAll()
		if err != nil || len(rows) != 1 || rows[0].State != sessionregistry.StateRegistered {
			t.Fatalf("pre-start readback rows=%+v err=%v", rows, err)
		}
		return launchResult{ReturnCode: 0}
	}
	got := launchRegistered([]string{"claude"}, ".", map[string]string{"FAK_WITNESS_REF": "commit:abc"}, runner, 0, false, &launchRegistration{Store: store, Record: rec})
	if got.ReturnCode != 0 || !called {
		t.Fatalf("result=%+v called=%v", got, called)
	}
	rows, err := store.ReadAll()
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 1 || rows[0].State != sessionregistry.StateCompleted || rows[0].WitnessRef != "commit:abc" {
		t.Fatalf("rows=%+v", rows)
	}
}

func TestLaunchRegisteredFailsClosedWhenParentMissing(t *testing.T) {
	store := sessionregistry.Store{Path: filepath.Join(t.TempDir(), "registry.jsonl")}
	rec, err := sessionregistry.New(sessionregistry.NewInput{RegistrationID: "child", ParentRegistrationID: "missing", RootRegistrationID: "root", AttemptID: "attempt", LaunchKind: "subagent", Runtime: "claude"})
	if err != nil {
		t.Fatal(err)
	}
	called := false
	got := launchRegistered([]string{"claude"}, ".", nil, func([]string, string, map[string]string) launchResult { called = true; return launchResult{} }, 0, false, &launchRegistration{Store: store, Record: rec})
	if got.ReturnCode != 2 || called || !strings.Contains(got.Error, "worker not started") {
		t.Fatalf("result=%+v called=%v", got, called)
	}
}

func TestRegisteredChildEnvExposesBothSidesOfEdge(t *testing.T) {
	r := sessionregistry.Record{RegistrationID: "child", ParentRegistrationID: "parent", ParentAttemptID: "parent-attempt", RootRegistrationID: "root", RootOutcome: "outcome", RootIssue: "6458", TaskID: "issue-6458", AttemptID: "child-attempt"}
	got := registeredChildEnv(map[string]string{"KEEP": "yes"}, r)
	for k, want := range map[string]string{"KEEP": "yes", "FAK_REGISTRATION_ID": "child", "FAK_ATTEMPT_ID": "child-attempt", "FAK_PARENT_REGISTRATION_ID": "parent", "FAK_PARENT_ATTEMPT_ID": "parent-attempt", "FAK_ROOT_REGISTRATION_ID": "root", "FAK_ROOT_OUTCOME": "outcome", "FAK_ROOT_ISSUE": "6458", "FAK_TASK_ID": "issue-6458"} {
		if got[k] != want {
			t.Fatalf("%s=%q want %q", k, got[k], want)
		}
	}
}
