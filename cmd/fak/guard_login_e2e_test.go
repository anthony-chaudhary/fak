package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/binstamp"
	"github.com/anthony-chaudhary/fak/internal/ops"
	"github.com/anthony-chaudhary/fak/internal/testgit"
)

// guard_login_e2e_test.go — the END-TO-END witness for the "fak guard gets stuck on login
// sometimes" class. The unit tests in guard_test.go check the DECISION (resolveGuardUpstream
// flags, the term seam); this file checks the BEHAVIOR of the real cmdGuard entry point,
// including the os.Exit(2) the unit tests cannot reach in-process.
//
// Why this exists (the DOS lesson): the first ship of this fix was `dos commit-audit`
// diff-witnessed yet WRONG — the headless gate did not fire on Windows. A green commit audit
// proves the diff "does the KIND of thing claimed", NOT that the symptom is gone. The only
// witness for "the hang no longer happens" is running the real binary headless and asserting it
// EXITS with guidance instead of blocking. That witness must live in CI, not in a transcript of
// someone eyeballing stderr once — otherwise "field-verified" evaporates with the context.

// guardE2EHelperEnv, when set, makes TestMain run cmdGuard with the helper's args and exit,
// so a test can exec THIS test binary as a real `fak guard` invocation and observe the exit
// code + stderr the way a user would — a non-TTY stdin included (exec.Command pipes stdin).
const guardE2EHelperEnv = "FAK_GUARD_E2E_HELPER"

func TestMain(m *testing.M) {
	if os.Getenv("FAK_OPS_DOS_AUTHORITY_CHILD") == "1" || os.Getenv("GO_WANT_FLEET_LAUNCH_HELPER") != "" || os.Getenv("FAK_RECOVERY_INSTALLED_HELPER") == "1" {
		os.Exit(m.Run())
	}
	// #4686 process witness: a guard-launched copy of this test binary is the child
	// harness, not another test runner. This must precede guardE2EHelperEnv because the
	// child inherits the parent guard helper environment.
	for _, arg := range os.Args[1:] {
		if arg == "--fak-guard-crash-witness-child" {
			runGuardCrashWitnessChild()
			os.Exit(0)
		}
	}
	// #3103 keystone reap witness stand-ins: turns this binary into the wrapped
	// child / grandchild when the reap guards are set, else a no-op (see reap3103_test.go).
	dispatchReleaseShipReap3103()
	dispatchTestSubprocessHelpers()
	if argv := os.Getenv(guardE2EHelperEnv); argv != "" {
		// Helper mode: behave as `fak guard <argv...>`. The split is on spaces because the
		// args this test passes are simple flags + a trivial child command.
		cmdGuard(strings.Fields(argv))
		// cmdGuard returns only if it neither exited nor the child ran to a normal finish;
		// either way, a clean return is a 0 exit.
		os.Exit(0)
	}
	// No test in this package may sweep the operator's Go cache or temp dumps,
	// scan host processes, or kill one through an ops entrypoint.
	opsHostReach = func() ops.HostReach { return ops.HostReach{} }
	// Keep console-pane tests hermetic. The production default reads ~/.fak/console.json;
	// a developer's local preference file must not change package test behavior.
	_ = os.Setenv("FAK_CONSOLE_FILE", filepath.Join(os.TempDir(), "fak-test-missing-console.json"))
	// Keep Pi harness-config writes hermetic. runPi/runServePiConfig default their
	// --settings-path/--config-path to the REAL ~/.pi/agent/{settings,models}.json, so an
	// unguarded test silently rewrote the operator's live harness default (defaultModel)
	// and pointed models.json at a dead test port — which made a bare `pi` launch stop
	// resolving to the live fak router. A package-level throwaway dir makes that class
	// impossible for every test in this package, not just the ones that remember to guard.
	piAgentDir := testgit.MustProcessTempDir("fak-test-pi-agent-")
	_ = os.Setenv("PI_CODING_AGENT_DIR", piAgentDir)
	// Keep registered agent launches off the machine-global journal. Linux CI cannot write
	// /var/lib/fak, and package tests must never publish real session registrations.
	registryDir := testgit.MustProcessTempDir("fak-test-session-registry-")
	_ = os.Setenv("FAK_SESSION_REGISTRY", filepath.Join(registryDir, "sessions.jsonl"))
	// The developer shell may itself be guarded. Package tests start a fresh registry, so
	// inherited lineage would point at a parent absent from that registry.
	for _, name := range []string{"FAK_REGISTRATION_ID", "FAK_PARENT_REGISTRATION_ID", "FAK_ATTEMPT_ID", "FAK_PARENT_ATTEMPT_ID", "FAK_ROOT_REGISTRATION_ID"} {
		_ = os.Unsetenv(name)
	}
	// Keep the enroll path's OAuth token-family divorce hermetic. It runs by DEFAULT on every
	// `add --adopt` / `enroll-current`, so without this stub each adopt test would exec a real
	// `claude -p` against a fixture dir. A no-op spawn is the truthful stand-in for a tree with no
	// credential service: it rotates nothing, so the divorce reports FAILED (warnings on stderr,
	// never a nonzero rc) and every fixture's copied credential stays byte-identical, which is what
	// the existing copy assertions pin. Tests that mean to witness a successful divorce inject their
	// own rotating spawn instead.
	divorceRefreshSpawn = func(context.Context, string) error { return nil }
	// Hermetic git: fixture `git config user.*` writes and commits can never reach the real
	// checkout or the operator's global config, even under a git hook's exported GIT_DIR.
	testgit.ExitProcessTemp(testgit.RunGitIsolated(m))
}

// runGuardE2E execs this test binary in helper mode as `fak guard <args>` under env, with a
// hard deadline so a HANG (the bug) is a test failure, not an infinite block. It returns the
// exit code, the combined stderr+stdout, and whether the run timed out.
//
// The child's stdin is the real os.DevNull device — NOT a strings.Reader pipe. This is the
// load-bearing choice: on Windows os.DevNull (NUL) reports as a CHARACTER DEVICE, the exact
// shape the original os.ModeCharDevice gate mishandled (it called NUL "interactive" and let
// the headless run hang). A pipe reports as ModeNamedPipe, which even the BROKEN check
// classified correctly — so a pipe-stdin test would pass on both the broken and fixed code and
// witness nothing. Driving stdin from DevNull makes this test fail on the broken check and pass
// on term.IsTerminal, which is what makes it a real witness for the Windows bug.
// The deadline is deliberately GENEROUS rather than tight. The bug it witnesses is an
// INFINITE block — a guard that waits forever on a stdin it wrongly believes is a terminal —
// so any finite deadline catches it just as surely, and a long one costs nothing on the happy
// path (this launch takes ~1.2s on an idle box). A short deadline, by contrast, stops measuring
// the guard and starts measuring MACHINE LOAD: at 20s this test false-failed with "guard default
// launch timed out" during a full-package run on a shared multi-session checkout (34s observed
// wall clock for the same launch that needs 1.2s alone), sending a real green result back as a
// hang. Sizing the bound to the failure mode instead of to the expected duration keeps the
// witness intact and takes the load-flake away.
const guardE2EHangDeadline = 120 * time.Second

func runGuardE2E(t *testing.T, args string, env map[string]string) (exitCode int, out string, timedOut bool) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), guardE2EHangDeadline)
	defer cancel()

	devNull, err := os.Open(os.DevNull)
	if err != nil {
		t.Fatalf("open %s: %v", os.DevNull, err)
	}
	defer devNull.Close()

	cmd := exec.CommandContext(ctx, os.Args[0])
	// Run the wrapped guard from a throwaway cwd, NOT the cmd/fak package dir. The
	// guard exit path appends telemetry to repo-root-relative ledgers (harness-resources,
	// gateway-usage); with cwd=cmd/fak those writes forked a tracked shadow tree at
	// cmd/fak/docs/nightrun/*.jsonl that re-dirtied on every test run. A temp cwd has no
	// go.mod ancestor, so nightrunLedgerPath()'s repoRoot() walk falls back to it and the
	// rows land under the temp dir instead of the repo. The tests assert only on exit code,
	// stdout, and the fake-git call log (an absolute temp path), so cwd is otherwise inert.
	cmd.Dir = t.TempDir()
	// Guard arbitration is default-on in shadow mode. Give the isolated launch a
	// real minimal workspace so the test exercises launch and durability rather
	// than the missing-taxonomy fail-open path.
	if err := os.Mkdir(filepath.Join(cmd.Dir, ".git"), 0o755); err != nil {
		t.Fatalf("create guard e2e git dir: %v", err)
	}
	if err := os.WriteFile(filepath.Join(cmd.Dir, "dos.toml"), []byte("[lanes]\n[lanes.trees]\ncmd = [\"cmd/**\"]\n"), 0o644); err != nil {
		t.Fatalf("write guard e2e lane taxonomy: %v", err)
	}
	cmd.Env = make([]string, 0, len(os.Environ())+len(env)+1)
	for _, entry := range os.Environ() {
		key, _, _ := strings.Cut(entry, "=")
		if _, overridden := env[key]; !overridden {
			cmd.Env = append(cmd.Env, entry)
		}
	}
	for k, v := range env {
		cmd.Env = append(cmd.Env, k+"="+v)
	}
	cmd.Env = append(cmd.Env, guardE2EHelperEnv+"="+args)
	cmd.Stdin = devNull // headless: DevNull is a char device on Windows (the bug condition).

	b, runErr := cmd.CombinedOutput()
	out = string(b)
	if ctx.Err() == context.DeadlineExceeded {
		return -1, out, true
	}
	if runErr == nil {
		return 0, out, false
	}
	if ee, ok := runErr.(*exec.ExitError); ok {
		return ee.ExitCode(), out, false
	}
	t.Fatalf("guard e2e run failed to start: %v\n%s", runErr, out)
	return -1, out, false
}

func guardE2EExitZeroCommand() string {
	if runtime.GOOS == "windows" {
		return "cmd /c exit 0"
	}
	return "sh -c true"
}

func writeGuardE2EFakeGit(t *testing.T) (binDir string, logPath string) {
	t.Helper()
	dir := t.TempDir()
	logPath = filepath.Join(dir, "git-calls.log")
	if runtime.GOOS == "windows" {
		path := filepath.Join(dir, "git.bat")
		body := `@echo off
echo %*>>"%FAK_GUARD_GIT_CALL_LOG%"
if "%1"=="rev-parse" (
  echo 0123456789abcdef0123456789abcdef01234567
  exit /b 0
)
if "%1"=="hash-object" (
  echo abcdef0123456789abcdef0123456789abcdef01
  exit /b 0
)
exit /b 0
`
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatalf("write fake git: %v", err)
		}
		return dir, logPath
	}
	path := filepath.Join(dir, "git")
	body := `#!/bin/sh
printf '%s\n' "$*" >> "$FAK_GUARD_GIT_CALL_LOG"
case "$1" in
  rev-parse) echo 0123456789abcdef0123456789abcdef01234567 ;;
  hash-object) echo abcdef0123456789abcdef0123456789abcdef01 ;;
esac
exit 0
`
	if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
		t.Fatalf("write fake git: %v", err)
	}
	return dir, logPath
}

func writeGuardE2ENoopChild(t *testing.T, sleep bool) string {
	t.Helper()
	dir := t.TempDir()
	if runtime.GOOS == "windows" {
		path := filepath.Join(dir, "guard-noop-child.bat")
		body := "@echo off\r\n"
		if sleep {
			body += "ping -n 3 127.0.0.1 >NUL\r\n"
		}
		body += "exit /b 0\r\n"
		if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
			t.Fatalf("write noop child: %v", err)
		}
		return path
	}
	path := filepath.Join(dir, "guard-noop-child")
	body := "#!/bin/sh\n"
	if sleep {
		body += "sleep 1\n"
	}
	body += "exit 0\n"
	if err := os.WriteFile(path, []byte(body), 0o755); err != nil {
		t.Fatalf("write noop child: %v", err)
	}
	return path
}

func guardE2EGitEnv(binDir, logPath, registryPath string) map[string]string {
	return map[string]string{
		"PATH":                   binDir + string(os.PathListSeparator) + os.Getenv("PATH"),
		"FAK_GUARD_GIT_CALL_LOG": logPath,
		sessionRegistryEnv:       registryPath + ".children",
		"FAK_SESSION_JOURNAL":    registryPath + ".journal",
	}
}

func readGuardE2EGitCalls(t *testing.T, path string) string {
	t.Helper()
	b, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return ""
	}
	if err != nil {
		t.Fatalf("read fake git call log: %v", err)
	}
	return string(b)
}

// TestGuardDefaultLaunchDoesNotSpawnGit is the #1833 regression witness: a plain
// `fak guard -- <agent>` used to pay sessionDescriptorMeta + PublishSession on the
// critical path, which meant at least three serial `git` subprocesses before the child could
// run. With a fake git first on PATH, the default launch must produce no git call log at all.
//
// The helper child is THIS test binary, and the Go toolchain stamps test binaries with VCS
// info. A binary built from a tree with any uncommitted or untracked file is stamped
// vcs.modified=true, and some startup probes (the versionskew build-skew check in
// guard_skew.go) skip git entirely for a dirty stamp. So this witness only fully bites
// when the package is built from a CLEAN checkout (CI, the commit validator's snapshot), and
// can pass in a dirty dev tree while failing in a clean one; the failure message prints the
// stamp so that difference is visible instead of reading as order-dependence.
func TestGuardDefaultLaunchDoesNotSpawnGit(t *testing.T) {
	binDir, logPath := writeGuardE2EFakeGit(t)
	child := writeGuardE2ENoopChild(t, false)
	registryPath := filepath.Join(t.TempDir(), "session-registry.json")
	env := guardE2EGitEnv(binDir, logPath, registryPath)
	// Keep default-on crash recovery enabled: progress probes belong at an actual restart,
	// not on the successful child-launch critical path.
	env[guardCrashRestartLimitEnv] = "3"

	code, out, timedOut := runGuardE2E(t,
		"--provider openai --base-url http://127.0.0.1:9 --quiet --audit off --lease mode=off -- "+child,
		env,
	)
	if timedOut {
		t.Fatalf("guard default launch timed out.\noutput:\n%s", out)
	}
	if code != 0 {
		t.Fatalf("guard default launch exit=%d, want 0.\noutput:\n%s", code, out)
	}
	if calls := readGuardE2EGitCalls(t, logPath); strings.TrimSpace(calls) != "" {
		st := binstamp.Self()
		t.Fatalf("default guard launch spawned git despite no durability opt-in (test binary stamp: rev=%q dirty=%v hasVCS=%v):\n%s\noutput:\n%s",
			st.Revision, st.Dirty, st.HasVCS, calls, out)
	}
}

// TestGuardDurableLaunchStillPublishes proves the #1833 gate did not remove durability:
// an explicit session id opts in, so the deferred post-ready path still resolves git HEAD and
// publishes the live session side ref while the child remains alive.
func TestGuardDurableLaunchStillPublishes(t *testing.T) {
	binDir, logPath := writeGuardE2EFakeGit(t)
	child := writeGuardE2ENoopChild(t, true)
	registryPath := filepath.Join(t.TempDir(), "session-registry.json")
	env := guardE2EGitEnv(binDir, logPath, registryPath)

	code, out, timedOut := runGuardE2E(t,
		"--provider openai --base-url http://127.0.0.1:9 --quiet --audit off --session-id e2e-durable -- "+child,
		env,
	)
	if timedOut {
		t.Fatalf("guard durable launch timed out.\noutput:\n%s", out)
	}
	if code != 0 {
		t.Fatalf("guard durable launch exit=%d, want 0.\noutput:\n%s", code, out)
	}
	calls := readGuardE2EGitCalls(t, logPath)
	for _, want := range []string{
		"rev-parse HEAD",
		"hash-object -w",
		"update-ref refs/fak/locks/session-e2e-durable",
	} {
		if !strings.Contains(calls, want) {
			t.Fatalf("durable guard launch did not publish %q.\ngit calls:\n%s\noutput:\n%s", want, calls, out)
		}
	}
}

// TestGuardHeadlessNoTokenFailsLoudNotHang is the symptom witness: with NO subscription token
// anywhere, NO ANTHROPIC_API_KEY, and a non-TTY stdin (the headless/automation shape), real
// `fak guard -- claude` must EXIT with the setup guidance — never block on a login the wrapped
// agent cannot complete. A timeout here means the hang regressed.
func TestGuardHeadlessNoTokenFailsLoudNotHang(t *testing.T) {
	emptyCfg := t.TempDir()
	code, out, timedOut := runGuardE2E(t,
		"--provider anthropic -- claude",
		map[string]string{
			"CLAUDE_CONFIG_DIR":       emptyCfg,
			"ANTHROPIC_API_KEY":       "",
			"CLAUDE_CODE_OAUTH_TOKEN": "",
		},
	)
	if timedOut {
		t.Fatalf("REGRESSION: `fak guard -- claude` HUNG on a headless no-token launch instead of failing loud.\noutput:\n%s", out)
	}
	if code != 2 {
		t.Fatalf("want exit 2 (fail loud before spawn) on headless no-token; got %d.\noutput:\n%s", code, out)
	}
	if !strings.Contains(out, "refusing to spawn a headless agent") {
		t.Fatalf("want the headless-login refusal guidance on stderr; got:\n%s", out)
	}
	// The guidance must point home so an operator can recover.
	for _, want := range []string{"setup-token", "ANTHROPIC_API_KEY"} {
		if !strings.Contains(out, want) {
			t.Fatalf("refusal guidance missing %q (operator can't recover); got:\n%s", want, out)
		}
	}
}

// TestGuardEmptyNamedAPIKeyFailsLoud is the witness for the empty-`--api-key-env` accident:
// naming --api-key-env ANTHROPIC_API_KEY is the explicit opt-in to API billing, so an EMPTY
// value (a typo, a sudo-stripped env, a CI secret that did not inject) must EXIT with guidance
// rather than silently demote to the subscription pin (which bills the wrong account). The run
// also has no subscription token, so the only way to leave 0/2 is the empty-key gate firing
// before the headless-no-token path — which is what proves the new gate, not the old one.
func TestGuardEmptyNamedAPIKeyFailsLoud(t *testing.T) {
	emptyCfg := t.TempDir()
	code, out, timedOut := runGuardE2E(t,
		"--provider anthropic --api-key-env ANTHROPIC_API_KEY -- claude",
		map[string]string{
			"CLAUDE_CONFIG_DIR":       emptyCfg,
			"ANTHROPIC_API_KEY":       "", // named but empty: the accident this gate refuses.
			"CLAUDE_CODE_OAUTH_TOKEN": "",
		},
	)
	if timedOut {
		t.Fatalf("guard hung on an empty named --api-key-env instead of failing loud.\noutput:\n%s", out)
	}
	if code != 2 {
		t.Fatalf("want exit 2 (fail loud) on an empty named --api-key-env; got %d.\noutput:\n%s", code, out)
	}
	if !strings.Contains(out, "is set but that env var is empty") {
		t.Fatalf("want the empty-named-key refusal guidance on stderr; got:\n%s", out)
	}
}

// TestGuardHeadlessWithAPIKeySpawnsNotRefused is the false-positive guard: a headless run with
// NO subscription token but a real ANTHROPIC_API_KEY is a legitimate API-billing passthrough
// (the child's own key flows upstream). guard must NOT fail loud here — it must spawn the
// trivial child (`cmd /c exit 0` on Windows, `sh -c true` on Unix) and run it to a clean exit.
//
// The witness is NOT a bare 0 exit (a future early-return that never spawns would also exit 0
// and silently pass). It is the guard EXIT SUMMARY — `fak guard: N kernel decision(s)` — which
// finishGuardChildAndReport prints ONLY after child.Run() returns. So asserting the summary
// line appears proves the child actually spawned AND ran to completion past the headless gate,
// which a 0-exit early-return cannot fake. --quiet is dropped here on purpose so the summary
// (and the kernel-adjudicated banner) reach the captured output.
func TestGuardHeadlessWithAPIKeySpawnsNotRefused(t *testing.T) {
	emptyCfg := t.TempDir()
	code, out, timedOut := runGuardE2E(t,
		"--provider anthropic -- "+guardE2EExitZeroCommand(),
		map[string]string{
			"CLAUDE_CONFIG_DIR":       emptyCfg,
			"ANTHROPIC_API_KEY":       "sk-ant-api03-e2e-test",
			"CLAUDE_CODE_OAUTH_TOKEN": "",
		},
	)
	if timedOut {
		t.Fatalf("guard hung on a headless API-key passthrough launch.\noutput:\n%s", out)
	}
	if code == 2 || strings.Contains(out, "refusing to spawn a headless agent") {
		t.Fatalf("REGRESSION: guard wrongly REFUSED a legitimate ANTHROPIC_API_KEY passthrough; want spawn, got exit %d.\noutput:\n%s", code, out)
	}
	// The exit summary only prints after the child ran — it is the spawn-and-complete witness a
	// bare 0 exit is not.
	if !strings.Contains(out, "kernel decision(s)") {
		t.Fatalf("want the guard exit summary (proof the child actually spawned and ran), got exit %d.\noutput:\n%s", code, out)
	}
}
