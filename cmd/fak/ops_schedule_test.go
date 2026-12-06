package main

import (
	"bytes"
	"encoding/json"
	"encoding/xml"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/macfit"
	"github.com/anthony-chaudhary/fak/internal/modelreg"
)

func launchdPlistString(t testing.TB, definition, key string) string {
	t.Helper()
	decoder := xml.NewDecoder(strings.NewReader(definition))
	for {
		token, err := decoder.Token()
		if err == io.EOF {
			t.Fatalf("launchd plist missing key %q", key)
		}
		if err != nil {
			t.Fatalf("decode launchd plist: %v", err)
		}
		start, ok := token.(xml.StartElement)
		if !ok || start.Name.Local != "key" {
			continue
		}
		var gotKey string
		if err := decoder.DecodeElement(&gotKey, &start); err != nil {
			t.Fatalf("decode launchd key: %v", err)
		}
		if gotKey != key {
			continue
		}
		for {
			token, err = decoder.Token()
			if err != nil {
				t.Fatalf("decode launchd value for %q: %v", key, err)
			}
			valueStart, ok := token.(xml.StartElement)
			if !ok {
				continue
			}
			if valueStart.Name.Local != "string" {
				t.Fatalf("launchd value for %q has element %q, want string", key, valueStart.Name.Local)
			}
			var value string
			if err := decoder.DecodeElement(&value, &valueStart); err != nil {
				t.Fatalf("decode launchd string for %q: %v", key, err)
			}
			return value
		}
	}
}

func launchdLogPathMatchesHost(t testing.TB, got, taskName, extension string) {
	t.Helper()
	normalized := filepath.ToSlash(got)
	wantName := taskName + extension
	if normalized != "/tmp/"+wantName && !strings.HasSuffix(normalized, "/Library/Logs/fak/"+wantName) {
		t.Errorf("launchd log path=%q, want host-normalized Library/Logs/fak or /tmp path for %s", got, wantName)
	}
}

func TestOpsScheduleUsage(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runOpsSchedule(&stdout, &stderr, []string{"--help"})
	if code != 0 {
		t.Fatalf("expected exit code 0 on --help, got %d (stderr: %s)", code, stderr.String())
	}
	out := stderr.String()
	if !strings.Contains(out, "Usage: fak ops schedule") {
		t.Errorf("expected usage output, got:\n%s", out)
	}
}

func TestOpsScheduleFlagsValidation(t *testing.T) {
	tests := []struct {
		name string
		args []string
	}{
		{"non-positive interval issue", []string{"--interval-issue", "0s"}},
		{"negative interval debt", []string{"--interval-debt", "-10m"}},
		{"negative interval sync", []string{"--interval-sync", "-5m"}},
		{"zero timeout issue", []string{"--timeout-issue", "0s"}},
		{"negative timeout debt", []string{"--timeout-debt", "-1m"}},
		{"negative timeout sync", []string{"--timeout-sync", "-1m"}},
		{"zero run hours", []string{"--run-hours", "0"}},
		{"excessive run hours", []string{"--run-hours", "200"}},
		{"unknown target", []string{"--target", "invalid-target"}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := runOpsSchedule(&stdout, &stderr, tc.args)
			if code != 2 {
				t.Errorf("expected exit code 2 on invalid flags %v, got %d", tc.args, code)
			}
		})
	}
}

func TestOpsScheduleDryRunTargets(t *testing.T) {
	targets := []string{"taskscheduler", "systemd", "launchd"}

	for _, target := range targets {
		t.Run(target, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := runOpsSchedule(&stdout, &stderr, []string{
				"--target", target,
				"--interval-issue", "10m",
				"--interval-debt", "15m",
				"--interval-sync", "1h",
				"--timeout-issue", "25m",
				"--timeout-debt", "25m",
				"--timeout-sync", "8m",
				"--dry-run",
			})
			if code != 0 {
				t.Fatalf("expected code 0, got %d (stderr: %s)", code, stderr.String())
			}

			out := stdout.String()
			if !strings.Contains(out, "IssueOrchestrator") {
				t.Errorf("missing IssueOrchestrator in %s dry-run output:\n%s", target, out)
			}
			if !strings.Contains(out, "DebtOrchestrator") {
				t.Errorf("missing DebtOrchestrator in %s dry-run output:\n%s", target, out)
			}
			if !strings.Contains(out, "GitSync") {
				t.Errorf("missing GitSync in %s dry-run output:\n%s", target, out)
			}

			switch target {
			case "taskscheduler":
				if !strings.Contains(out, "Register-ScheduledTask") {
					t.Errorf("expected Register-ScheduledTask in taskscheduler output")
				}
			case "systemd":
				if !strings.Contains(out, "[Timer]") || !strings.Contains(out, "[Service]") {
					t.Errorf("expected systemd Timer/Service units in output")
				}
			case "launchd":
				if !strings.Contains(out, "<plist version=\"1.0\">") {
					t.Errorf("expected launchd plist in output")
				}
			}
		})
	}
}

func TestOpsScheduleDryRunJSON(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runOpsSchedule(&stdout, &stderr, []string{
		"--target", "taskscheduler",
		"--interval-issue", "10m",
		"--interval-debt", "15m",
		"--interval-sync", "1h",
		"--dry-run",
		"--json",
	})
	if code != 0 {
		t.Fatalf("expected code 0, got %d (stderr: %s)", code, stderr.String())
	}

	var report OpsScheduleReport
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("failed to decode report JSON: %v\nOutput was:\n%s", err, stdout.String())
	}

	if report.Schema != "fak-ops-schedule/1" {
		t.Errorf("expected schema fak-ops-schedule/1, got %q", report.Schema)
	}
	if report.Action != "dry_run" {
		t.Errorf("expected action dry_run, got %q", report.Action)
	}
	if len(report.Tasks) != 3 {
		t.Fatalf("expected 3 tasks, got %d", len(report.Tasks))
	}

	t1 := report.Tasks[0]
	if t1.Workload != "issue-orchestrator" || t1.Interval != "10m" || t1.Timeout != "25m" {
		t.Errorf("unexpected task 1: %+v", t1)
	}
	if !strings.Contains(t1.Definition, "Register-ScheduledTask") {
		t.Errorf("task 1 definition missing Register-ScheduledTask: %s", t1.Definition)
	}

	t2 := report.Tasks[1]
	if t2.Workload != "debt-orchestrator" || t2.Interval != "15m" || t2.Timeout != "25m" {
		t.Errorf("unexpected task 2: %+v", t2)
	}
	if !strings.Contains(t2.Definition, "Register-ScheduledTask") {
		t.Errorf("task 2 definition missing Register-ScheduledTask: %s", t2.Definition)
	}

	t3 := report.Tasks[2]
	if t3.Workload != "git-sync" || t3.Interval != "1h" || t3.Timeout != "15m" {
		t.Errorf("unexpected task 3: %+v", t3)
	}
	if !strings.Contains(t3.Definition, "Register-ScheduledTask") {
		t.Errorf("task 3 definition missing Register-ScheduledTask: %s", t3.Definition)
	}
}

func TestFormatOpsDurationAndTaskName(t *testing.T) {
	if got := formatOpsDuration(10 * time.Minute); got != "10m" {
		t.Errorf("expected 10m, got %s", got)
	}
	if got := formatOpsDuration(15 * time.Minute); got != "15m" {
		t.Errorf("expected 15m, got %s", got)
	}
	if got := formatOpsDuration(1 * time.Hour); got != "1h" {
		t.Errorf("expected 1h, got %s", got)
	}
	if got := formatOpsDuration(90 * time.Second); got != "1m30s" {
		t.Errorf("expected 1m30s, got %s", got)
	}

	taskName := formatOpsTaskName("FakOps", "DebtOrchestrator", 15*time.Minute)
	if taskName != "FakOps-15m-DebtOrchestrator" {
		t.Errorf("expected FakOps-15m-DebtOrchestrator, got %s", taskName)
	}
}

func TestOpsScheduleStatusLive(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runOpsSchedule(&stdout, &stderr, []string{"--status"})
	if code != 0 {
		t.Fatalf("expected code 0 on --status, got %d (stderr: %s)", code, stderr.String())
	}
	out := stdout.String()
	if !strings.Contains(out, "Developer Workstation Ops Status") {
		t.Errorf("expected header in --status output, got:\n%s", out)
	}
	if !strings.Contains(out, "issue-orchestrator") || !strings.Contains(out, "debt-orchestrator") || !strings.Contains(out, "git-sync") {
		t.Errorf("expected all 3 workloads in --status output, got:\n%s", out)
	}
}

func TestOpsScheduleLaunchdEnvironment(t *testing.T) {
	var stdout, stderr bytes.Buffer
	code := runOpsSchedule(&stdout, &stderr, []string{
		"--target", "launchd",
		"--interval-issue", "10m",
		"--interval-debt", "15m",
		"--interval-sync", "1h",
		"--dry-run",
		"--json",
	})
	if code != 0 {
		t.Fatalf("expected code 0, got %d (stderr: %s)", code, stderr.String())
	}

	var report OpsScheduleReport
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("failed to decode report JSON: %v", err)
	}

	if len(report.Tasks) == 0 {
		t.Fatalf("expected tasks in report")
	}

	for _, task := range report.Tasks {
		def := task.Definition
		if !strings.Contains(def, "<key>WorkingDirectory</key>") {
			t.Errorf("task %s launchd plist missing WorkingDirectory", task.TaskName)
		}
		if !strings.Contains(def, "<key>EnvironmentVariables</key>") {
			t.Errorf("task %s launchd plist missing EnvironmentVariables", task.TaskName)
		}
		if !strings.Contains(def, "<key>PATH</key>") {
			t.Errorf("task %s launchd plist missing PATH in EnvironmentVariables", task.TaskName)
		}
		if !strings.Contains(def, "<key>HOME</key>") {
			t.Errorf("task %s launchd plist missing HOME in EnvironmentVariables", task.TaskName)
		}
		if !strings.Contains(def, "<string>--workdir</string>") {
			t.Errorf("task %s launchd plist missing --workdir in ProgramArguments", task.TaskName)
		}
		launchdLogPathMatchesHost(t, launchdPlistString(t, def, "StandardOutPath"), task.TaskName, ".log")
		launchdLogPathMatchesHost(t, launchdPlistString(t, def, "StandardErrorPath"), task.TaskName, ".err")
	}
}

func TestShiftLeftDaemonAndCatalogGate(t *testing.T) {
	if os.Getenv("FAK_TEST_DAEMON_ENV_HELPER") == "1" {
		return
	}

	t.Run("launchd_minimal_env_execution", func(t *testing.T) {
		repoRoot := t.TempDir()
		homeDir := t.TempDir()
		t.Setenv("HOME", homeDir)
		t.Setenv("USERPROFILE", homeDir)
		t.Setenv("PATH", "")

		plist := opsRenderLaunchd("com.fak.ops.shiftleft", 10*time.Minute, []string{os.Args[0], "--workdir", repoRoot}, repoRoot)
		if gotDir := launchdPlistString(t, plist, "WorkingDirectory"); gotDir != repoRoot {
			t.Fatalf("WorkingDirectory = %q, want %q", gotDir, repoRoot)
		}
		if !strings.Contains(plist, "<key>EnvironmentVariables</key>") || !strings.Contains(plist, "<key>PATH</key>") {
			t.Fatalf("plist missing EnvironmentVariables/PATH:\n%s", plist)
		}

		binDir := t.TempDir()
		helperName := filepath.Base(os.Args[0])
		stubPath := filepath.Join(binDir, helperName)
		if err := os.WriteFile(stubPath, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		minPath := binDir + string(os.PathListSeparator) + "/usr/bin" + string(os.PathListSeparator) + "/bin"
		t.Setenv("PATH", minPath)
		found, err := exec.LookPath(helperName)
		if err != nil {
			t.Fatalf("LookPath(%q) in minimal PATH failed: %v", helperName, err)
		}
		if filepath.Clean(found) != filepath.Clean(stubPath) {
			t.Fatalf("LookPath(%q) = %q, want %q", helperName, found, stubPath)
		}

		cmd := exec.Command(os.Args[0], "-test.run=^TestShiftLeftDaemonAndCatalogGate$")
		cmd.Dir = repoRoot
		cmd.Env = []string{"PATH=" + minPath, "HOME=" + homeDir, "FAK_TEST_DAEMON_ENV_HELPER=1"}
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("minimal-env daemon helper failed: %v\n%s", err, string(out))
		}
	})

	t.Run("catalog_tiers_resolve", func(t *testing.T) {
		t.Setenv("FAK_MODELS_DIR", t.TempDir())
		for _, tier := range macfit.StandardTiers {
			if resolved, ok := modelreg.Resolve(tier.ModelID); !ok || !strings.HasPrefix(resolved, "hf://") {
				t.Fatalf("tier %s (%q) resolved=(%q,%v)", tier.Name, tier.ModelID, resolved, ok)
			}
		}
	})

	t.Run("workspace_mutual_exclusion", func(t *testing.T) {
		lockPath := filepath.Join(t.TempDir(), "ops-schedule.lock")
		release1, busy1, err := cronRunExecutionLock(lockPath)
		if err != nil || busy1 || release1 == nil {
			t.Fatalf("first lock acquire failed: busy=%v err=%v", busy1, err)
		}
		release2, busy2, err := cronRunExecutionLock(lockPath)
		if err != nil || !busy2 || release2 != nil {
			_ = release1()
			t.Fatalf("concurrent lock should report busy: busy=%v err=%v", busy2, err)
		}
		if err := release1(); err != nil {
			t.Fatalf("release first lock: %v", err)
		}
		release3, busy3, err := cronRunExecutionLock(lockPath)
		if err != nil || busy3 || release3 == nil {
			t.Fatalf("reacquire after release failed: busy=%v err=%v", busy3, err)
		}
		_ = release3()
	})
}
