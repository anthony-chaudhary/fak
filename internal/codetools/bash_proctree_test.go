package codetools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestHelperBashProcTreeProcess(t *testing.T) {
	if os.Getenv("GO_WANT_HELPER_PROCESS") != "1" {
		return
	}
	args := os.Args
	idx := -1
	for i, a := range args {
		if a == "--" {
			idx = i
			break
		}
	}
	if idx < 0 || idx+1 >= len(args) {
		os.Exit(2)
	}
	sub := args[idx+1:]
	switch sub[0] {
	case "sleep-forever":
		if len(sub) < 2 {
			os.Exit(2)
		}
		writePIDFileAtomic(sub[1], os.Getpid())
		time.Sleep(30 * time.Second)
		os.Exit(0)

	case "grandchild-sleep":
		if len(sub) < 2 {
			os.Exit(2)
		}
		pidFile := sub[1]
		exe, err := os.Executable()
		if err != nil {
			os.Exit(3)
		}
		child := exec.Command(exe, "-test.run=^TestHelperBashProcTreeProcess$", "--", "sleep-forever", pidFile)
		child.Env = append(os.Environ(), "GO_WANT_HELPER_PROCESS=1")
		if err := child.Start(); err != nil {
			os.Exit(4)
		}
		waitForFile(pidFile, 5*time.Second)
		_ = child.Process.Release()
		os.Exit(0)

	case "timeout-tree":
		if len(sub) < 3 {
			os.Exit(2)
		}
		writePIDFileAtomic(sub[1], os.Getpid())
		exe, err := os.Executable()
		if err != nil {
			os.Exit(3)
		}
		child := exec.Command(exe, "-test.run=^TestHelperBashProcTreeProcess$", "--", "sleep-forever", sub[2]+".child")
		child.Env = append(os.Environ(), "GO_WANT_HELPER_PROCESS=1")
		if err := child.Start(); err != nil {
			os.Exit(4)
		}
		writePIDFileAtomic(sub[2], child.Process.Pid)
		time.Sleep(30 * time.Second)
		os.Exit(0)

	default:
		os.Exit(2)
	}
}

func writePIDFileAtomic(path string, pid int) {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(strconv.Itoa(pid)), 0o644); err != nil {
		os.Exit(5)
	}
	if err := os.Rename(tmp, path); err != nil {
		os.Exit(6)
	}
}

func waitForFile(path string, timeout time.Duration) {
	deadline := time.Now().Add(timeout)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(path); err == nil {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	os.Exit(7)
}

func readPIDFile(t *testing.T, path string) int {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read pid file %s: %v", path, err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil {
		t.Fatalf("parse pid file %s (%q): %v", path, string(b), err)
	}
	return pid
}

func quoteWindowsArgIfNeeded(s string) string {
	if strings.ContainsAny(s, " \t") {
		return `"` + s + `"`
	}
	return s
}

func helperShellCommand(exe string, helperArgs ...string) string {
	if runtime.GOOS == "windows" {
		quotedArgs := make([]string, 0, len(helperArgs))
		for _, a := range helperArgs {
			quotedArgs = append(quotedArgs, quoteWindowsArgIfNeeded(a))
		}
		return fmt.Sprintf(`set GO_WANT_HELPER_PROCESS=1& %s -test.run=^TestHelperBashProcTreeProcess$ -- %s`, quoteWindowsArgIfNeeded(exe), strings.Join(quotedArgs, " "))
	}
	quotedArgs := make([]string, 0, len(helperArgs))
	for _, a := range helperArgs {
		quotedArgs = append(quotedArgs, `"`+a+`"`)
	}
	return fmt.Sprintf(`GO_WANT_HELPER_PROCESS=1 "%s" -test.run='^TestHelperBashProcTreeProcess$' -- %s`, exe, strings.Join(quotedArgs, " "))
}

func decodeBashResult(t *testing.T, out []byte) BashResult {
	t.Helper()
	var res BashResult
	if err := json.Unmarshal(out, &res); err != nil {
		t.Fatalf("unmarshal BashResult %s: %v", out, err)
	}
	return res
}

func TestBashAutoReapsLeakedGrandchildOnNormalExit(t *testing.T) {
	ts, root := newTestToolset(t)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	pidFile := filepath.Join(root, "grandchild.pid")
	cmd := helperShellCommand(exe, "grandchild-sleep", pidFile)

	out, bad := ts.bash(context.Background(), argsOf(t, BashArgs{Command: cmd}))
	if bad {
		t.Fatalf("bash failed: %s", out)
	}
	res := decodeBashResult(t, out)
	if res.ExitCode != 0 {
		t.Fatalf("exit_code=%d stderr=%q", res.ExitCode, res.Stderr)
	}
	grandchildPID := readPIDFile(t, pidFile)
	if isPIDAlive(grandchildPID) {
		t.Fatalf("grandchild PID %d still alive after Bash returned", grandchildPID)
	}
	if len(res.ReapedPIDs) == 0 {
		t.Fatalf("expected ReapedPIDs to be populated, got %+v", res)
	}
	if runtime.GOOS == "windows" {
		found := false
		for _, p := range res.ReapedPIDs {
			if p == grandchildPID {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("expected grandchild PID %d in ReapedPIDs=%v", grandchildPID, res.ReapedPIDs)
		}
	}
	if len(res.LingeringPIDs) != 0 {
		t.Fatalf("expected empty LingeringPIDs, got %v", res.LingeringPIDs)
	}
}

func TestBashTimeoutKillsTreeAndSetsMetadata(t *testing.T) {
	ts, root := newTestToolset(t)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	// Warm both cmd.exe and the test binary so nested spawns fit well within 500ms.
	if runtime.GOOS == "windows" {
		_ = exec.Command("cmd.exe", "/d", "/s", "/c", "echo warm").Run()
	}
	_ = exec.Command(exe, "-test.run=^$").Run()
	rootPIDFile := filepath.Join(root, "root.pid")
	grandchildPIDFile := filepath.Join(root, "grandchild.pid")
	cmd := helperShellCommand(exe, "timeout-tree", rootPIDFile, grandchildPIDFile)

	out, bad := ts.bash(context.Background(), argsOf(t, BashArgs{Command: cmd, TimeoutMS: 500}))
	if bad {
		t.Fatalf("bash timeout returned refusal: %s", out)
	}
	res := decodeBashResult(t, out)
	if !res.TimedOut {
		t.Fatalf("expected TimedOut=true, got %+v", res)
	}
	if res.TimeoutMS != 500 {
		t.Fatalf("expected TimeoutMS=500, got %d", res.TimeoutMS)
	}
	if res.RecoveryHint == "" {
		t.Fatalf("expected non-empty RecoveryHint on timeout, got %+v", res)
	}

	rootPID := readPIDFile(t, rootPIDFile)
	grandchildPID := readPIDFile(t, grandchildPIDFile)
	if isPIDAlive(rootPID) {
		t.Fatalf("root PID %d still alive after timeout", rootPID)
	}
	if isPIDAlive(grandchildPID) {
		t.Fatalf("grandchild PID %d still alive after timeout", grandchildPID)
	}
}

func TestBashCleanCommandHasEmptyProcTreeFields(t *testing.T) {
	ts, _ := newTestToolset(t)
	out, bad := ts.bash(context.Background(), argsOf(t, BashArgs{Command: bashEcho("clean")}))
	if bad {
		t.Fatalf("bash failed: %s", out)
	}
	res := decodeBashResult(t, out)
	if len(res.ReapedPIDs) != 0 {
		t.Fatalf("expected empty ReapedPIDs, got %v", res.ReapedPIDs)
	}
	if len(res.LingeringPIDs) != 0 {
		t.Fatalf("expected empty LingeringPIDs, got %v", res.LingeringPIDs)
	}
	if res.RecoveryHint != "" {
		t.Fatalf("expected empty RecoveryHint, got %q", res.RecoveryHint)
	}
}
