package main

import (
	"bytes"
	"encoding/json"
	"runtime"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/sandbox"
)

func TestSandboxProbeJSON(t *testing.T) {
	var out, errb bytes.Buffer
	if code := runSandbox(&out, &errb, []string{"probe", "--json"}); code != 0 {
		t.Fatalf("sandbox probe --json exit=%d stderr=%s", code, errb.String())
	}
	var report sandbox.ProbeReport
	if err := json.Unmarshal(out.Bytes(), &report); err != nil {
		t.Fatalf("unmarshal probe report: %v\n%s", err, out.String())
	}
	if report.GOOS == "" || report.GOARCH == "" {
		t.Fatalf("probe report missing platform: %+v", report)
	}
	if len(report.Providers) == 0 {
		t.Fatalf("probe report returned no registered providers: %+v", report)
	}
}

func TestSandboxProbeHuman(t *testing.T) {
	var out, errb bytes.Buffer
	if code := runSandbox(&out, &errb, []string{"probe"}); code != 0 {
		t.Fatalf("sandbox probe exit=%d stderr=%s", code, errb.String())
	}
	got := out.String()
	for _, want := range []string{"platform:", "recommended_tier:", "runsc:", "l1:", "wazero:"} {
		if !strings.Contains(got, want) {
			t.Errorf("sandbox probe output missing %q:\n%s", want, got)
		}
	}
}

func TestSandboxStatusJSON(t *testing.T) {
	t.Setenv("FAK_SANDBOX_TIER", "auto")
	var out, errb bytes.Buffer
	if code := runSandbox(&out, &errb, []string{"status", "--json"}); code != 0 {
		t.Fatalf("sandbox status --json exit=%d stderr=%s", code, errb.String())
	}
	var payload sandboxStatusPayload
	if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal status payload: %v\n%s", err, out.String())
	}
	if payload.FakSandboxTier != "auto" {
		t.Fatalf("fak_sandbox_tier = %q, want auto", payload.FakSandboxTier)
	}
	if len(payload.Providers) == 0 {
		t.Fatalf("expected registered providers, got none")
	}
}

func TestSandboxStatusHuman(t *testing.T) {
	t.Setenv("FAK_SANDBOX_TIER", "l1")
	var out, errb bytes.Buffer
	if code := runSandbox(&out, &errb, []string{"status"}); code != 0 {
		t.Fatalf("sandbox status exit=%d stderr=%s", code, errb.String())
	}
	got := out.String()
	for _, want := range []string{"FAK_SANDBOX_TIER: l1", "recommended_tier:", "providers:"} {
		if !strings.Contains(got, want) {
			t.Errorf("sandbox status output missing %q:\n%s", want, got)
		}
	}
}

func TestSandboxRunFailClosedOnUnavailableTier(t *testing.T) {
	sandbox.RegisterBuiltins()
	report := sandbox.Probe()
	if report.Runsc.Available {
		t.Skip("runsc is available on this host")
	}
	var out, errb bytes.Buffer
	code := runSandbox(&out, &errb, []string{"run", "--tier", "runsc", "--workspace", t.TempDir(), "--json", "--", "echo", "hi"})
	if code == 0 {
		t.Fatalf("expected non-zero exit when runsc is unavailable, got 0\nstdout=%s\nstderr=%s", out.String(), errb.String())
	}
	var payload sandboxRunJSON
	if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal error json: %v\nstdout=%s\nstderr=%s", err, out.String(), errb.String())
	}
	if payload.OK {
		t.Fatalf("expected ok=false, got true")
	}
	if payload.Token != "SANDBOX_UNAVAILABLE" {
		t.Fatalf("token = %q, want SANDBOX_UNAVAILABLE", payload.Token)
	}
}

func TestSandboxRunFailClosedOnOffTier(t *testing.T) {
	var out, errb bytes.Buffer
	code := runSandbox(&out, &errb, []string{"run", "--tier", "off", "--workspace", t.TempDir(), "--json", "--", "echo", "hi"})
	if code == 0 {
		t.Fatalf("expected non-zero exit when tier=off, got 0")
	}
	var payload sandboxRunJSON
	if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal error json: %v\nstdout=%s", err, out.String())
	}
	if payload.Token != "SANDBOX_UNAVAILABLE" {
		t.Fatalf("token = %q, want SANDBOX_UNAVAILABLE", payload.Token)
	}
}

func TestSandboxRunL1ExecutesCommand(t *testing.T) {
	ws := t.TempDir()
	cmdArgs := []string{"echo", "sandbox-ok"}
	if runtime.GOOS == "windows" {
		cmdArgs = []string{"cmd", "/c", "echo", "sandbox-ok"}
	}

	args := append([]string{"run", "--tier", "l1", "--workspace", ws, "--json", "--"}, cmdArgs...)
	var out, errb bytes.Buffer
	if code := runSandbox(&out, &errb, args); code != 0 {
		t.Fatalf("sandbox run l1 exit=%d stdout=%s stderr=%s", code, out.String(), errb.String())
	}
	var payload sandboxRunJSON
	if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
		t.Fatalf("unmarshal run json: %v\n%s", err, out.String())
	}
	if !payload.OK || payload.ExitCode != 0 {
		t.Fatalf("unexpected run payload: %+v", payload)
	}
	if !strings.Contains(payload.Stdout, "sandbox-ok") {
		t.Fatalf("stdout = %q, want substring sandbox-ok", payload.Stdout)
	}
}

func TestSandboxRunValidationErrors(t *testing.T) {
	cases := []struct {
		name string
		args []string
	}{
		{"missing_cmd", []string{"run", "--workspace", t.TempDir()}},
		{"bad_egress", []string{"run", "--egress", "open-internet", "--", "echo", "hi"}},
		{"bad_ro", []string{"run", "--ro", "not-a-pair", "--", "echo", "hi"}},
		{"router_only_no_endpoint", []string{"run", "--tier", "l1", "--workspace", t.TempDir(), "--egress", "router-only", "--", "echo", "hi"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var out, errb bytes.Buffer
			if code := runSandbox(&out, &errb, tc.args); code == 0 {
				t.Fatalf("expected non-zero exit for %s, got 0", tc.name)
			}
		})
	}
}

func TestSandboxHelpIntegration(t *testing.T) {
	var out, errb bytes.Buffer
	if code := runHelp(&out, &errb, []string{"sandbox"}); code != 0 {
		t.Fatalf("runHelp sandbox exit=%d stderr=%s", code, errb.String())
	}
	if !strings.Contains(out.String(), "Usage: fak sandbox") {
		t.Fatalf("help sandbox output unexpected:\n%s", out.String())
	}
	if got := suggestVerb("sandbx"); got != "sandbox" {
		t.Fatalf("suggestVerb(sandbx) = %q, want sandbox", got)
	}
}

func TestSandboxSplitMountSpec(t *testing.T) {
	src, dst, ok := splitMountSpec("/host/data:/data")
	if !ok || src != "/host/data" || dst != "/data" {
		t.Fatalf("unix mount parse = (%q, %q, %v)", src, dst, ok)
	}
	src, dst, ok = splitMountSpec(`C:\host\data:/data`)
	if !ok || src != `C:\host\data` || dst != "/data" {
		t.Fatalf("windows mount parse = (%q, %q, %v)", src, dst, ok)
	}
	if _, _, ok := splitMountSpec("invalid"); ok {
		t.Fatalf("expected invalid mount spec to fail")
	}
}
