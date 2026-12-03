package main

import (
	"context"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

// guardOptInRun drives the real runOpsRun / runOpsPi entrypoints with only the
// child-executor seam replaced, and returns the argv and env the one launched
// child would have received plus the persisted receipt.
type guardOptInResult struct {
	code     int
	launches int64
	argv     []string
	env      []string
	extBody  string // contents of a Pi `-e` extension, read while it still exists
	receipt  map[string]any
	stderr   string
}

func guardOptInArgs(t *testing.T, harness, baseURL string, extra ...string) ([]string, string) {
	t.Helper()
	dir := t.TempDir()
	prompt := filepath.Join(dir, "prompt.txt")
	if err := os.WriteFile(prompt, []byte("guard opt-in probe\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	receipt := filepath.Join(dir, "receipt.json")
	args := []string{"--workspace", dir, "--prompt-file", prompt, "--receipt", receipt, "--model", "optin-model", "--base-url", baseURL, "--api-key-env", "FAK_OPTIN_KEY"}
	if harness == "pi" {
		args = append(args, "--harness", "pi", "--pi-bin", os.Args[0])
	} else {
		args = append(args, "--provider", "openai", "--opencode-bin", "opencode-fixture")
	}
	return append(args, extra...), receipt
}

func guardOptInExec(t *testing.T, harness string, extra ...string) guardOptInResult {
	t.Helper()
	t.Setenv("OPENCODE_CONFIG_CONTENT", "")
	t.Setenv("FAK_OPTIN_KEY", "optin-secret-value")
	gateway := newOpsRunQualifiedGateway(t)
	var res guardOptInResult
	var launches atomic.Int64
	capture := func(argv, env []string) {
		launches.Add(1)
		res.argv, res.env = append([]string{}, argv...), append([]string{}, env...)
		for i, a := range argv {
			if a == "-e" && i+1 < len(argv) {
				if b, err := os.ReadFile(argv[i+1]); err == nil {
					res.extBody = string(b)
				}
			}
		}
	}
	oldOC, oldPi := opsRunExecute, opsPiRunExecute
	t.Cleanup(func() { opsRunExecute, opsPiRunExecute = oldOC, oldPi })
	opsRunExecute = func(_ context.Context, _, _ io.Writer, argv, env []string, _ []byte) (int, bool, bool, []opsRunLifecycleRecord) {
		capture(argv, env)
		return 0, true, false, nil
	}
	opsPiRunExecute = func(_ context.Context, _, _ io.Writer, argv, env []string, _ []byte) (int, bool, bool, []opsRunLifecycleRecord) {
		capture(argv, env)
		return 0, true, false, nil
	}
	args, receiptPath := guardOptInArgs(t, harness, gateway.URL+"/v1", extra...)
	var stderr strings.Builder
	if harness == "pi" {
		res.code = runOpsPi(io.Discard, &stderr, args)
	} else {
		res.code = runOpsRun(io.Discard, &stderr, args)
	}
	res.stderr, res.launches = stderr.String(), launches.Load()
	if data, err := os.ReadFile(receiptPath); err == nil {
		_ = json.Unmarshal(data, &res.receipt)
	} else {
		t.Fatalf("read receipt: %v; stderr=%s", err, res.stderr)
	}
	return res
}

func guardOptInIsGuarded(argv []string) bool {
	return len(argv) > 1 && argv[1] == "guard"
}

func guardOptInIdentity(t *testing.T, res guardOptInResult) map[string]any {
	t.Helper()
	return requireOpsRunLaunchIdentity(t, res.receipt)
}

func testGuardOptIn(t *testing.T, harness string) {
	for _, tc := range []struct {
		name          string
		extra         []string
		wantGuarded   bool
		wantEffective string
	}{
		{name: "absent_defaults_off", wantEffective: "off"},
		{name: "explicit_off", extra: []string{"--guard-mode", "off"}, wantEffective: "off"},
		{name: "explicit_enforce", extra: []string{"--guard-mode", "enforce"}, wantGuarded: true, wantEffective: "enforce"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			res := guardOptInExec(t, harness, tc.extra...)
			if res.code != 0 || res.launches != 1 {
				t.Fatalf("code=%d launches=%d stderr=%s receipt=%v", res.code, res.launches, res.stderr, res.receipt)
			}
			if got := guardOptInIsGuarded(res.argv); got != tc.wantGuarded {
				t.Fatalf("guarded child=%v want %v argv=%q", got, tc.wantGuarded, res.argv)
			}
			identity := guardOptInIdentity(t, res)
			if identity["guard_mode_requested"] != tc.wantEffective || identity["guard_mode_effective"] != tc.wantEffective {
				t.Fatalf("requested/effective=%v/%v want %s/%s", identity["guard_mode_requested"], identity["guard_mode_effective"], tc.wantEffective, tc.wantEffective)
			}
			if !tc.wantGuarded && (identity["guard_effective"] != "off" || identity["inference_guard"] != "off") {
				t.Fatalf("direct arm claims a protection plane: %v", identity)
			}
			if res.receipt["status"] != "succeeded" {
				t.Fatalf("status=%v", res.receipt["status"])
			}
		})
	}

	for _, mode := range []string{"mystery", "audit-only", "disabled"} {
		t.Run("refuses_"+mode, func(t *testing.T) {
			res := guardOptInExec(t, harness, "--guard-mode", mode)
			if res.code == 0 || res.launches != 0 {
				t.Fatalf("mode %q code=%d launches=%d", mode, res.code, res.launches)
			}
			if policy, _ := res.receipt["config_policy"].(map[string]any); policy["status"] != "refused" {
				t.Fatalf("mode %q lacks typed refusal: %v", mode, res.receipt)
			}
		})
	}

	t.Run("off_refuses_guard_only_options", func(t *testing.T) {
		pol := filepath.Join(t.TempDir(), "policy.json")
		if err := os.WriteFile(pol, []byte("{}"), 0o600); err != nil {
			t.Fatal(err)
		}
		res := guardOptInExec(t, harness, "--policy", pol)
		if res.code == 0 || res.launches != 0 {
			t.Fatalf("off+policy code=%d launches=%d", res.code, res.launches)
		}
		policy, _ := res.receipt["config_policy"].(map[string]any)
		if policy["reason"] != "guard_option_requires_enforce" {
			t.Fatalf("reason=%v", policy["reason"])
		}
	})
}

func TestOpsRunOpenCodeGuardOptIn(t *testing.T) { testGuardOptIn(t, "opencode") }
func TestOpsRunPiGuardOptIn(t *testing.T)       { testGuardOptIn(t, "pi") }

func guardOptInEnvValue(env []string, name string) string {
	for _, item := range env {
		if k, v, ok := strings.Cut(item, "="); ok && k == name {
			return v
		}
	}
	return ""
}

func TestOpsRunOpenCodeDirectAPIKeyEnv(t *testing.T) {
	res := guardOptInExec(t, "opencode")
	if res.launches != 1 {
		t.Fatalf("launches=%d stderr=%s", res.launches, res.stderr)
	}
	if got := guardOptInEnvValue(res.env, "FAK_OPTIN_KEY"); got != "optin-secret-value" {
		t.Fatalf("direct child env lacks the session credential: %q", got)
	}
	config := guardOptInEnvValue(res.env, "OPENCODE_CONFIG_CONTENT")
	if strings.Contains(config, "optin-secret-value") || !strings.Contains(config, "{env:FAK_OPTIN_KEY}") {
		t.Fatalf("credential must resolve via env reference, config=%s", config)
	}
	if strings.Contains(config, "OPENAI_BASE_URL") || !strings.Contains(config, "/v1") {
		t.Fatalf("direct route must name the explicit upstream, config=%s", config)
	}
}

func TestOpsRunPiDirectAPIKeyEnv(t *testing.T) {
	res := guardOptInExec(t, "pi")
	if res.launches != 1 {
		t.Fatalf("launches=%d stderr=%s", res.launches, res.stderr)
	}
	if got := guardOptInEnvValue(res.env, "FAK_OPTIN_KEY"); got != "optin-secret-value" {
		t.Fatalf("direct child env lacks the session credential: %q", got)
	}
	if res.extBody == "" || strings.Contains(res.extBody, "optin-secret-value") || !strings.Contains(res.extBody, `"FAK_OPTIN_KEY"`) {
		t.Fatalf("direct Pi extension must name the env var only, body=%q", res.extBody)
	}
}

func TestOpsRunGuardModeTable(t *testing.T) {
	for raw, want := range map[string]struct{ mode, status string }{
		"":          {"off", "qualified"},
		"off":       {"off", "qualified"},
		"OFF":       {"off", "qualified"},
		"enforce":   {"enforce", "qualified"},
		"audit":     {"audit", "refused"},
		"disabled":  {"disabled", "refused"},
		"mystery":   {"mystery", "refused"},
		" enforce ": {"enforce", "qualified"},
	} {
		mode, policy := qualifyOpsRunGuardMode(raw)
		if mode != want.mode || policy.Status != want.status {
			t.Errorf("qualifyOpsRunGuardMode(%q)=%q/%s want %s/%s", raw, mode, policy.Status, want.mode, want.status)
		}
	}
}
