package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/allinone"
	"github.com/anthony-chaudhary/fak/internal/macfit"
)

func TestResolveModeExplicit(t *testing.T) {
	tests := []struct {
		name     string
		argv     []string
		wantMode upMode
		wantArgv []string
	}{
		{
			name:     "turnkey_flag_value",
			argv:     []string{"--mode", "turnkey", "--dry-run", "--memory-gib", "32"},
			wantMode: upModeTurnkey,
			wantArgv: []string{"--dry-run", "--memory-gib", "32"},
		},
		{
			name:     "all_in_one_equals",
			argv:     []string{"--mode=all-in-one", "--lock", "harness.lock.json", "--dry-run"},
			wantMode: upModeAllInOne,
			wantArgv: []string{"--lock", "harness.lock.json", "--dry-run"},
		},
		{
			name:     "serve_with_model_and_backend",
			argv:     []string{"--mode", "serve", "--model", "my-model", "--backend", "vulkan"},
			wantMode: upModeServe,
			wantArgv: []string{"--model", "my-model", "--backend", "vulkan"},
		},
		{
			name:     "single_dash_mode_idempotent",
			argv:     []string{"-mode=serve", "--mode", "serve", "--gguf", "m.gguf"},
			wantMode: upModeServe,
			wantArgv: []string{"--gguf", "m.gguf"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := resolveMode(tc.argv)
			if err != nil {
				t.Fatalf("resolveMode(%v) unexpected error: %v", tc.argv, err)
			}
			if plan.Mode != tc.wantMode {
				t.Fatalf("resolveMode(%v).Mode = %q, want %q", tc.argv, plan.Mode, tc.wantMode)
			}
			if !plan.ExplicitMode {
				t.Fatalf("resolveMode(%v).ExplicitMode = false, want true", tc.argv)
			}
			if !reflect.DeepEqual(plan.Argv, tc.wantArgv) {
				t.Fatalf("resolveMode(%v).Argv = %v, want %v", tc.argv, plan.Argv, tc.wantArgv)
			}
		})
	}
}

func TestResolveModeInvalidExplicit(t *testing.T) {
	cases := [][]string{
		{"--mode"},
		{"--mode", "--dry-run"},
		{"--mode", "bogus"},
		{"--mode=turnkey", "--mode=serve"},
	}
	for _, argv := range cases {
		_, err := resolveMode(argv)
		if err == nil {
			t.Fatalf("resolveMode(%v) succeeded, want usage error", argv)
		}
		if code := upExitCode(err); code != 2 {
			t.Fatalf("resolveMode(%v) exit code = %d, want 2 (err=%v)", argv, code, err)
		}
	}
}

func TestResolveModeInferredAndConflicts(t *testing.T) {
	inferred := []struct {
		name     string
		argv     []string
		wantMode upMode
	}{
		{name: "empty_defaults_turnkey", argv: nil, wantMode: upModeTurnkey},
		{name: "shared_flags_default_turnkey", argv: []string{"--addr", "127.0.0.1:8080", "--mock"}, wantMode: upModeTurnkey},
		{name: "turnkey_memory_and_model", argv: []string{"--memory-gib", "32", "--model", "27B"}, wantMode: upModeTurnkey},
		{name: "all_in_one_lock", argv: []string{"--lock", "harness.lock.json", "--dry-run"}, wantMode: upModeAllInOne},
		{name: "all_in_one_bundle_equals", argv: []string{"--bundle=app.fakpack"}, wantMode: upModeAllInOne},
		{name: "serve_gguf", argv: []string{"--gguf", "model.gguf", "--addr", "127.0.0.1:9000"}, wantMode: upModeServe},
		{name: "serve_session_registry", argv: []string{"--addr", "127.0.0.1:9000", "--engine", "mock", "--mock", "--native", "--session-registry", "reg.json"}, wantMode: upModeServe},
		{name: "stop_scanning_after_double_dash", argv: []string{"--memory-gib", "32", "--", "--backend", "vulkan"}, wantMode: upModeTurnkey},
	}

	for _, tc := range inferred {
		t.Run("infer_"+tc.name, func(t *testing.T) {
			plan, err := resolveMode(tc.argv)
			if err != nil {
				t.Fatalf("resolveMode(%v) unexpected error: %v", tc.argv, err)
			}
			if plan.Mode != tc.wantMode {
				t.Fatalf("resolveMode(%v).Mode = %q, want %q", tc.argv, plan.Mode, tc.wantMode)
			}
			if plan.ExplicitMode {
				t.Fatalf("resolveMode(%v).ExplicitMode = true, want false", tc.argv)
			}
		})
	}

	conflicts := []struct {
		name string
		argv []string
	}{
		{name: "model_plus_backend", argv: []string{"--model", "27B", "--backend", "vulkan"}},
		{name: "lock_plus_gguf", argv: []string{"--lock", "a.json", "--gguf", "m.gguf"}},
		{name: "lock_plus_memory_gib", argv: []string{"--lock", "a.json", "--memory-gib", "32"}},
		{name: "explicit_turnkey_plus_backend", argv: []string{"--mode", "turnkey", "--model", "27B", "--backend", "vulkan"}},
		{name: "explicit_all_in_one_plus_memory", argv: []string{"--mode", "all-in-one", "--lock", "a.json", "--memory-gib", "32"}},
		{name: "explicit_all_in_one_plus_model", argv: []string{"--mode", "all-in-one", "--lock", "a.json", "--model", "27B"}},
		{name: "explicit_serve_plus_lock", argv: []string{"--mode", "serve", "--lock", "a.json"}},
	}

	for _, tc := range conflicts {
		t.Run("conflict_"+tc.name, func(t *testing.T) {
			_, err := resolveMode(tc.argv)
			if err == nil {
				t.Fatalf("resolveMode(%v) succeeded, want conflict error", tc.argv)
			}
			var conflictErr *upModeConflictError
			if !errors.As(err, &conflictErr) {
				t.Fatalf("resolveMode(%v) err = %T (%v), want *upModeConflictError", tc.argv, err, err)
			}
			if code := upExitCode(err); code != 2 {
				t.Fatalf("resolveMode(%v) exit code = %d, want 2", tc.argv, code)
			}
		})
	}
}

func TestIsServeDelegation(t *testing.T) {
	tests := []struct {
		argv []string
		want bool
	}{
		{argv: nil, want: false},
		{argv: []string{"--memory-gib", "32"}, want: false},
		{argv: []string{"--lock", "harness.lock.json"}, want: false},
		{argv: []string{"--gguf", "model.gguf"}, want: true},
		{argv: []string{"--backend=vulkan"}, want: true},
		{argv: []string{"--mode", "serve"}, want: true},
		{argv: []string{"--mode", "serve", "--model", "foo", "--backend", "vulkan"}, want: true},
		{argv: []string{"--model", "27B", "--backend", "vulkan"}, want: false},
	}

	for _, tc := range tests {
		if got := isServeDelegation(tc.argv); got != tc.want {
			t.Errorf("isServeDelegation(%v) = %v, want %v", tc.argv, got, tc.want)
		}
	}
}

func TestUpDispatchExecutorSeam(t *testing.T) {
	var calledMode upMode
	var calledArgv []string
	executors := map[upMode]upExecutor{
		upModeTurnkey: func(_ upExecIO, plan upBootPlan) error {
			calledMode, calledArgv = plan.Mode, plan.Argv
			return nil
		},
		upModeAllInOne: func(_ upExecIO, plan upBootPlan) error {
			calledMode, calledArgv = plan.Mode, plan.Argv
			return nil
		},
		upModeServe: func(_ upExecIO, plan upBootPlan) error {
			calledMode, calledArgv = plan.Mode, plan.Argv
			return nil
		},
	}

	plan, err := resolveMode([]string{"--mode", "serve", "--backend", "vulkan", "--model", "qwen"})
	if err != nil {
		t.Fatalf("resolveMode: %v", err)
	}
	if err := launchUpWith(upExecIO{}, plan, executors); err != nil {
		t.Fatalf("launchUpWith: %v", err)
	}
	if calledMode != upModeServe {
		t.Fatalf("dispatched mode = %q, want %q", calledMode, upModeServe)
	}
	wantArgv := []string{"--backend", "vulkan", "--model", "qwen"}
	if !reflect.DeepEqual(calledArgv, wantArgv) {
		t.Fatalf("dispatched argv = %v, want %v", calledArgv, wantArgv)
	}

	if err := launchUpWith(upExecIO{}, upBootPlan{Mode: upMode("unknown")}, executors); err == nil || upExitCode(err) != 2 {
		t.Fatalf("unsupported mode err = %v (code=%d), want exit code 2", err, upExitCode(err))
	}
}

func TestUpExecReturnsErrorsWithoutOsExit(t *testing.T) {
	t.Run("turnkey_invalid_kv_precision_returns_error", func(t *testing.T) {
		var out, errOut bytes.Buffer
		err := runTurnkeyUp(nil, &out, &errOut, []string{"--dry-run", "--memory-gib", "32", "--kv-precision", "bogus"})
		if err == nil {
			t.Fatal("expected error for invalid --kv-precision, got nil")
		}
		if code := upExitCode(err); code != 1 {
			t.Fatalf("exit code = %d, want 1 (err=%v)", code, err)
		}
	})

	t.Run("turnkey_invalid_max_rss_returns_usage_error", func(t *testing.T) {
		var out, errOut bytes.Buffer
		err := runTurnkeyUp(nil, &out, &errOut, []string{"--dry-run", "--memory-gib", "32", "--max-rss", "not-a-size"})
		if err == nil {
			t.Fatal("expected error for invalid --max-rss, got nil")
		}
		if code := upExitCode(err); code != 2 {
			t.Fatalf("exit code = %d, want 2 (err=%v)", code, err)
		}
	})

	t.Run("all_in_one_missing_lock_returns_error", func(t *testing.T) {
		var out, errOut bytes.Buffer
		err := runAllInOneUp(&out, &errOut, []string{"--dry-run"})
		if err == nil {
			t.Fatal("expected error when neither --lock nor --bundle is supplied, got nil")
		}
		if code := upExitCode(err); code != 1 {
			t.Fatalf("exit code = %d, want 1 (err=%v)", code, err)
		}
	})

	t.Run("all_in_one_unknown_flag_returns_usage_error", func(t *testing.T) {
		var out, errOut bytes.Buffer
		err := runAllInOneUp(&out, &errOut, []string{"--definitely-not-a-flag"})
		if err == nil {
			t.Fatal("expected flag parse error, got nil")
		}
		if code := upExitCode(err); code != 2 {
			t.Fatalf("exit code = %d, want 2 (err=%v)", code, err)
		}
	})

	t.Run("launch_turnkey_dry_run_json", func(t *testing.T) {
		plan, err := resolveMode([]string{"--mode", "turnkey", "--dry-run", "--memory-gib", "32", "--json"})
		if err != nil {
			t.Fatalf("resolveMode: %v", err)
		}
		var out, errOut bytes.Buffer
		if err := launchUp(upExecIO{Stdout: &out, Stderr: &errOut}, plan); err != nil {
			t.Fatalf("launchUp turnkey dry-run: %v (stderr=%s)", err, errOut.String())
		}
		var profile macfit.TurnkeyProfile
		if err := json.Unmarshal(out.Bytes(), &profile); err != nil {
			t.Fatalf("unmarshal turnkey plan: %v\noutput=%s", err, out.String())
		}
		if profile.MemoryBytes == 0 {
			t.Fatal("expected non-zero MemoryBytes in turnkey dry-run plan")
		}
	})

	t.Run("launch_all_in_one_dry_run_json", func(t *testing.T) {
		lockPath := filepath.Join(t.TempDir(), "harness.lock.json")
		lockJSON := `{
  "schema": "fak.harness-product-lock/v2",
  "id": "mode-test-lock",
  "platforms": [
    {"os": "linux", "arch": "amd64"},
    {"os": "darwin", "arch": "arm64"},
    {"os": "windows", "arch": "amd64"}
  ],
  "budget": {
    "context_tokens": 2048,
    "memory_mib": 256,
    "workers": 1
  },
  "components": [
    {
      "id": "mcp-service",
      "version": "1.0.0",
      "digest": "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
      "source": "pkg/mcp",
      "provider": "mcp",
      "provides": ["ping"]
    }
  ]
}`
		if err := os.WriteFile(lockPath, []byte(lockJSON), 0o600); err != nil {
			t.Fatalf("write lock: %v", err)
		}
		plan, err := resolveMode([]string{"--mode", "all-in-one", "--lock", lockPath, "--dry-run"})
		if err != nil {
			t.Fatalf("resolveMode: %v", err)
		}
		var out, errOut bytes.Buffer
		if err := launchUp(upExecIO{Stdout: &out, Stderr: &errOut}, plan); err != nil {
			t.Fatalf("launchUp all-in-one dry-run: %v (stderr=%s)", err, errOut.String())
		}
		var topo allinone.TopologySpec
		if err := json.Unmarshal(out.Bytes(), &topo); err != nil {
			t.Fatalf("unmarshal all-in-one topology: %v\noutput=%s", err, out.String())
		}
		if topo.LockID != "mode-test-lock" {
			t.Fatalf("topo.LockID = %q, want mode-test-lock", topo.LockID)
		}
	})
}

func TestUpHelpCoversAllThreeModes(t *testing.T) {
	var upBuf, usageBuf bytes.Buffer
	printUpHelp(&upBuf)
	usageUp(&usageBuf)

	for _, tc := range []struct {
		name string
		text string
	}{
		{name: "printUpHelp", text: upBuf.String()},
		{name: "usageUp", text: usageBuf.String()},
	} {
		for _, want := range []string{"--mode", "turnkey", "all-in-one", "serve"} {
			if !strings.Contains(tc.text, want) {
				t.Errorf("%s missing %q:\n%s", tc.name, want, tc.text)
			}
		}
	}
}
