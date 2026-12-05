package sandbox_test

import (
	"context"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	isandbox "github.com/anthony-chaudhary/fak/internal/sandbox"
	"github.com/anthony-chaudhary/fak/pkg/sandbox"
)

func TestRegisterBuiltinsIdempotent(t *testing.T) {
	sandbox.RegisterBuiltins()
	first := isandbox.ListProviders()
	sandbox.RegisterBuiltins()
	second := isandbox.ListProviders()

	if len(first) != len(second) {
		t.Fatalf("provider count changed across repeated RegisterBuiltins: %d vs %d", len(first), len(second))
	}
	want := map[string]bool{
		"l1_native_os": false,
		"runsc":        false,
		"wazero_wasi":  false,
	}
	for i, p := range second {
		if i > 0 && second[i-1].Name() > p.Name() {
			t.Fatalf("providers not sorted: %q before %q", second[i-1].Name(), p.Name())
		}
		if _, ok := want[p.Name()]; ok {
			want[p.Name()] = true
		}
	}
	for name, seen := range want {
		if !seen {
			t.Fatalf("expected builtin provider %q to be registered", name)
		}
	}
}

func TestResolveTierStrict(t *testing.T) {
	t.Run("off", func(t *testing.T) {
		tier, enabled, err := sandbox.ResolveTierStrict("off")
		if err != nil {
			t.Fatalf("unexpected error for off: %v", err)
		}
		if enabled || tier != "" {
			t.Fatalf("expected disabled empty tier for off, got (%q, %v)", tier, enabled)
		}
	})

	t.Run("auto_and_empty", func(t *testing.T) {
		for _, in := range []string{"auto", ""} {
			tier, enabled, err := sandbox.ResolveTierStrict(in)
			if err != nil {
				t.Fatalf("ResolveTierStrict(%q) failed: %v", in, err)
			}
			if !enabled || !tier.Valid() {
				t.Fatalf("ResolveTierStrict(%q) returned invalid result (%q, %v)", in, tier, enabled)
			}
		}
	})

	t.Run("explicit_l1_and_wasi", func(t *testing.T) {
		tier, enabled, err := sandbox.ResolveTierStrict("l1")
		if err != nil || !enabled || tier != sandbox.TierL1NativeOS {
			t.Fatalf("ResolveTierStrict(l1) = (%q, %v, %v)", tier, enabled, err)
		}
		tier, enabled, err = sandbox.ResolveTierStrict("wasi")
		if err != nil || !enabled || tier != sandbox.TierL0Wasm {
			t.Fatalf("ResolveTierStrict(wasi) = (%q, %v, %v)", tier, enabled, err)
		}
	})

	t.Run("unknown_fails_closed", func(t *testing.T) {
		_, enabled, err := sandbox.ResolveTierStrict("nonexistent-tier")
		if err == nil || enabled {
			t.Fatalf("expected error for unknown tier, got enabled=%v err=%v", enabled, err)
		}
		if !isandbox.IsSandboxError(err, isandbox.ErrSandboxUnavailable) {
			t.Fatalf("expected SANDBOX_UNAVAILABLE, got %v", err)
		}
	})

	t.Run("runsc_fail_closed_when_unavailable", func(t *testing.T) {
		rep := sandbox.Probe()
		tier, enabled, err := sandbox.ResolveTierStrict("runsc")
		if rep.Runsc.Available {
			if err != nil || !enabled || tier != sandbox.TierL2Virtual {
				t.Fatalf("expected TierL2Virtual when runsc available, got (%q, %v, %v)", tier, enabled, err)
			}
			return
		}
		if err == nil || enabled {
			t.Fatalf("expected fail-closed error when runsc unavailable, got (%q, %v, %v)", tier, enabled, err)
		}
		if !isandbox.IsSandboxError(err, isandbox.ErrSandboxUnavailable) {
			t.Fatalf("expected SANDBOX_UNAVAILABLE, got %v", err)
		}
	})
}

func TestProbeExplicitReasons(t *testing.T) {
	rep := sandbox.Probe()
	if rep.GOOS != runtime.GOOS || rep.GOARCH != runtime.GOARCH {
		t.Fatalf("unexpected platform %s/%s", rep.GOOS, rep.GOARCH)
	}
	if !rep.Runsc.Available && rep.Runsc.Reason == "" {
		t.Fatalf("Runsc unavailable without Reason")
	}
	if !rep.UserNS.Available && rep.UserNS.Reason == "" {
		t.Fatalf("UserNS unavailable without Reason")
	}
	if !rep.Landlock.Available && rep.Landlock.Reason == "" {
		t.Fatalf("Landlock unavailable without Reason")
	}
	if !rep.KVM.Available && rep.KVM.Reason == "" {
		t.Fatalf("KVM unavailable without Reason")
	}
	if !rep.Bwrap.Available && rep.Bwrap.Reason == "" {
		t.Fatalf("Bwrap unavailable without Reason")
	}
	if !rep.L1.Available && rep.L1.Reason == "" {
		t.Fatalf("L1 unavailable without Reason")
	}
	if !rep.Wazero.Available && rep.Wazero.Reason == "" {
		t.Fatalf("Wazero unavailable without Reason")
	}
	if runtime.GOOS != "linux" {
		if rep.UserNS.Reason != "not-linux" || rep.Landlock.Reason != "not-linux" || rep.KVM.Reason != "not-linux" || rep.Bwrap.Reason != "not-linux" {
			t.Fatalf("expected not-linux reasons on %s, got userns=%q landlock=%q kvm=%q bwrap=%q",
				runtime.GOOS, rep.UserNS.Reason, rep.Landlock.Reason, rep.KVM.Reason, rep.Bwrap.Reason)
		}
	}
	if len(rep.Providers) < 3 {
		t.Fatalf("expected at least 3 registered providers, got %d", len(rep.Providers))
	}
}

func TestNewWorkspaceL1(t *testing.T) {
	ctx := context.Background()
	ws := t.TempDir()

	t.Run("default_network_and_run", func(t *testing.T) {
		inst, err := sandbox.NewWorkspace(ctx, sandbox.Spec{
			Tier:         sandbox.TierL1NativeOS,
			WorkspaceDir: ws,
		})
		if err != nil {
			t.Fatalf("NewWorkspace failed: %v", err)
		}
		defer inst.Close()

		if inst.Spec().Network != sandbox.EgressBlocked {
			t.Fatalf("expected default network %q, got %q", sandbox.EgressBlocked, inst.Spec().Network)
		}

		res, err := inst.Run(ctx, []string{"echo", "sandbox-ok"}, nil)
		if err != nil {
			t.Fatalf("Run failed: %v", err)
		}
		if res.ExitCode != 0 {
			t.Fatalf("expected exit 0, got %d (stderr: %q)", res.ExitCode, string(res.Stderr))
		}
		if !strings.Contains(string(res.Stdout), "sandbox-ok") {
			t.Fatalf("expected stdout to contain sandbox-ok, got %q", string(res.Stdout))
		}
	})

	t.Run("router_only_requires_endpoint", func(t *testing.T) {
		_, err := sandbox.NewWorkspace(ctx, sandbox.Spec{
			Tier:         sandbox.TierL1NativeOS,
			WorkspaceDir: ws,
			Network:      sandbox.EgressRouterOnly,
		})
		if err == nil {
			t.Fatalf("expected error when router_endpoint is empty under router-only network")
		}
	})

	t.Run("router_only_with_endpoint_and_mounts", func(t *testing.T) {
		inst, err := sandbox.NewWorkspace(ctx, sandbox.Spec{
			Tier:           sandbox.TierL1NativeOS,
			WorkspaceDir:   ws,
			Network:        sandbox.EgressRouterOnly,
			RouterEndpoint: "http://127.0.0.1:8080",
			AllowHosts:     []string{"api.example.com"},
			OutboxDir:      filepath.Join(ws, "outbox"),
			OutboxBaseRef:  "HEAD",
			Mounts: []sandbox.Mount{
				{Source: ws, Destination: "/workspace", ReadOnly: false},
			},
		})
		if err != nil {
			t.Fatalf("NewWorkspace with router-only failed: %v", err)
		}
		defer inst.Close()

		got := inst.Spec()
		if got.RouterEndpoint != "http://127.0.0.1:8080" || len(got.Mounts) != 1 || got.OutboxBaseRef != "HEAD" {
			t.Fatalf("unexpected spec preserved: %+v", got)
		}
	})
}

func TestPolicyValidation(t *testing.T) {
	t.Run("valid_json_and_file", func(t *testing.T) {
		raw := `{
			"schema": "fak.sandbox-policy/1",
			"fs_write_allow": ["/workspace"],
			"fs_read_deny": ["/etc/shadow"],
			"network_allow_domains": ["api.openai.com", "github.com"]
		}`
		p, err := sandbox.ParsePolicy([]byte(raw))
		if err != nil {
			t.Fatalf("ParsePolicy failed: %v", err)
		}
		if p.Schema != sandbox.PolicySchemaV1 || len(p.FSWriteAllow) != 1 || len(p.FSReadDeny) != 1 || len(p.NetworkAllowDomains) != 2 {
			t.Fatalf("unexpected parsed policy: %+v", p)
		}

		path := filepath.Join(t.TempDir(), "policy.json")
		if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
			t.Fatalf("WriteFile failed: %v", err)
		}
		loaded, err := sandbox.LoadPolicyFile(path)
		if err != nil {
			t.Fatalf("LoadPolicyFile failed: %v", err)
		}
		if loaded.Schema != sandbox.PolicySchemaV1 {
			t.Fatalf("unexpected loaded schema: %q", loaded.Schema)
		}
	})

	t.Run("invalid_schema", func(t *testing.T) {
		_, err := sandbox.ParsePolicy([]byte(`{"schema":"fak.sandbox-policy/99"}`))
		if err == nil {
			t.Fatalf("expected error for invalid schema")
		}
	})

	t.Run("unknown_field", func(t *testing.T) {
		_, err := sandbox.ParsePolicy([]byte(`{"schema":"fak.sandbox-policy/1","extra":true}`))
		if err == nil {
			t.Fatalf("expected error for unknown field")
		}
	})

	t.Run("empty_path_rejected", func(t *testing.T) {
		_, err := sandbox.ParsePolicy([]byte(`{"schema":"fak.sandbox-policy/1","fs_write_allow":["   "]}`))
		if err == nil {
			t.Fatalf("expected error for blank fs_write_allow entry")
		}
		_, err = sandbox.ParsePolicy([]byte(`{"schema":"fak.sandbox-policy/1","fs_read_deny":[""]}`))
		if err == nil {
			t.Fatalf("expected error for blank fs_read_deny entry")
		}
	})

	t.Run("url_in_domain_rejected", func(t *testing.T) {
		_, err := sandbox.ParsePolicy([]byte(`{"schema":"fak.sandbox-policy/1","network_allow_domains":["https://example.com"]}`))
		if err == nil {
			t.Fatalf("expected error for URL in network_allow_domains")
		}
	})
}
