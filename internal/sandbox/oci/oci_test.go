package oci

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/sandbox"
)

func TestOCIBundleGeneration(t *testing.T) {
	bundleDir := t.TempDir()
	wsDir := t.TempDir()

	spec := sandbox.Spec{
		Tier:             sandbox.TierL2Virtual,
		WorkspaceDir:     wsDir,
		EgressPolicy:     sandbox.EgressBlocked,
		MemoryLimitBytes: 256 * 1024 * 1024,
		CPULimitPercent:  50,
		ReadOnlyPaths:    []string{"/etc/custom_config"},
		WritablePaths:    []string{"/var/log/app"},
	}
	req := sandbox.ExecutionRequest{
		Command: "python -m script.py --arg1 testval",
	}

	err := GenerateBundle(spec, req, bundleDir)
	if err != nil {
		t.Fatalf("GenerateBundle returned error: %v", err)
	}

	configPath := filepath.Join(bundleDir, "config.json")
	data, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatalf("failed to read config.json: %v", err)
	}

	var ociSpec Spec
	if err := json.Unmarshal(data, &ociSpec); err != nil {
		t.Fatalf("failed to unmarshal config.json into Spec: %v", err)
	}

	if ociSpec.OCIVersion != SpecVersion {
		t.Errorf("OCIVersion = %q, want %q", ociSpec.OCIVersion, SpecVersion)
	}

	if ociSpec.Root == nil {
		t.Fatal("Root is nil")
	}
	if !ociSpec.Root.Readonly {
		t.Errorf("Root.Readonly = false, want true")
	}
	if ociSpec.Root.Path != "rootfs" {
		t.Errorf("Root.Path = %q, want 'rootfs'", ociSpec.Root.Path)
	}

	if ociSpec.Process == nil {
		t.Fatal("Process is nil")
	}
	if ociSpec.Process.Terminal {
		t.Errorf("Process.Terminal = true, want false")
	}
	if ociSpec.Process.User.UID != 1000 || ociSpec.Process.User.GID != 1000 {
		t.Errorf("Process.User = %+v, want UID=1000, GID=1000", ociSpec.Process.User)
	}
	expectedArgs := []string{"python", "-m", "script.py", "--arg1", "testval"}
	if len(ociSpec.Process.Args) != len(expectedArgs) {
		t.Fatalf("Process.Args = %v, want %v", ociSpec.Process.Args, expectedArgs)
	}
	for i, a := range expectedArgs {
		if ociSpec.Process.Args[i] != a {
			t.Errorf("Process.Args[%d] = %q, want %q", i, ociSpec.Process.Args[i], a)
		}
	}
	if ociSpec.Process.Cwd != "/workspace" {
		t.Errorf("Process.Cwd = %q, want '/workspace'", ociSpec.Process.Cwd)
	}

	if ociSpec.Process.Capabilities == nil {
		t.Fatal("Process.Capabilities is nil")
	}
	for _, capName := range ociSpec.Process.Capabilities.Bounding {
		if capName == "CAP_SYS_ADMIN" {
			t.Errorf("bounding capabilities contains CAP_SYS_ADMIN")
		}
	}
	for _, capName := range ociSpec.Process.Capabilities.Effective {
		if capName == "CAP_SYS_ADMIN" {
			t.Errorf("effective capabilities contains CAP_SYS_ADMIN")
		}
	}
	for _, capName := range ociSpec.Process.Capabilities.Permitted {
		if capName == "CAP_SYS_ADMIN" {
			t.Errorf("permitted capabilities contains CAP_SYS_ADMIN")
		}
	}
	if len(ociSpec.Process.Capabilities.Bounding) == 0 {
		t.Errorf("bounding capabilities is empty")
	}

	mountMap := make(map[string]Mount)
	for _, m := range ociSpec.Mounts {
		mountMap[m.Destination] = m
	}

	requiredMounts := []string{"/proc", "/dev/pts", "/dev/shm", "/dev/mqueue", "/sys", "/tmp", "/workspace"}
	for _, rm := range requiredMounts {
		if _, ok := mountMap[rm]; !ok {
			t.Errorf("missing required mount destination: %q", rm)
		}
	}

	wsMount, ok := mountMap["/workspace"]
	if !ok {
		t.Fatal("missing /workspace mount")
	}
	if wsMount.Source != filepath.Clean(wsDir) {
		t.Errorf("workspace mount source = %q, want %q", wsMount.Source, filepath.Clean(wsDir))
	}
	if !slices.Contains(wsMount.Options, "rbind") {
		t.Errorf("workspace mount options missing 'rbind': %v", wsMount.Options)
	}

	roMount, ok := mountMap["/etc/custom_config"]
	if !ok {
		t.Errorf("missing read-only mount /etc/custom_config")
	} else if !slices.Contains(roMount.Options, "ro") {
		t.Errorf("/etc/custom_config mount missing 'ro' option: %v", roMount.Options)
	}

	wpMount, ok := mountMap["/var/log/app"]
	if !ok {
		t.Errorf("missing writable tmpfs mount /var/log/app")
	} else if wpMount.Type != "tmpfs" {
		t.Errorf("/var/log/app mount type = %q, want 'tmpfs'", wpMount.Type)
	}

	if ociSpec.Linux == nil {
		t.Fatal("Linux configuration is nil")
	}
	nsMap := make(map[string]bool)
	for _, ns := range ociSpec.Linux.Namespaces {
		nsMap[ns.Type] = true
	}
	for _, reqNS := range []string{"pid", "network", "ipc", "uts", "mount", "user"} {
		if !nsMap[reqNS] {
			t.Errorf("missing linux namespace: %q", reqNS)
		}
	}

	if ociSpec.Linux.Resources == nil || ociSpec.Linux.Resources.Memory == nil {
		t.Fatal("Linux.Resources.Memory is nil")
	}
	if ociSpec.Linux.Resources.Memory.Limit == nil || *ociSpec.Linux.Resources.Memory.Limit != 256*1024*1024 {
		t.Errorf("memory limit = %v, want %d", ociSpec.Linux.Resources.Memory.Limit, 256*1024*1024)
	}

	rootfsDir := filepath.Join(bundleDir, "rootfs")
	for _, sub := range []string{"proc", "dev/pts", "dev/shm", "dev/mqueue", "sys", "tmp", "workspace"} {
		path := filepath.Join(rootfsDir, sub)
		if fi, err := os.Stat(path); err != nil || !fi.IsDir() {
			t.Errorf("expected rootfs mount point directory %q to exist", sub)
		}
	}
}

func TestRunscProviderNoAutoRegistration(t *testing.T) {
	if _, ok := sandbox.GetProvider("runsc"); ok {
		t.Fatal("runsc provider must not self-register via init()")
	}

	reg := sandbox.NewRegistry()
	p := NewRunscProvider()
	reg.RegisterProvider(p)

	got, ok := reg.GetProvider("runsc")
	if !ok {
		t.Fatal("runsc provider not found after explicit registration")
	}
	if got.Name() != "runsc" {
		t.Errorf("provider Name = %q, want 'runsc'", got.Name())
	}
	if got.Tier() != sandbox.TierL2Virtual {
		t.Errorf("provider Tier = %q, want %q", got.Tier(), sandbox.TierL2Virtual)
	}
}

func TestRunscProvider(t *testing.T) {
	spec := sandbox.Spec{
		Tier:         sandbox.TierL2Virtual,
		WorkspaceDir: t.TempDir(),
		EgressPolicy: sandbox.EgressBlocked,
	}

	absentProvider := NewRunscProviderWithLookPath(func(name string) (string, error) {
		return "", errors.New("executable file not found in %PATH%")
	})
	if absentProvider.Available() {
		t.Errorf("Available() = true for absent runsc, want false")
	}

	_, err := absentProvider.Create(context.Background(), spec)
	if err == nil {
		t.Fatal("Create() succeeded when runsc is absent, want error")
	}
	if !sandbox.IsSandboxError(err, sandbox.ErrSandboxUnavailable) {
		t.Fatalf("Create() error = %v, want token %q", err, sandbox.ErrSandboxUnavailable)
	}

	l1Provider, err := sandbox.DefaultRegistry().ResolveTier(sandbox.TierL1NativeOS)
	if err != nil {
		t.Fatalf("failed to step down to TierL1NativeOS: %v", err)
	}
	if !l1Provider.Available() {
		t.Fatal("L1 native OS provider should be available")
	}

	presentProvider := &RunscProvider{
		name:        ProviderName,
		lookPath:    func(name string) (string, error) { return "/usr/bin/runsc", nil },
		usernsCheck: func() error { return nil },
	}
	if !presentProvider.Available() {
		t.Errorf("Available() = false for present runsc, want true")
	}

	inst, err := presentProvider.Create(context.Background(), spec)
	if err != nil {
		t.Fatalf("Create() error with present runsc: %v", err)
	}
	defer inst.Close()

	if inst.Spec().Tier != sandbox.TierL2Virtual {
		t.Errorf("instance Tier = %q, want %q", inst.Spec().Tier, sandbox.TierL2Virtual)
	}
}

func TestSpecV2MountsReadOnlyEnforcement(t *testing.T) {
	wsDir := t.TempDir()
	extraSrc := t.TempDir()
	spec := sandbox.Spec{
		Tier:         sandbox.TierL2Virtual,
		WorkspaceDir: wsDir,
		EgressPolicy: sandbox.EgressBlocked,
		Mounts: []sandbox.Mount{
			{Source: extraSrc, Destination: "/data/input", ReadOnly: false},
		},
	}

	ociSpec := BuildSpec(spec, sandbox.ExecutionRequest{Command: "true"}, t.TempDir())
	rwBindCount := 0
	var foundExtra bool
	for _, m := range ociSpec.Mounts {
		if m.Type != "bind" {
			continue
		}
		if slices.Contains(m.Options, "rw") {
			rwBindCount++
			if m.Destination != "/workspace" {
				t.Errorf("unexpected rw bind mount at %q", m.Destination)
			}
		}
		if m.Destination == "/data/input" {
			foundExtra = true
			if m.Source != filepath.Clean(extraSrc) {
				t.Errorf("extra mount source = %q, want %q", m.Source, filepath.Clean(extraSrc))
			}
			if !slices.Contains(m.Options, "ro") || slices.Contains(m.Options, "rw") {
				t.Errorf("extra mount must be read-only, got options %v", m.Options)
			}
		}
	}
	if rwBindCount != 1 {
		t.Errorf("rw bind mount count = %d, want 1", rwBindCount)
	}
	if !foundExtra {
		t.Fatal("missing /data/input bind mount from spec.Mounts")
	}
}

func TestAlternatesBindMounts(t *testing.T) {
	t.Run("valid_alternates_mounted_ro_at_same_path", func(t *testing.T) {
		wsDir := t.TempDir()
		altObjDir := t.TempDir()
		altFile := filepath.Join(wsDir, ".git", "objects", "info", "alternates")
		if err := os.MkdirAll(filepath.Dir(altFile), 0o755); err != nil {
			t.Fatalf("mkdir: %v", err)
		}
		if err := os.WriteFile(altFile, []byte("# comment\n"+altObjDir+"\n"), 0o644); err != nil {
			t.Fatalf("write alternates: %v", err)
		}

		bundleDir := t.TempDir()
		spec := sandbox.Spec{
			Tier:         sandbox.TierL2Virtual,
			WorkspaceDir: wsDir,
			EgressPolicy: sandbox.EgressBlocked,
		}
		if err := GenerateBundle(spec, sandbox.ExecutionRequest{Command: "true"}, bundleDir); err != nil {
			t.Fatalf("GenerateBundle failed: %v", err)
		}

		data, err := os.ReadFile(filepath.Join(bundleDir, "config.json"))
		if err != nil {
			t.Fatalf("read config.json: %v", err)
		}
		var ociSpec Spec
		if err := json.Unmarshal(data, &ociSpec); err != nil {
			t.Fatalf("unmarshal config.json: %v", err)
		}

		wantClean := filepath.Clean(altObjDir)
		var found bool
		for _, m := range ociSpec.Mounts {
			if m.Source == wantClean && m.Destination == wantClean {
				found = true
				if m.Type != "bind" || !slices.Contains(m.Options, "ro") || slices.Contains(m.Options, "rw") {
					t.Errorf("alternate mount = %+v, want read-only bind", m)
				}
			}
		}
		if !found {
			t.Fatalf("alternate dir %q not found as exact-path mount in %+v", wantClean, ociSpec.Mounts)
		}
	})

	t.Run("relative_alternate_rejected", func(t *testing.T) {
		wsDir := t.TempDir()
		altFile := filepath.Join(wsDir, ".git", "objects", "info", "alternates")
		if err := os.MkdirAll(filepath.Dir(altFile), 0o755); err != nil {
			t.Fatalf("mkdir: %v", err)
		}
		if err := os.WriteFile(altFile, []byte("../shared/objects\n"), 0o644); err != nil {
			t.Fatalf("write alternates: %v", err)
		}

		spec := sandbox.Spec{
			Tier:         sandbox.TierL2Virtual,
			WorkspaceDir: wsDir,
			EgressPolicy: sandbox.EgressBlocked,
		}
		err := GenerateBundle(spec, sandbox.ExecutionRequest{Command: "true"}, t.TempDir())
		if !sandbox.IsSandboxError(err, sandbox.ErrSandboxUnavailable) {
			t.Fatalf("GenerateBundle error = %v, want %q", err, sandbox.ErrSandboxUnavailable)
		}
	})

	t.Run("missing_alternate_dir_rejected", func(t *testing.T) {
		wsDir := t.TempDir()
		missingDir := filepath.Join(t.TempDir(), "does-not-exist")
		altFile := filepath.Join(wsDir, ".git", "objects", "info", "alternates")
		if err := os.MkdirAll(filepath.Dir(altFile), 0o755); err != nil {
			t.Fatalf("mkdir: %v", err)
		}
		if err := os.WriteFile(altFile, []byte(missingDir+"\n"), 0o644); err != nil {
			t.Fatalf("write alternates: %v", err)
		}

		spec := sandbox.Spec{
			Tier:         sandbox.TierL2Virtual,
			WorkspaceDir: wsDir,
			EgressPolicy: sandbox.EgressBlocked,
		}
		err := GenerateBundle(spec, sandbox.ExecutionRequest{Command: "true"}, t.TempDir())
		if !sandbox.IsSandboxError(err, sandbox.ErrSandboxUnavailable) {
			t.Fatalf("GenerateBundle error = %v, want %q", err, sandbox.ErrSandboxUnavailable)
		}
	})
}

func TestRouterOnlyEgress(t *testing.T) {
	t.Run("empty_router_endpoint_fails_closed", func(t *testing.T) {
		p := &RunscProvider{
			name:        ProviderName,
			lookPath:    func(string) (string, error) { return "/usr/bin/runsc", nil },
			usernsCheck: func() error { return nil },
		}
		spec := sandbox.Spec{
			Tier:         sandbox.TierL2Virtual,
			WorkspaceDir: t.TempDir(),
			EgressPolicy: sandbox.EgressRouterOnly,
		}
		if _, err := p.Create(context.Background(), spec); err == nil {
			t.Fatal("Create() succeeded with empty RouterEndpoint, want error")
		}
	})

	t.Run("injects_router_env_and_keeps_network_none", func(t *testing.T) {
		var capturedArgs []string
		var capturedEnv []string
		p := &RunscProvider{
			name:        ProviderName,
			lookPath:    func(string) (string, error) { return "/usr/bin/runsc", nil },
			usernsCheck: func() error { return nil },
			runner: func(_ context.Context, cmd *exec.Cmd) error {
				capturedArgs = append([]string(nil), cmd.Args...)
				raw, err := os.ReadFile(filepath.Join(cmd.Dir, "config.json"))
				if err != nil {
					return err
				}
				var ociSpec Spec
				if err := json.Unmarshal(raw, &ociSpec); err != nil {
					return err
				}
				if ociSpec.Process != nil {
					capturedEnv = append([]string(nil), ociSpec.Process.Env...)
				}
				return nil
			},
		}
		spec := sandbox.Spec{
			Tier:           sandbox.TierL2Virtual,
			WorkspaceDir:   t.TempDir(),
			EgressPolicy:   sandbox.EgressRouterOnly,
			RouterEndpoint: "https://router.example.internal:8443",
		}
		inst, err := p.Create(context.Background(), spec)
		if err != nil {
			t.Fatalf("Create() failed: %v", err)
		}
		defer inst.Close()

		if _, err := inst.Execute(context.Background(), sandbox.ExecutionRequest{Command: "echo ok"}); err != nil {
			t.Fatalf("Execute() failed: %v", err)
		}

		if !slices.Contains(capturedArgs, "--network=none") {
			t.Errorf("runsc args %v missing --network=none", capturedArgs)
		}
		if !slices.Contains(capturedEnv, "FAK_ROUTER_ENDPOINT=https://router.example.internal:8443") {
			t.Errorf("process env %v missing FAK_ROUTER_ENDPOINT", capturedEnv)
		}
		var hasHTTPProxy, hasHTTPSProxy bool
		for _, e := range capturedEnv {
			if strings.HasPrefix(e, "HTTP_PROXY=http://127.0.0.1:") {
				hasHTTPProxy = true
			}
			if strings.HasPrefix(e, "HTTPS_PROXY=http://127.0.0.1:") {
				hasHTTPSProxy = true
			}
		}
		if !hasHTTPProxy || !hasHTTPSProxy {
			t.Errorf("process env %v missing HTTP_PROXY/HTTPS_PROXY", capturedEnv)
		}
	})
}

func TestRunscPlatformDefaultAndFallback(t *testing.T) {
	t.Run("default_systrap", func(t *testing.T) {
		var capturedArgs []string
		p := &RunscProvider{
			name:        ProviderName,
			lookPath:    func(string) (string, error) { return "/usr/bin/runsc", nil },
			usernsCheck: func() error { return nil },
			runner: func(_ context.Context, cmd *exec.Cmd) error {
				capturedArgs = append([]string(nil), cmd.Args...)
				return nil
			},
		}
		inst, err := p.Create(context.Background(), sandbox.Spec{
			Tier:         sandbox.TierL2Virtual,
			WorkspaceDir: t.TempDir(),
			EgressPolicy: sandbox.EgressBlocked,
		})
		if err != nil {
			t.Fatalf("Create() failed: %v", err)
		}
		defer inst.Close()

		res, err := inst.Execute(context.Background(), sandbox.ExecutionRequest{Command: "true"})
		if err != nil {
			t.Fatalf("Execute() failed: %v", err)
		}
		if !slices.Contains(capturedArgs, "--platform=systrap") {
			t.Errorf("args %v missing --platform=systrap", capturedArgs)
		}
		ri := inst.(*RunscInstance)
		if ri.Platform() != PlatformSystrap {
			t.Errorf("Platform() = %q, want %q", ri.Platform(), PlatformSystrap)
		}
		var hasAudit bool
		for _, a := range res.Audits {
			if a.Type == "runsc_platform" && a.Message == PlatformSystrap {
				hasAudit = true
			}
		}
		if !hasAudit {
			t.Errorf("audits %+v missing runsc_platform=%s", res.Audits, PlatformSystrap)
		}
	})

	t.Run("fallback_to_ptrace", func(t *testing.T) {
		var attempts [][]string
		p := &RunscProvider{
			name:        ProviderName,
			lookPath:    func(string) (string, error) { return "/usr/bin/runsc", nil },
			usernsCheck: func() error { return nil },
			runner: func(_ context.Context, cmd *exec.Cmd) error {
				attempts = append(attempts, append([]string(nil), cmd.Args...))
				if slices.Contains(cmd.Args, "--platform=systrap") {
					_, _ = cmd.Stderr.Write([]byte("platform systrap is not supported on this host\n"))
					return errors.New("exit status 1")
				}
				return nil
			},
		}
		inst, err := p.Create(context.Background(), sandbox.Spec{
			Tier:         sandbox.TierL2Virtual,
			WorkspaceDir: t.TempDir(),
			EgressPolicy: sandbox.EgressBlocked,
		})
		if err != nil {
			t.Fatalf("Create() failed: %v", err)
		}
		defer inst.Close()

		res, err := inst.Execute(context.Background(), sandbox.ExecutionRequest{Command: "true"})
		if err != nil {
			t.Fatalf("Execute() failed after fallback: %v", err)
		}
		if len(attempts) != 2 {
			t.Fatalf("attempt count = %d, want 2", len(attempts))
		}
		if !slices.Contains(attempts[0], "--platform=systrap") {
			t.Errorf("first attempt %v missing --platform=systrap", attempts[0])
		}
		if !slices.Contains(attempts[1], "--platform=ptrace") {
			t.Errorf("second attempt %v missing --platform=ptrace", attempts[1])
		}
		ri := inst.(*RunscInstance)
		if ri.Platform() != PlatformPtrace {
			t.Errorf("Platform() = %q, want %q", ri.Platform(), PlatformPtrace)
		}
		var hasPlatform, hasFallback bool
		for _, a := range res.Audits {
			if a.Type == "runsc_platform" && a.Message == PlatformPtrace {
				hasPlatform = true
			}
			if a.Type == "runsc_platform_fallback" {
				hasFallback = true
			}
		}
		if !hasPlatform || !hasFallback {
			t.Errorf("audits %+v missing platform/fallback records", res.Audits)
		}
	})
}

func TestUsernsRestrictedFailClosed(t *testing.T) {
	dir := t.TempDir()
	restrictedPath := filepath.Join(dir, "restricted")
	if err := os.WriteFile(restrictedPath, []byte("1\n"), 0o644); err != nil {
		t.Fatalf("write restricted file: %v", err)
	}
	err := checkUsernsRestrictionFromPath(restrictedPath)
	if !sandbox.IsSandboxError(err, sandbox.ErrSandboxUnavailable) {
		t.Fatalf("checkUsernsRestrictionFromPath(1) = %v, want %q", err, sandbox.ErrSandboxUnavailable)
	}
	if !strings.Contains(err.Error(), "userns-restricted") {
		t.Errorf("error %q missing userns-restricted reason", err.Error())
	}

	allowedPath := filepath.Join(dir, "allowed")
	if err := os.WriteFile(allowedPath, []byte("0\n"), 0o644); err != nil {
		t.Fatalf("write allowed file: %v", err)
	}
	if err := checkUsernsRestrictionFromPath(allowedPath); err != nil {
		t.Fatalf("checkUsernsRestrictionFromPath(0) = %v, want nil", err)
	}

	p := &RunscProvider{
		name:     ProviderName,
		lookPath: func(string) (string, error) { return "/usr/bin/runsc", nil },
		usernsCheck: func() error {
			return checkUsernsRestrictionFromPath(restrictedPath)
		},
	}
	_, createErr := p.Create(context.Background(), sandbox.Spec{
		Tier:         sandbox.TierL2Virtual,
		WorkspaceDir: t.TempDir(),
		EgressPolicy: sandbox.EgressBlocked,
	})
	if !sandbox.IsSandboxError(createErr, sandbox.ErrSandboxUnavailable) {
		t.Fatalf("Create() error = %v, want %q", createErr, sandbox.ErrSandboxUnavailable)
	}
}

func TestOutboxEmission(t *testing.T) {
	wsDir := t.TempDir()
	outboxDir := filepath.Join(t.TempDir(), "outbox")
	var gitCalls [][]string
	fakeGit := func(_ context.Context, _ string, args ...string) ([]byte, error) {
		gitCalls = append(gitCalls, append([]string(nil), args...))
		switch {
		case len(args) >= 2 && args[0] == "rev-parse" && args[1] == "HEAD":
			return []byte("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\n"), nil
		case len(args) >= 2 && args[0] == "rev-parse" && args[1] == "origin/main":
			return []byte("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n"), nil
		case len(args) >= 2 && args[0] == "diff" && args[1] == "--name-only":
			return []byte("a.go\ndir/b.go\n"), nil
		case len(args) >= 4 && args[0] == "bundle" && args[1] == "create":
			return nil, os.WriteFile(args[2], []byte("fake-bundle-bytes"), 0o644)
		default:
			return nil, errors.New("unexpected git args: " + strings.Join(args, " "))
		}
	}

	p := &RunscProvider{
		name:        ProviderName,
		lookPath:    func(string) (string, error) { return "/usr/bin/runsc", nil },
		usernsCheck: func() error { return nil },
		runner:      func(_ context.Context, _ *exec.Cmd) error { return nil },
		gitRunner:   fakeGit,
	}
	inst, err := p.Create(context.Background(), sandbox.Spec{
		Tier:          sandbox.TierL2Virtual,
		WorkspaceDir:  wsDir,
		EgressPolicy:  sandbox.EgressBlocked,
		OutboxDir:     outboxDir,
		OutboxBaseRef: "origin/main",
	})
	if err != nil {
		t.Fatalf("Create() failed: %v", err)
	}
	defer inst.Close()

	res, err := inst.Execute(context.Background(), sandbox.ExecutionRequest{Command: "true"})
	if err != nil {
		t.Fatalf("Execute() failed: %v", err)
	}

	bundleBytes, err := os.ReadFile(filepath.Join(outboxDir, "workspace.bundle"))
	if err != nil {
		t.Fatalf("read workspace.bundle: %v", err)
	}
	if string(bundleBytes) != "fake-bundle-bytes" {
		t.Errorf("workspace.bundle = %q, want fake-bundle-bytes", string(bundleBytes))
	}

	rawManifest, err := os.ReadFile(filepath.Join(outboxDir, "outbox.json"))
	if err != nil {
		t.Fatalf("read outbox.json: %v", err)
	}
	var manifest OutboxManifest
	if err := json.Unmarshal(rawManifest, &manifest); err != nil {
		t.Fatalf("unmarshal outbox.json: %v", err)
	}
	if manifest.Base != "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" {
		t.Errorf("manifest.Base = %q", manifest.Base)
	}
	if manifest.Head != "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" {
		t.Errorf("manifest.Head = %q", manifest.Head)
	}
	if !slices.Equal(manifest.Paths, []string{"a.go", "dir/b.go"}) {
		t.Errorf("manifest.Paths = %v", manifest.Paths)
	}
	if len(gitCalls) != 4 {
		t.Errorf("git call count = %d, want 4", len(gitCalls))
	}
	var hasOutboxAudit bool
	for _, a := range res.Audits {
		if a.Type == "outbox_emitted" && a.Message == outboxDir {
			hasOutboxAudit = true
		}
	}
	if !hasOutboxAudit {
		t.Errorf("audits %+v missing outbox_emitted", res.Audits)
	}
}

func TestRunscProviderOverlayDiskCap(t *testing.T) {
	wsDir := t.TempDir()

	badSpec := sandbox.Spec{
		Tier:                 sandbox.TierL2Virtual,
		WorkspaceDir:         wsDir,
		EgressPolicy:         sandbox.EgressBlocked,
		WritableDiskCapBytes: -1,
	}
	if err := badSpec.Validate(); err == nil {
		t.Fatal("Spec.Validate() accepted negative WritableDiskCapBytes")
	}

	noCapArgs := buildRunscArgs(sandbox.Spec{}, "/tmp/b", "/tmp/b/upper", "cid")
	for _, a := range noCapArgs {
		if strings.HasPrefix(a, "--overlay2=") {
			t.Fatalf("unexpected --overlay2 flag when cap is 0: %v", noCapArgs)
		}
	}

	cases := []struct {
		capBytes int64
		wantSize string
	}{
		{2 << 30, "2g"},
		{512 << 20, "512m"},
		{64 << 10, "64k"},
		{12345, "12345"},
	}
	for _, tc := range cases {
		args := buildRunscArgs(sandbox.Spec{WritableDiskCapBytes: tc.capBytes}, "/tmp/b", "/tmp/b/upper", "cid")
		wantFlag := "--overlay2=root:dir=/tmp/b/upper,size=" + tc.wantSize
		if !slices.Contains(args, wantFlag) {
			t.Errorf("cap=%d: args %v missing %q", tc.capBytes, args, wantFlag)
		}
	}

	var capturedArgs []string
	var upperExists bool
	p := &RunscProvider{
		name:        ProviderName,
		lookPath:    func(string) (string, error) { return "/usr/bin/runsc", nil },
		usernsCheck: func() error { return nil },
		runner: func(_ context.Context, cmd *exec.Cmd) error {
			capturedArgs = append([]string(nil), cmd.Args...)
			upperPath := filepath.Join(cmd.Dir, "upper")
			if fi, err := os.Stat(upperPath); err == nil && fi.IsDir() {
				upperExists = true
			}
			return nil
		},
	}
	spec := sandbox.Spec{
		Tier:                 sandbox.TierL2Virtual,
		WorkspaceDir:         wsDir,
		EgressPolicy:         sandbox.EgressBlocked,
		WritableDiskCapBytes: 1 << 30,
	}
	inst, err := p.Create(context.Background(), spec)
	if err != nil {
		t.Fatalf("Create() failed: %v", err)
	}
	defer inst.Close()

	if _, err := inst.Execute(context.Background(), sandbox.ExecutionRequest{Command: "echo hi"}); err != nil {
		t.Fatalf("Execute() failed: %v", err)
	}
	if !upperExists {
		t.Fatal("expected upper directory to be created inside bundle dir")
	}
	joined := strings.Join(capturedArgs, " ")
	if !strings.Contains(joined, "--overlay2=root:dir=") || !strings.Contains(joined, ",size=1g") {
		t.Fatalf("captured runsc args %v missing expected --overlay2 flag", capturedArgs)
	}
}
