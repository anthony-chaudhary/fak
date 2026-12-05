package oci

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/sandbox"
)

const (
	ProviderName    = "runsc"
	PlatformSystrap = "systrap"
	PlatformPtrace  = "ptrace"
)

type RunscProvider struct {
	name        string
	lookPath    func(string) (string, error)
	runner      func(ctx context.Context, cmd *exec.Cmd) error
	usernsCheck func() error
	gitRunner   GitRunner
}

func NewRunscProvider() *RunscProvider {
	return &RunscProvider{
		name:     ProviderName,
		lookPath: exec.LookPath,
	}
}

func NewRunscProviderWithLookPath(lp func(string) (string, error)) *RunscProvider {
	if lp == nil {
		lp = exec.LookPath
	}
	return &RunscProvider{
		name:     ProviderName,
		lookPath: lp,
	}
}

func (p *RunscProvider) Name() string {
	return p.name
}

func (p *RunscProvider) Tier() sandbox.Tier {
	return sandbox.TierL2Virtual
}

func (p *RunscProvider) Available() bool {
	lp := p.lookPath
	if lp == nil {
		lp = exec.LookPath
	}
	_, err := lp(ProviderName)
	return err == nil
}

func (p *RunscProvider) Create(ctx context.Context, spec sandbox.Spec) (sandbox.Instance, error) {
	if !p.Available() {
		return nil, sandbox.NewSandboxError(
			sandbox.ErrSandboxUnavailable,
			"runsc binary not found on host; gVisor L2 virtual sandbox unavailable",
		)
	}
	check := p.usernsCheck
	if check == nil {
		check = checkUsernsRestriction
	}
	if err := check(); err != nil {
		return nil, err
	}
	if err := spec.Validate(); err != nil {
		return nil, err
	}
	if spec.EgressPolicy == sandbox.EgressRouterOnly && strings.TrimSpace(spec.RouterEndpoint) == "" {
		return nil, sandbox.NewSandboxError(
			sandbox.ErrEgressBlocked,
			"router-only egress requires non-empty router_endpoint",
		)
	}
	inst, err := newRunscInstance(spec, p.lookPath, p.runner)
	if err != nil {
		return nil, err
	}
	inst.gitRunner = p.gitRunner
	return inst, nil
}

func checkUsernsRestrictionFromPath(path string) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	if strings.TrimSpace(string(data)) == "1" {
		return sandbox.NewSandboxError(
			sandbox.ErrSandboxUnavailable,
			"userns-restricted: kernel.apparmor_restrict_unprivileged_userns=1",
		)
	}
	return nil
}

type RunscInstance struct {
	mu              sync.Mutex
	spec            sandbox.Spec
	lookPath        func(string) (string, error)
	runner          func(ctx context.Context, cmd *exec.Cmd) error
	gitRunner       GitRunner
	egressAllowlist []string
	memEnforceOps   MemEnforceOps
	platform        string
	closed          bool
}

func (inst *RunscInstance) SetEgressAllowlist(hosts []string) {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	inst.egressAllowlist = append([]string(nil), hosts...)
}

func (inst *RunscInstance) SetGitRunner(r GitRunner) {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	inst.gitRunner = r
}

func (inst *RunscInstance) Platform() string {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	return inst.platform
}

func newRunscInstance(spec sandbox.Spec, lp func(string) (string, error), runner func(context.Context, *exec.Cmd) error) (*RunscInstance, error) {
	if lp == nil {
		lp = exec.LookPath
	}
	return &RunscInstance{
		spec:     spec,
		lookPath: lp,
		runner:   runner,
	}, nil
}

func (inst *RunscInstance) Spec() sandbox.Spec {
	return inst.spec
}

func (inst *RunscInstance) Reset(ctx context.Context) error {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	if inst.closed {
		return errors.New("runsc sandbox instance is closed")
	}
	return nil
}

func (inst *RunscInstance) Close() error {
	inst.mu.Lock()
	defer inst.mu.Unlock()
	inst.closed = true
	return nil
}

func (inst *RunscInstance) Execute(ctx context.Context, req sandbox.ExecutionRequest) (sandbox.ExecutionResult, error) {
	startTime := time.Now()

	inst.mu.Lock()
	if inst.closed {
		inst.mu.Unlock()
		return sandbox.ExecutionResult{}, errors.New("runsc sandbox instance is closed")
	}
	allowlist := append([]string(nil), inst.egressAllowlist...)
	memOps := inst.memEnforceOps
	gitRunner := inst.gitRunner
	inst.mu.Unlock()

	if len(inst.spec.AllowHosts) > 0 {
		allowlist = append(allowlist, inst.spec.AllowHosts...)
	}

	if inst.spec.EgressPolicy == sandbox.EgressRouterOnly {
		endpoint := strings.TrimSpace(inst.spec.RouterEndpoint)
		if endpoint == "" {
			err := sandbox.NewSandboxError(
				sandbox.ErrEgressBlocked,
				"router-only egress requires non-empty router_endpoint",
			)
			durationMS := time.Since(startTime).Milliseconds()
			return sandbox.NewExecutionResult(1, nil, []byte(err.Error()+"\n"), inst.spec.WorkspaceDir, durationMS, 0, 0), err
		}
		baseEnv := seedRequestEnv(req.Env, inst.spec.Env)
		baseEnv = append(baseEnv, "FAK_ROUTER_ENDPOINT="+endpoint)
		routerHost, routerPorts := parseRouterEndpoint(endpoint)
		if routerHost != "" {
			if ln, lerr := net.Listen("tcp", "127.0.0.1:0"); lerr == nil {
				proxyCtx, proxyCancel := context.WithCancel(ctx)
				defer proxyCancel()
				proxy := NewEgressProxy(EgressProxyConfig{
					Allow: []string{routerHost},
					Ports: routerPorts,
				})
				go func() { _ = proxy.Serve(proxyCtx, ln) }()
				proxyURL := "http://" + ln.Addr().String()
				baseEnv = append(baseEnv,
					"HTTP_PROXY="+proxyURL,
					"HTTPS_PROXY="+proxyURL,
					"http_proxy="+proxyURL,
					"https_proxy="+proxyURL,
				)
			}
		}
		req.Env = baseEnv
	} else if inst.spec.EgressPolicy == sandbox.EgressAllowlist && len(allowlist) > 0 {
		if ln, lerr := net.Listen("tcp", "127.0.0.1:0"); lerr == nil {
			proxyCtx, proxyCancel := context.WithCancel(ctx)
			defer proxyCancel()
			proxy := NewEgressProxy(EgressProxyConfig{Allow: allowlist})
			go func() { _ = proxy.Serve(proxyCtx, ln) }()
			proxyURL := "http://" + ln.Addr().String()
			baseEnv := seedRequestEnv(req.Env, inst.spec.Env)
			req.Env = append(baseEnv,
				"HTTP_PROXY="+proxyURL,
				"HTTPS_PROXY="+proxyURL,
				"http_proxy="+proxyURL,
				"https_proxy="+proxyURL,
			)
		}
	}

	bundleDir, err := os.MkdirTemp("", "fak-runsc-bundle-*")
	if err != nil {
		durationMS := time.Since(startTime).Milliseconds()
		return sandbox.NewExecutionResult(1, nil, []byte(err.Error()+"\n"), inst.spec.WorkspaceDir, durationMS, 0, 0), err
	}
	defer func() {
		_ = os.RemoveAll(bundleDir)
	}()

	if err := GenerateBundle(inst.spec, req, bundleDir); err != nil {
		durationMS := time.Since(startTime).Milliseconds()
		return sandbox.NewExecutionResult(1, nil, []byte(err.Error()+"\n"), inst.spec.WorkspaceDir, durationMS, 0, 0), err
	}

	timeout := time.Duration(inst.spec.TimeoutMS) * time.Millisecond
	if req.TimeoutMS > 0 {
		reqTimeout := time.Duration(req.TimeoutMS) * time.Millisecond
		if timeout == 0 || reqTimeout < timeout {
			timeout = reqTimeout
		}
	}
	runCtx := ctx
	if timeout > 0 {
		var cancel context.CancelFunc
		runCtx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}

	runscBin := ProviderName
	if inst.lookPath != nil {
		if resolved, err := inst.lookPath(ProviderName); err == nil {
			runscBin = resolved
		}
	}

	containerID := fmt.Sprintf("fak-runsc-%d-%d", os.Getpid(), time.Now().UnixNano())

	var upperDir string
	if inst.spec.WritableDiskCapBytes > 0 {
		upperDir = filepath.Join(bundleDir, "upper")
		if err := os.MkdirAll(upperDir, 0o755); err != nil {
			durationMS := time.Since(startTime).Milliseconds()
			return sandbox.NewExecutionResult(1, nil, []byte(err.Error()+"\n"), inst.spec.WorkspaceDir, durationMS, 0, 0), err
		}
	}

	chosenPlatform := PlatformSystrap
	fallbackFromSystrap := false

	runOnce := func(cid, platform string) (bytes.Buffer, bytes.Buffer, int64, error) {
		args := buildRunscArgsWithPlatform(inst.spec, bundleDir, upperDir, cid, platform)
		cmd := exec.CommandContext(runCtx, runscBin, args...)
		cmd.Dir = bundleDir
		if len(req.Stdin) > 0 {
			cmd.Stdin = bytes.NewReader(req.Stdin)
		}
		var outBuf, errBuf bytes.Buffer
		cmd.Stdout = &outBuf
		cmd.Stderr = &errBuf

		var enforcer *MemEnforcer
		var enforceCancel context.CancelFunc
		var enforceDone chan MemEnforceState
		if inst.spec.MemoryLimitBytes > 0 && (memOps != nil || (runtime.GOOS == "linux" && inst.runner == nil)) {
			enforcer = NewMemEnforcer(MemEnforceSpec{
				ID:          cid,
				ContainerID: cid,
				StateDir:    bundleDir,
				RunscBin:    runscBin,
				RunscFlags:  []string{"--rootless", "--platform=" + platform},
				LimitBytes:  inst.spec.MemoryLimitBytes,
			}, memOps)
			var enforceCtx context.Context
			enforceCtx, enforceCancel = context.WithCancel(runCtx)
			enforceDone = make(chan MemEnforceState, 1)
			go func() {
				enforceDone <- enforcer.Run(enforceCtx)
			}()
		}

		var rErr error
		if inst.runner != nil {
			rErr = inst.runner(runCtx, cmd)
		} else {
			rErr = cmd.Run()
		}

		var peak int64
		if enforceCancel != nil {
			enforceCancel()
			st := <-enforceDone
			peak = st.MemEnforcedPeakBytes
		}
		return outBuf, errBuf, peak, rErr
	}

	stdoutBuf, stderrBuf, peakMemBytes, runErr := runOnce(containerID, chosenPlatform)
	if runErr != nil && isSystrapUnsupported(runErr, stderrBuf.String()) {
		chosenPlatform = PlatformPtrace
		fallbackFromSystrap = true
		stdoutBuf, stderrBuf, peakMemBytes, runErr = runOnce(containerID+"-ptrace", chosenPlatform)
	}

	inst.mu.Lock()
	inst.platform = chosenPlatform
	inst.mu.Unlock()

	var audits []sandbox.Audit
	nowMS := time.Now().UnixMilli()
	if fallbackFromSystrap {
		audits = append(audits, sandbox.Audit{
			TimestampMS: nowMS,
			Type:        "runsc_platform_fallback",
			Message:     "systrap->ptrace",
		})
	}
	audits = append(audits, sandbox.Audit{
		TimestampMS: nowMS,
		Type:        "runsc_platform",
		Message:     chosenPlatform,
	})

	if runErr == nil && strings.TrimSpace(inst.spec.OutboxDir) != "" {
		if _, outboxErr := EmitOutbox(ctx, inst.spec.WorkspaceDir, inst.spec.OutboxDir, inst.spec.OutboxBaseRef, gitRunner); outboxErr != nil {
			durationMS := time.Since(startTime).Milliseconds()
			res := sandbox.NewExecutionResult(
				1,
				stdoutBuf.Bytes(),
				append(stderrBuf.Bytes(), []byte(outboxErr.Error()+"\n")...),
				inst.spec.WorkspaceDir,
				durationMS,
				0,
				peakMemBytes,
			)
			res.Audits = audits
			return res, outboxErr
		}
		audits = append(audits, sandbox.Audit{
			TimestampMS: time.Now().UnixMilli(),
			Type:        "outbox_emitted",
			Message:     inst.spec.OutboxDir,
		})
	}

	durationMS := time.Since(startTime).Milliseconds()

	exitCode := 0
	if runErr != nil {
		exitCode = -1
		var ee *exec.ExitError
		if errors.As(runErr, &ee) {
			exitCode = ee.ExitCode()
		}
	}

	res := sandbox.NewExecutionResult(
		exitCode,
		stdoutBuf.Bytes(),
		stderrBuf.Bytes(),
		inst.spec.WorkspaceDir,
		durationMS,
		0,
		peakMemBytes,
	)
	res.Audits = audits

	return res, runErr
}

func seedRequestEnv(reqEnv, specEnv []string) []string {
	if len(reqEnv) > 0 {
		return append([]string(nil), reqEnv...)
	}
	if len(specEnv) > 0 {
		return append([]string(nil), specEnv...)
	}
	return []string{
		"PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
		"TERM=xterm",
		"HOME=/workspace",
		"FAK_SANDBOX=1",
	}
}

func parseRouterEndpoint(endpoint string) (string, []int) {
	ep := strings.TrimSpace(endpoint)
	if ep == "" {
		return "", nil
	}
	if strings.Contains(ep, "://") {
		u, err := url.Parse(ep)
		if err != nil {
			return "", nil
		}
		host := u.Hostname()
		if pStr := u.Port(); pStr != "" {
			if p, err := strconv.Atoi(pStr); err == nil && p > 0 {
				return host, []int{p}
			}
		}
		if strings.EqualFold(u.Scheme, "https") {
			return host, []int{443}
		}
		if strings.EqualFold(u.Scheme, "http") {
			return host, []int{80}
		}
		return host, nil
	}
	if h, pStr, err := net.SplitHostPort(ep); err == nil {
		if p, perr := strconv.Atoi(pStr); perr == nil && p > 0 {
			return strings.Trim(h, "[]"), []int{p}
		}
		return strings.Trim(h, "[]"), nil
	}
	return strings.Trim(ep, "[]"), nil
}

func isSystrapUnsupported(err error, stderr string) bool {
	combined := strings.ToLower(stderr)
	if err != nil {
		combined += " " + strings.ToLower(err.Error())
	}
	if strings.Contains(combined, "systrap") {
		for _, tok := range []string{"unsupported", "not supported", "unavailable", "invalid", "not implemented", "disabled", "failed", "error"} {
			if strings.Contains(combined, tok) {
				return true
			}
		}
	}
	if strings.Contains(combined, "platform") && (strings.Contains(combined, "unsupported") || strings.Contains(combined, "not supported")) {
		return true
	}
	return false
}

func formatRunscOverlaySize(capBytes int64) string {
	switch {
	case capBytes%(1<<30) == 0:
		return fmt.Sprintf("%dg", capBytes/(1<<30))
	case capBytes%(1<<20) == 0:
		return fmt.Sprintf("%dm", capBytes/(1<<20))
	case capBytes%(1<<10) == 0:
		return fmt.Sprintf("%dk", capBytes/(1<<10))
	default:
		return fmt.Sprintf("%d", capBytes)
	}
}

func buildRunscArgs(spec sandbox.Spec, bundleDir, upperDir, containerID string) []string {
	return buildRunscArgsWithPlatform(spec, bundleDir, upperDir, containerID, PlatformSystrap)
}

func buildRunscArgsWithPlatform(spec sandbox.Spec, bundleDir, upperDir, containerID, platform string) []string {
	if strings.TrimSpace(platform) == "" {
		platform = PlatformSystrap
	}
	args := []string{"--rootless", "--platform=" + platform, "--network=none"}
	if spec.WritableDiskCapBytes > 0 && upperDir != "" {
		args = append(args, fmt.Sprintf("--overlay2=root:dir=%s,size=%s", upperDir, formatRunscOverlaySize(spec.WritableDiskCapBytes)))
	}
	return append(args, "run", "--bundle", bundleDir, containerID)
}

var (
	_ sandbox.Provider = (*RunscProvider)(nil)
	_ sandbox.Instance = (*RunscInstance)(nil)
)
