package sandbox

import (
	"context"
	"fmt"
	"strings"
	"sync"

	isandbox "github.com/anthony-chaudhary/fak/internal/sandbox"
	"github.com/anthony-chaudhary/fak/internal/sandbox/oci"
	"github.com/anthony-chaudhary/fak/internal/sandbox/wazero"
)

type Tier = isandbox.Tier

const (
	TierL0Wasm     = isandbox.TierL0Wasm
	TierL1NativeOS = isandbox.TierL1NativeOS
	TierL2Virtual  = isandbox.TierL2Virtual
)

type EgressPolicy = isandbox.EgressPolicy

const (
	EgressBlocked    = isandbox.EgressBlocked
	EgressLoopback   = isandbox.EgressLoopback
	EgressAllowlist  = isandbox.EgressAllowlist
	EgressRouterOnly = isandbox.EgressRouterOnly
)

type Mount = isandbox.Mount

type ExecutionResult = isandbox.ExecutionResult

type Spec struct {
	Tier                 Tier         `json:"tier"`
	WorkspaceDir         string       `json:"workspace_dir"`
	Rootfs               string       `json:"rootfs,omitempty"`
	Mounts               []Mount      `json:"mounts,omitempty"`
	Network              EgressPolicy `json:"network,omitempty"`
	RouterEndpoint       string       `json:"router_endpoint,omitempty"`
	AllowHosts           []string     `json:"allow_hosts,omitempty"`
	OutboxDir            string       `json:"outbox_dir,omitempty"`
	OutboxBaseRef        string       `json:"outbox_base_ref,omitempty"`
	MemoryLimitBytes     int64        `json:"memory_limit_bytes,omitempty"`
	CPULimitPercent      int          `json:"cpu_limit_percent,omitempty"`
	WritableDiskCapBytes int64        `json:"writable_disk_cap_bytes,omitempty"`
	TimeoutMS            int64        `json:"timeout_ms,omitempty"`
	Env                  []string     `json:"env,omitempty"`
	ProtectedEnv         []string     `json:"protected_env,omitempty"`
}

type ProviderStatus struct {
	Name      string `json:"name"`
	Tier      Tier   `json:"tier"`
	Available bool   `json:"available"`
}

type Instance interface {
	Run(ctx context.Context, argv []string, env []string) (ExecutionResult, error)
	Close() error
	Spec() Spec
}

var registerBuiltinsMu sync.Mutex

func RegisterBuiltins() {
	registerBuiltinsMu.Lock()
	defer registerBuiltinsMu.Unlock()
	reg := isandbox.DefaultRegistry()
	isandbox.RegisterDefaultProviders()
	reg.RegisterProvider(oci.NewRunscProvider())
	reg.RegisterProvider(wazero.NewProvider())
}

func NewWorkspace(ctx context.Context, spec Spec) (Instance, error) {
	RegisterBuiltins()
	if spec.Network == "" {
		spec.Network = EgressBlocked
	}
	provider, err := isandbox.DefaultRegistry().ResolveTier(spec.Tier)
	if err != nil {
		return nil, err
	}
	ispec := spec.toInternal()
	if err := ispec.Validate(); err != nil {
		return nil, err
	}
	inst, err := provider.Create(ctx, ispec)
	if err != nil {
		return nil, err
	}
	return &workspaceInstance{
		inst: inst,
		spec: spec,
	}, nil
}

func ResolveTierStrict(tierStr string) (Tier, bool, error) {
	RegisterBuiltins()
	norm := strings.ToLower(strings.TrimSpace(tierStr))
	switch norm {
	case "off":
		return "", false, nil
	case "", "auto":
		reg := isandbox.DefaultRegistry()
		for _, candidate := range []Tier{TierL2Virtual, TierL1NativeOS, TierL0Wasm} {
			if _, err := reg.ResolveTier(candidate); err == nil {
				return candidate, true, nil
			}
		}
		return "", false, isandbox.NewSandboxError(isandbox.ErrSandboxUnavailable, "no sandbox provider available")
	}

	var target Tier
	switch norm {
	case "runsc", "l2", "l2_virtual", "gvisor":
		target = TierL2Virtual
	case "l1", "l1_native_os", "native":
		target = TierL1NativeOS
	case "wasi", "wasm", "wazero", "l0", "l0_wasm":
		target = TierL0Wasm
	default:
		return "", false, isandbox.NewSandboxError(isandbox.ErrSandboxUnavailable, fmt.Sprintf("unknown sandbox tier: %q", tierStr))
	}

	if _, err := isandbox.DefaultRegistry().ResolveTier(target); err != nil {
		return "", false, err
	}
	return target, true, nil
}

func (s Spec) toInternal() isandbox.Spec {
	return isandbox.Spec{
		Tier:                 s.Tier,
		Rootfs:               s.Rootfs,
		WorkspaceDir:         s.WorkspaceDir,
		Mounts:               append([]Mount(nil), s.Mounts...),
		MemoryLimitBytes:     s.MemoryLimitBytes,
		CPULimitPercent:      s.CPULimitPercent,
		WritableDiskCapBytes: s.WritableDiskCapBytes,
		TimeoutMS:            s.TimeoutMS,
		Env:                  append([]string(nil), s.Env...),
		ProtectedEnv:         append([]string(nil), s.ProtectedEnv...),
		EgressPolicy:         s.Network,
		RouterEndpoint:       s.RouterEndpoint,
		AllowHosts:           append([]string(nil), s.AllowHosts...),
		OutboxDir:            s.OutboxDir,
		OutboxBaseRef:        s.OutboxBaseRef,
	}
}

type workspaceInstance struct {
	inst isandbox.Instance
	spec Spec
}

func (w *workspaceInstance) Run(ctx context.Context, argv []string, env []string) (ExecutionResult, error) {
	if len(argv) == 0 {
		return ExecutionResult{}, fmt.Errorf("argv must not be empty")
	}
	req := isandbox.ExecutionRequest{
		Command: argv[0],
		Argv:    argv[1:],
		Env:     env,
	}
	return w.inst.Execute(ctx, req)
}

func (w *workspaceInstance) Close() error {
	return w.inst.Close()
}

func (w *workspaceInstance) Spec() Spec {
	return w.spec
}
