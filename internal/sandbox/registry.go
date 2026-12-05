package sandbox

import (
	"context"
	"fmt"
	"os"
	"sort"
	"sync"
)

// Registry maintains a thread-safe registry of sandbox Providers mapped by their unique names.
type Registry struct {
	mu        sync.RWMutex
	providers map[string]Provider
}

// NewRegistry initializes an empty Registry.
func NewRegistry() *Registry {
	return &Registry{
		providers: make(map[string]Provider),
	}
}

// RegisterProvider adds or replaces a Provider in the registry.
func (r *Registry) RegisterProvider(p Provider) {
	if p == nil {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.providers[p.Name()] = p
}

// GetProvider retrieves a Provider by its registered name.
func (r *Registry) GetProvider(name string) (Provider, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	p, ok := r.providers[name]
	return p, ok
}

func (r *Registry) ListProviders() []Provider {
	r.mu.RLock()
	out := make([]Provider, 0, len(r.providers))
	for _, p := range r.providers {
		out = append(out, p)
	}
	r.mu.RUnlock()
	sort.Slice(out, func(i, j int) bool {
		return out[i].Name() < out[j].Name()
	})
	return out
}

// ResolveTier finds an available Provider for the requested sandbox Tier.
// Returns an ErrSandboxUnavailable error if no suitable provider is registered or available.
func (r *Registry) ResolveTier(tier Tier) (Provider, error) {
	if !tier.Valid() {
		return nil, NewSandboxError(ErrSandboxUnavailable, fmt.Sprintf("invalid sandbox tier: %q", tier))
	}
	r.mu.RLock()
	defer r.mu.RUnlock()

	// 1. Prefer an available provider matching the requested tier
	for _, p := range r.providers {
		if p.Tier() == tier && p.Available() {
			return p, nil
		}
	}

	// 2. Check if a provider exists for the tier but is unavailable
	for _, p := range r.providers {
		if p.Tier() == tier {
			return nil, NewSandboxError(ErrSandboxUnavailable, fmt.Sprintf("sandbox provider %q for tier %q is unavailable", p.Name(), tier))
		}
	}

	return nil, NewSandboxError(ErrSandboxUnavailable, fmt.Sprintf("no registered provider for tier %q", tier))
}

// Execute validates the specification, resolves the provider for spec.Tier, instantiates
// a sandbox instance, and executes the requested command, ensuring instance teardown.
func (r *Registry) Execute(ctx context.Context, spec Spec, req ExecutionRequest) (ExecutionResult, error) {
	if spec.WritableDiskCapBytes == 0 && os.Getenv("FAK_SANDBOX_OVERLAY_DISK_CAP") == "1" {
		spec.WritableDiskCapBytes = 1 << 30
	}
	if err := spec.Validate(); err != nil {
		return ExecutionResult{}, err
	}
	if os.Getenv("FAK_SANDBOX_OPENSHELL_BOUNDARY") == "1" {
		b := DefaultOpenShellBoundary(spec.WorkspaceDir)
		d := b.Admit(OpenShellExecRequest{
			Tier:         spec.Tier,
			NeedsNetwork: spec.EgressPolicy != "" && spec.EgressPolicy != EgressBlocked,
		})
		if !d.Allowed {
			return ExecutionResult{}, NewSandboxError(ErrSandboxUnavailable, d.Reason)
		}
	}
	provider, err := r.ResolveTier(spec.Tier)
	if err != nil {
		return ExecutionResult{}, err
	}
	if os.Getenv("FAK_SANDBOX_WARMPOOL") == "1" {
		res, ok, wpErr := executeWithPrewarmed(ctx, provider, spec, req)
		if wpErr != nil {
			return ExecutionResult{}, wpErr
		}
		if ok {
			return res, nil
		}
	}
	if os.Getenv("FAK_SANDBOX_LIFECYCLE") == "1" {
		rt := &registryLifecycleRuntime{instances: map[string]Instance{}}
		if lm, lmErr := NewLifecycleManager(LifecycleConfig{Registry: r, Runtime: rt}); lmErr == nil {
			if sb, cErr := lm.Create(ctx, LifecycleCreateRequest{Spec: spec}); cErr == nil {
				defer lm.Delete(ctx, sb.ID)
				if inst := rt.instances[sb.ID]; inst != nil {
					return inst.Execute(ctx, req)
				}
			}
		}
	}
	inst, err := provider.Create(ctx, spec)
	if err != nil {
		return ExecutionResult{}, err
	}
	defer inst.Close()
	return inst.Execute(ctx, req)
}

type registryLifecycleRuntime struct {
	mu        sync.Mutex
	instances map[string]Instance
}

func (r *registryLifecycleRuntime) Create(ctx context.Context, id string, p Provider, spec Spec) error {
	inst, err := p.Create(ctx, spec)
	if err != nil {
		return err
	}
	r.mu.Lock()
	r.instances[id] = inst
	r.mu.Unlock()
	return nil
}
func (r *registryLifecycleRuntime) Pause(context.Context, string) error            { return nil }
func (r *registryLifecycleRuntime) Resume(context.Context, string) error           { return nil }
func (r *registryLifecycleRuntime) Snapshot(context.Context, string, string) error { return nil }
func (r *registryLifecycleRuntime) Terminate(_ context.Context, id string) error {
	r.mu.Lock()
	inst := r.instances[id]
	delete(r.instances, id)
	r.mu.Unlock()
	if inst != nil {
		return inst.Close()
	}
	return nil
}

// Global default registry singleton.
var (
	defaultReg     *Registry
	defaultRegOnce sync.Once
)

// DefaultRegistry returns the process-wide default Provider registry.
func DefaultRegistry() *Registry {
	defaultRegOnce.Do(func() {
		if defaultReg == nil {
			defaultReg = NewRegistry()
		}
		RegisterDefaultProviders()
	})
	return defaultReg
}

// RegisterDefaultProviders registers default sandbox providers (e.g. L1 native OS) into the default registry.
func RegisterDefaultProviders() {
	if defaultReg == nil {
		defaultReg = NewRegistry()
	}
	defaultReg.RegisterProvider(NewL1Provider())
}

// RegisterProvider registers a provider into the DefaultRegistry.
func RegisterProvider(p Provider) {
	DefaultRegistry().RegisterProvider(p)
}

// GetProvider retrieves a provider from the DefaultRegistry.
func GetProvider(name string) (Provider, bool) {
	return DefaultRegistry().GetProvider(name)
}

func ListProviders() []Provider {
	return DefaultRegistry().ListProviders()
}

// ResolveTier resolves a provider for tier from the DefaultRegistry.
func ResolveTier(tier Tier) (Provider, error) {
	return DefaultRegistry().ResolveTier(tier)
}

// Execute executes a command via the DefaultRegistry.
func Execute(ctx context.Context, spec Spec, req ExecutionRequest) (ExecutionResult, error) {
	return DefaultRegistry().Execute(ctx, spec, req)
}
