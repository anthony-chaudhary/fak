package sandbox

import (
	"context"
	"time"

	isandbox "github.com/anthony-chaudhary/fak/internal/sandbox"
)

type WarmPoolConfig struct {
	Template      Spec
	Replicas      int
	Provision     func(ctx context.Context, spec Spec) (Instance, error)
	MaxBatch      int
	MaxRefillRate float64
	Now           func() time.Time
}

type WarmPoolStatus = isandbox.WarmPoolStatus

type WarmPoolReconcileResult = isandbox.WarmPoolReconcileResult

type WarmPool struct {
	inner *isandbox.WarmPool
}

func TemplateHash(spec Spec) (string, error) {
	return isandbox.TemplateHash(normalizeSpec(spec).toInternal())
}

func NewWarmPool(cfg WarmPoolConfig) (*WarmPool, error) {
	var provision isandbox.ProvisionFunc
	if cfg.Provision == nil {
		RegisterBuiltins()
		provision = isandbox.RegistryProvisioner(isandbox.DefaultRegistry())
	} else {
		fn := cfg.Provision
		provision = func(ctx context.Context, ispec isandbox.Spec) (isandbox.Instance, error) {
			inst, err := fn(ctx, fromInternalSpec(ispec))
			if inst == nil {
				return nil, err
			}
			return &internalInstanceAdapter{inst: inst}, err
		}
	}

	inner, err := isandbox.NewWarmPool(isandbox.WarmPoolConfig{
		Template:      normalizeSpec(cfg.Template).toInternal(),
		Replicas:      cfg.Replicas,
		Provision:     provision,
		MaxBatch:      cfg.MaxBatch,
		MaxRefillRate: cfg.MaxRefillRate,
		Now:           cfg.Now,
	})
	if err != nil {
		return nil, err
	}
	return &WarmPool{inner: inner}, nil
}

func (p *WarmPool) Reconcile(ctx context.Context) (WarmPoolReconcileResult, error) {
	return p.inner.Reconcile(ctx)
}

func (p *WarmPool) Claim() (Instance, error) {
	raw, err := p.inner.Claim()
	if err != nil {
		return nil, err
	}
	if adapted, ok := raw.(*internalInstanceAdapter); ok {
		return adapted.inst, nil
	}
	return &workspaceInstance{
		inst: raw,
		spec: fromInternalSpec(raw.Spec()),
	}, nil
}

func (p *WarmPool) Status() WarmPoolStatus {
	return p.inner.Status()
}

func (p *WarmPool) SetReplicas(n int) error {
	return p.inner.SetReplicas(n)
}

func (p *WarmPool) SetTemplate(spec Spec) error {
	return p.inner.SetTemplate(normalizeSpec(spec).toInternal())
}

func (p *WarmPool) Close() error {
	return p.inner.Close()
}

func normalizeSpec(spec Spec) Spec {
	if spec.Network == "" {
		spec.Network = EgressBlocked
	}
	return spec
}

func fromInternalSpec(s isandbox.Spec) Spec {
	return Spec{
		Tier:                 s.Tier,
		WorkspaceDir:         s.WorkspaceDir,
		Rootfs:               s.Rootfs,
		Mounts:               append([]Mount(nil), s.Mounts...),
		Network:              s.EgressPolicy,
		RouterEndpoint:       s.RouterEndpoint,
		AllowHosts:           append([]string(nil), s.AllowHosts...),
		OutboxDir:            s.OutboxDir,
		OutboxBaseRef:        s.OutboxBaseRef,
		MemoryLimitBytes:     s.MemoryLimitBytes,
		CPULimitPercent:      s.CPULimitPercent,
		WritableDiskCapBytes: s.WritableDiskCapBytes,
		TimeoutMS:            s.TimeoutMS,
		Env:                  append([]string(nil), s.Env...),
		ProtectedEnv:         append([]string(nil), s.ProtectedEnv...),
	}
}

type internalInstanceAdapter struct {
	inst Instance
}

func (a *internalInstanceAdapter) Execute(ctx context.Context, req isandbox.ExecutionRequest) (isandbox.ExecutionResult, error) {
	if w, ok := a.inst.(*workspaceInstance); ok {
		return w.inst.Execute(ctx, req)
	}
	argv := make([]string, 0, 1+len(req.Argv))
	if req.Command != "" {
		argv = append(argv, req.Command)
	}
	argv = append(argv, req.Argv...)
	return a.inst.Run(ctx, argv, req.Env)
}

func (a *internalInstanceAdapter) Reset(ctx context.Context) error {
	if w, ok := a.inst.(*workspaceInstance); ok {
		return w.inst.Reset(ctx)
	}
	return nil
}

func (a *internalInstanceAdapter) Close() error {
	return a.inst.Close()
}

func (a *internalInstanceAdapter) Spec() isandbox.Spec {
	return normalizeSpec(a.inst.Spec()).toInternal()
}
