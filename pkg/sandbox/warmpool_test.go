package sandbox_test

import (
	"context"
	"strings"
	"sync"
	"testing"

	isandbox "github.com/anthony-chaudhary/fak/internal/sandbox"
	"github.com/anthony-chaudhary/fak/pkg/sandbox"
)

type fakePoolInstance struct {
	spec   sandbox.Spec
	id     int
	mu     sync.Mutex
	closes int
}

func (f *fakePoolInstance) Run(_ context.Context, argv []string, _ []string) (sandbox.ExecutionResult, error) {
	return sandbox.ExecutionResult{
		ExitCode: 0,
		Stdout:   []byte(strings.Join(argv, " ")),
	}, nil
}

func (f *fakePoolInstance) Close() error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.closes++
	return nil
}

func (f *fakePoolInstance) Spec() sandbox.Spec {
	return f.spec
}

func (f *fakePoolInstance) closeCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.closes
}

type fakePoolProvisioner struct {
	mu    sync.Mutex
	calls int
	made  []*fakePoolInstance
}

func (p *fakePoolProvisioner) provision(_ context.Context, spec sandbox.Spec) (sandbox.Instance, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.calls++
	inst := &fakePoolInstance{spec: spec, id: p.calls}
	p.made = append(p.made, inst)
	return inst, nil
}

func TestWarmPoolReconcileAndClaimOldest(t *testing.T) {
	ctx := context.Background()
	fp := &fakePoolProvisioner{}
	spec := sandbox.Spec{
		Tier:         sandbox.TierL1NativeOS,
		WorkspaceDir: t.TempDir(),
		Network:      sandbox.EgressBlocked,
	}

	wp, err := sandbox.NewWarmPool(sandbox.WarmPoolConfig{
		Template:  spec,
		Replicas:  3,
		Provision: fp.provision,
	})
	if err != nil {
		t.Fatalf("NewWarmPool: %v", err)
	}
	defer wp.Close()

	res, err := wp.Reconcile(ctx)
	if err != nil {
		t.Fatalf("Reconcile: %v", err)
	}
	if res.Created != 3 || fp.calls != 3 {
		t.Fatalf("created=%d calls=%d, want 3/3", res.Created, fp.calls)
	}
	if st := wp.Status(); st.Ready != 3 || st.Stale != 0 || st.Desired != 3 {
		t.Fatalf("status=%+v, want desired=3 ready=3 stale=0", st)
	}

	inst, err := wp.Claim()
	if err != nil {
		t.Fatalf("Claim: %v", err)
	}
	defer inst.Close()

	if inst != sandbox.Instance(fp.made[0]) {
		t.Fatalf("Claim did not return oldest warm instance")
	}
	execRes, err := inst.Run(ctx, []string{"echo", "warm"}, nil)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if execRes.ExitCode != 0 || !strings.Contains(string(execRes.Stdout), "echo warm") {
		t.Fatalf("unexpected Run result: %+v", execRes)
	}
	if st := wp.Status(); st.Ready != 2 {
		t.Fatalf("ready after Claim=%d, want 2", st.Ready)
	}
}

func TestWarmPoolDefaultRegistryProvisionerL1(t *testing.T) {
	ctx := context.Background()
	ws := t.TempDir()

	wp, err := sandbox.NewWarmPool(sandbox.WarmPoolConfig{
		Template: sandbox.Spec{
			Tier:         sandbox.TierL1NativeOS,
			WorkspaceDir: ws,
		},
		Replicas: 1,
	})
	if err != nil {
		t.Fatalf("NewWarmPool: %v", err)
	}
	defer wp.Close()

	res, err := wp.Reconcile(ctx)
	if err != nil {
		t.Fatalf("Reconcile: %v", err)
	}
	if res.Created != 1 || wp.Status().Ready != 1 {
		t.Fatalf("reconcile=%+v status=%+v", res, wp.Status())
	}

	inst, err := wp.Claim()
	if err != nil {
		t.Fatalf("Claim: %v", err)
	}
	defer inst.Close()

	if inst.Spec().Network != sandbox.EgressBlocked {
		t.Fatalf("expected default network %q, got %q", sandbox.EgressBlocked, inst.Spec().Network)
	}
	execRes, err := inst.Run(ctx, []string{"echo", "pool-l1-ok"}, nil)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if execRes.ExitCode != 0 || !strings.Contains(string(execRes.Stdout), "pool-l1-ok") {
		t.Fatalf("unexpected Run result: exit=%d stdout=%q stderr=%q", execRes.ExitCode, string(execRes.Stdout), string(execRes.Stderr))
	}
}

func TestWarmPoolSetTemplateMarksStaleAndReplaces(t *testing.T) {
	ctx := context.Background()
	fp := &fakePoolProvisioner{}
	wsA := filepathCleanOrTemp(t)
	wsB := filepathCleanOrTemp(t)

	specA := sandbox.Spec{
		Tier:         sandbox.TierL1NativeOS,
		WorkspaceDir: wsA,
		Network:      sandbox.EgressBlocked,
	}
	specB := sandbox.Spec{
		Tier:         sandbox.TierL1NativeOS,
		WorkspaceDir: wsB,
		Network:      sandbox.EgressBlocked,
	}

	wp, err := sandbox.NewWarmPool(sandbox.WarmPoolConfig{
		Template:  specA,
		Replicas:  2,
		Provision: fp.provision,
	})
	if err != nil {
		t.Fatalf("NewWarmPool: %v", err)
	}
	defer wp.Close()

	if _, err := wp.Reconcile(ctx); err != nil {
		t.Fatalf("Reconcile initial: %v", err)
	}
	oldHash := wp.Status().TemplateHash
	old := append([]*fakePoolInstance(nil), fp.made...)

	if err := wp.SetTemplate(specB); err != nil {
		t.Fatalf("SetTemplate: %v", err)
	}
	st := wp.Status()
	wantHash, err := sandbox.TemplateHash(specB)
	if err != nil {
		t.Fatalf("TemplateHash: %v", err)
	}
	if st.TemplateHash != wantHash || st.TemplateHash == oldHash || st.Stale != 2 || st.Ready != 0 {
		t.Fatalf("status after SetTemplate=%+v, want hash=%s stale=2 ready=0", st, wantHash)
	}
	if _, err := wp.Claim(); !isandbox.IsSandboxError(err, isandbox.ErrSandboxUnavailable) {
		t.Fatalf("Claim with only stale members err=%v, want SANDBOX_UNAVAILABLE", err)
	}

	res, err := wp.Reconcile(ctx)
	if err != nil {
		t.Fatalf("Reconcile after SetTemplate: %v", err)
	}
	if res.StaleRemoved != 2 || res.Created != 2 {
		t.Fatalf("reconcile=%+v, want StaleRemoved=2 Created=2", res)
	}
	for _, inst := range old {
		if inst.closeCount() != 1 {
			t.Fatalf("stale instance %d closed %d times, want 1", inst.id, inst.closeCount())
		}
	}
	for _, inst := range fp.made[2:] {
		if inst.spec.WorkspaceDir != wsB {
			t.Fatalf("replacement instance built from old template: %+v", inst.spec)
		}
	}
	if st := wp.Status(); st.Ready != 2 || st.Stale != 0 {
		t.Fatalf("status after replace=%+v", st)
	}
}

func TestWarmPoolSetReplicasShrinksSurplus(t *testing.T) {
	ctx := context.Background()
	fp := &fakePoolProvisioner{}
	wp, err := sandbox.NewWarmPool(sandbox.WarmPoolConfig{
		Template: sandbox.Spec{
			Tier:         sandbox.TierL1NativeOS,
			WorkspaceDir: t.TempDir(),
		},
		Replicas:  4,
		Provision: fp.provision,
	})
	if err != nil {
		t.Fatalf("NewWarmPool: %v", err)
	}
	defer wp.Close()

	if _, err := wp.Reconcile(ctx); err != nil {
		t.Fatalf("Reconcile: %v", err)
	}
	if err := wp.SetReplicas(1); err != nil {
		t.Fatalf("SetReplicas: %v", err)
	}
	res, err := wp.Reconcile(ctx)
	if err != nil {
		t.Fatalf("Reconcile shrink: %v", err)
	}
	if res.Deleted != 3 || res.Created != 0 {
		t.Fatalf("shrink reconcile=%+v, want Deleted=3 Created=0", res)
	}
	if st := wp.Status(); st.Desired != 1 || st.Ready != 1 {
		t.Fatalf("status after shrink=%+v", st)
	}
	if fp.made[3].closeCount() != 1 || fp.made[2].closeCount() != 1 || fp.made[1].closeCount() != 1 || fp.made[0].closeCount() != 0 {
		t.Fatalf("surplus did not close newest instances first")
	}
	got, err := wp.Claim()
	if err != nil || got != sandbox.Instance(fp.made[0]) {
		t.Fatalf("survivor is not oldest instance: got=%v err=%v", got, err)
	}
}

func TestWarmPoolCloseCleanup(t *testing.T) {
	ctx := context.Background()
	fp := &fakePoolProvisioner{}
	wp, err := sandbox.NewWarmPool(sandbox.WarmPoolConfig{
		Template: sandbox.Spec{
			Tier:         sandbox.TierL1NativeOS,
			WorkspaceDir: t.TempDir(),
		},
		Replicas:  2,
		Provision: fp.provision,
	})
	if err != nil {
		t.Fatalf("NewWarmPool: %v", err)
	}

	if _, err := wp.Reconcile(ctx); err != nil {
		t.Fatalf("Reconcile: %v", err)
	}
	if err := wp.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	for _, inst := range fp.made {
		if inst.closeCount() != 1 {
			t.Fatalf("instance %d closed %d times, want 1", inst.id, inst.closeCount())
		}
	}
	if _, err := wp.Claim(); !isandbox.IsSandboxError(err, isandbox.ErrSandboxUnavailable) {
		t.Fatalf("Claim after Close err=%v", err)
	}
	if _, err := wp.Reconcile(ctx); !isandbox.IsSandboxError(err, isandbox.ErrSandboxUnavailable) {
		t.Fatalf("Reconcile after Close err=%v", err)
	}
	if err := wp.SetReplicas(2); !isandbox.IsSandboxError(err, isandbox.ErrSandboxUnavailable) {
		t.Fatalf("SetReplicas after Close err=%v", err)
	}
	if err := wp.SetTemplate(sandbox.Spec{Tier: sandbox.TierL1NativeOS, WorkspaceDir: t.TempDir()}); !isandbox.IsSandboxError(err, isandbox.ErrSandboxUnavailable) {
		t.Fatalf("SetTemplate after Close err=%v", err)
	}
}

func filepathCleanOrTemp(t *testing.T) string {
	t.Helper()
	return t.TempDir()
}
