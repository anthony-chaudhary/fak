package model

import (
	"errors"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type countingV4Runtime struct {
	mu       sync.Mutex
	built    int
	freed    int
	closed   int
	hid      int
	forwards int
}

func (c *countingV4Runtime) forward(layer, tokenID int, x, logits, correctionBias []float32) ([]float32, error) {
	c.mu.Lock()
	c.forwards++
	c.mu.Unlock()
	return make([]float32, c.hid), nil
}

func (c *countingV4Runtime) Close() error {
	c.mu.Lock()
	c.closed++
	c.mu.Unlock()
	return nil
}

func (c *countingV4Runtime) Stats() v4ExpertRuntimeStats { return v4ExpertRuntimeStats{} }

type v4LiveExpertTestFactory struct {
	mu      sync.Mutex
	rt      *countingV4Runtime
	builds  int
	frees   int
	failNth int
}

func (f *v4LiveExpertTestFactory) build(dir string, cfg Config, be compute.Backend) (v4LiveExpertRuntime, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.builds++
	if f.failNth > 0 && f.builds == f.failNth {
		return nil, errors.New("injected build failure")
	}
	f.rt = &countingV4Runtime{hid: cfg.HiddenSize}
	return f.rt, nil
}

func (f *v4LiveExpertTestFactory) counts() (builds, frees int, rt *countingV4Runtime) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.builds, f.frees, f.rt
}

func withV4LiveExpertFactory(t *testing.T, fn func(*v4LiveExpertTestFactory)) {
	t.Helper()
	f := &v4LiveExpertTestFactory{}
	prev := v4LiveExpertRuntimeBuilder
	v4LiveExpertRuntimeBuilder = f.build
	t.Cleanup(func() { v4LiveExpertRuntimeBuilder = prev })
	fn(f)
}

func v4LifecycleFixture(t *testing.T) (Config, *Model) {
	t.Helper()
	cfg, m := v4SharedExpertTestFixture(t, false)
	return cfg, m
}

func TestV4ExpertRuntimeSharedLifetime(t *testing.T) {
	cfg, m := v4LifecycleFixture(t)
	be := compute.Default()

	withV4LiveExpertFactory(t, func(f *v4LiveExpertTestFactory) {
		s1 := m.NewSession()
		s1.Backend = be
		rt1, err := s1.ensureV4LiveExpert()
		if err != nil {
			t.Fatalf("session 1 ensureV4LiveExpert: %v", err)
		}
		if got := rt1.Stats(); got.RingBudget < 0 {
			t.Fatalf("session 1 runtime has negative ring budget %d", got.RingBudget)
		}
		s1.Close()

		s2 := m.NewSession()
		s2.Backend = be
		rt2, err := s2.ensureV4LiveExpert()
		if err != nil {
			t.Fatalf("session 2 ensureV4LiveExpert: %v", err)
		}
		if rt2 != rt1 {
			t.Fatalf("second sequential session did not reuse the resident runtime: got a different object")
		}
		s2.Close()

		builds, _, rt := f.counts()
		if builds != 1 {
			t.Fatalf("sequential sessions built %d runtimes, want exactly 1 (no repeated page-in)", builds)
		}
		if rt == nil || rt.closed != 0 {
			t.Fatalf("closing a session freed the shared runtime: closed=%v", rt.closed)
		}

		s3 := m.NewSession()
		s3.Backend = be
		rt3, err := s3.ensureV4LiveExpert()
		if err != nil {
			t.Fatalf("session 3 ensureV4LiveExpert: %v", err)
		}
		if rt3 != rt1 {
			t.Fatalf("resident runtime was not retained across three sequential sessions")
		}
		s3.Close()

		if err := m.CloseWeights(); err != nil {
			t.Fatalf("CloseWeights: %v", err)
		}
		builds, _, rt = f.counts()
		if rt.closed != 1 {
			t.Fatalf("model teardown freed the V4 ring %d time(s), want exactly 1", rt.closed)
		}
		if builds != 1 {
			t.Fatalf("model teardown rebuilt the runtime: builds=%d want 1", builds)
		}

		func() {
			defer func() {
				if recover() == nil {
					t.Fatalf("NewSession after weight teardown did not refuse")
				}
			}()
			_ = m.NewSession()
		}()
	})

	_ = cfg
}

func TestV4ExpertRuntimeConcurrentSessionsShareOneRuntime(t *testing.T) {
	_, m := v4LifecycleFixture(t)
	be := compute.Default()

	withV4LiveExpertFactory(t, func(f *v4LiveExpertTestFactory) {
		const n = 8
		sessions := make([]*Session, n)
		for i := range sessions {
			sessions[i] = m.NewSession()
			sessions[i].Backend = be
		}
		var wg sync.WaitGroup
		runtimes := make([]v4LiveExpertRuntime, n)
		for i, s := range sessions {
			wg.Add(1)
			go func(i int, s *Session) {
				defer wg.Done()
				rt, err := s.ensureV4LiveExpert()
				if err != nil {
					t.Errorf("concurrent ensureV4LiveExpert[%d]: %v", i, err)
					return
				}
				runtimes[i] = rt
			}(i, s)
		}
		wg.Wait()

		builds, _, _ := f.counts()
		if builds != 1 {
			t.Fatalf("concurrent sessions built %d runtimes, want exactly 1 shared budget", builds)
		}
		for i := 1; i < n; i++ {
			if runtimes[i] != runtimes[0] {
				t.Fatalf("concurrent session %d got a duplicate runtime (budget multiplication)", i)
			}
		}

		sessions[0].Close()
		if _, _, rt := f.counts(); rt.closed != 0 {
			t.Fatalf("closing one of several live sessions freed the shared ring")
		}
		for _, s := range sessions[1:] {
			s.Close()
		}
		if _, _, rt := f.counts(); rt.closed != 0 {
			t.Fatalf("the shared ring was freed before model teardown")
		}
		if err := m.CloseWeights(); err != nil {
			t.Fatalf("CloseWeights: %v", err)
		}
		if _, _, rt := f.counts(); rt.closed != 1 {
			t.Fatalf("model teardown freed the shared ring %d time(s), want exactly 1", rt.closed)
		}
	})
}

func TestV4ExpertRuntimeIdentityRefused(t *testing.T) {
	_, m := v4LifecycleFixture(t)
	withV4LiveExpertFactory(t, func(f *v4LiveExpertTestFactory) {
		beA := compute.Default()
		sA := m.NewSession()
		sA.Backend = beA
		rtA, err := sA.ensureV4LiveExpert()
		if err != nil {
			t.Fatalf("session A ensureV4LiveExpert: %v", err)
		}
		sA.Close()

		beB := &identityOtherBackend{Backend: compute.Default()}
		sB := m.NewSession()
		sB.Backend = beB
		rtB, err := sB.ensureV4LiveExpert()
		if err != nil {
			t.Fatalf("session B ensureV4LiveExpert: %v", err)
		}
		if rtB == rtA {
			t.Fatalf("a session on a different backend attached to the wrong backend's ring")
		}
		builds, _, _ := f.counts()
		if builds != 2 {
			t.Fatalf("distinct backends built %d runtime(s), want 2 (one owner per model/backend)", builds)
		}
		sB.Close()
		if err := m.CloseWeights(); err != nil {
			t.Fatalf("CloseWeights: %v", err)
		}
	})
}

type identityOtherBackend struct{ compute.Backend }
