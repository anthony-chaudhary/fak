package compute

import (
	"errors"
	"sync"
	"sync/atomic"
	"testing"
)

type fakeHotModule struct {
	id       int
	unloaded atomic.Int32
}

func (m *fakeHotModule) Unload() error {
	m.unloaded.Add(1)
	return nil
}

func TestHotKernelSlotSwapDrainsBeforeUnload(t *testing.T) {
	s := NewHotKernelSlot("t")
	if s.With(func(HotKernelModule) {}) {
		t.Fatal("unarmed slot ran a module")
	}
	a, b := &fakeHotModule{id: 1}, &fakeHotModule{id: 2}
	if gen := s.swap(a, "a"); gen != 1 {
		t.Fatalf("gen=%d want 1", gen)
	}
	entered, resume := make(chan struct{}), make(chan struct{})
	done := make(chan int)
	go func() {
		s.With(func(m HotKernelModule) {
			close(entered)
			<-resume
			done <- m.(*fakeHotModule).id
		})
	}()
	<-entered
	if gen := s.swap(b, "b"); gen != 2 {
		t.Fatalf("gen=%d want 2", gen)
	}
	if a.unloaded.Load() != 0 {
		t.Fatal("retired module unloaded while a launch was in flight")
	}
	var got int
	s.With(func(m HotKernelModule) { got = m.(*fakeHotModule).id })
	if got != 2 {
		t.Fatalf("new launches use module %d want 2", got)
	}
	close(resume)
	if id := <-done; id != 1 {
		t.Fatalf("in-flight launch saw module %d want 1", id)
	}
	if a.unloaded.Load() != 1 {
		t.Fatalf("retired module unloads=%d want 1", a.unloaded.Load())
	}
	st := s.Status()
	if !st.Armed || st.Generation != 2 || st.Digest != "b" || st.Unloads != 1 || st.Launches != 2 {
		t.Fatalf("status=%+v", st)
	}
	s.Disarm()
	if b.unloaded.Load() != 1 || s.Status().Armed {
		t.Fatalf("disarm left module armed or loaded: %+v", s.Status())
	}
}

func TestHotKernelSlotConcurrentSwapsUnloadEachModuleOnce(t *testing.T) {
	s := NewHotKernelSlot("t")
	var mods []*fakeHotModule
	var mu sync.Mutex
	var wg sync.WaitGroup
	stop := make(chan struct{})
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				select {
				case <-stop:
					return
				default:
					s.With(func(m HotKernelModule) {
						if m.(*fakeHotModule).unloaded.Load() != 0 {
							t.Error("launch observed an unloaded module")
						}
					})
				}
			}
		}()
	}
	for i := 0; i < 200; i++ {
		m := &fakeHotModule{id: i}
		mu.Lock()
		mods = append(mods, m)
		mu.Unlock()
		s.swap(m, "")
	}
	close(stop)
	wg.Wait()
	s.Disarm()
	for _, m := range mods {
		if n := m.unloaded.Load(); n != 1 {
			t.Fatalf("module %d unloaded %d times", m.id, n)
		}
	}
}

func TestHotKernelCandidateParityGate(t *testing.T) {
	s := NewHotKernelSlot("t")
	bad := &fakeHotModule{id: 9}
	c := NewHotKernelCandidate(s, bad, []byte("bad"), HotKernelParity{Probes: 3, Matched: 2})
	if _, err := c.Activate(); !errors.Is(err, ErrHotKernelParity) {
		t.Fatalf("Activate err=%v want ErrHotKernelParity", err)
	}
	if s.Status().Armed || bad.unloaded.Load() != 1 || s.Status().Rejected != 1 {
		t.Fatalf("failed candidate armed or leaked: %+v", s.Status())
	}
	good := &fakeHotModule{id: 1}
	c = NewHotKernelCandidate(s, good, []byte("good"), HotKernelParity{Probes: 1, Matched: 1, Passed: true})
	gen, err := c.Activate()
	if err != nil || gen != 1 || s.Status().Digest != c.Digest() {
		t.Fatalf("Activate gen=%d err=%v status=%+v", gen, err, s.Status())
	}
	if _, err := c.Activate(); err == nil {
		t.Fatal("double Activate succeeded")
	}
	d := NewHotKernelCandidate(s, &fakeHotModule{}, []byte("x"), HotKernelParity{Passed: true})
	if err := d.Discard(); err != nil || d.mod.(*fakeHotModule).unloaded.Load() != 1 || s.Status().Generation != 1 {
		t.Fatalf("Discard err=%v status=%+v", err, s.Status())
	}
}

func TestCheckArgmaxParityDetectsWrongKernel(t *testing.T) {
	probes := ArgmaxParityProbes()
	ref := func(v []float32) (int, error) { return ArgmaxRef(v), nil }
	if p := CheckArgmaxParity(probes, ref, ref); !p.Passed || p.Matched != len(probes) {
		t.Fatalf("identical kernel parity=%+v", p)
	}
	lastMax := func(v []float32) (int, error) {
		best := 0
		for i := range v {
			if v[i] >= v[best] {
				best = i
			}
		}
		return best, nil
	}
	p := CheckArgmaxParity(probes, ref, lastMax)
	if p.Passed || len(p.Mismatches) == 0 {
		t.Fatalf("last-index tie-break passed parity: %+v", p)
	}
	argmin := func(v []float32) (int, error) {
		best := 0
		for i := range v {
			if v[i] < v[best] {
				best = i
			}
		}
		return best, nil
	}
	if p := CheckArgmaxParity(probes, ref, argmin); p.Passed {
		t.Fatalf("argmin passed parity: %+v", p)
	}
	if p := CheckArgmaxParity(nil, ref, ref); p.Passed {
		t.Fatal("empty probe set passed parity")
	}
}
