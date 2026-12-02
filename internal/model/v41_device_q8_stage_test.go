package model

import (
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unsafe"
)

// TestV41Q8CheckProjShapeRefusesHeterogeneousExpert checks that every expert is held to the ff of
// expert 0. A later expert with a different gate width must be refused, not accepted against itself.
func TestV41Q8CheckProjShapeRefusesHeterogeneousExpert(t *testing.T) {
	const hidden = 512
	ff := 0
	if err := v41Q8CheckProjShape(&ff, hidden, 0, 0, 256, hidden); err != nil {
		t.Fatalf("expert 0 gate: %v", err)
	}
	if err := v41Q8CheckProjShape(&ff, hidden, 0, 1, 256, hidden); err != nil {
		t.Fatalf("expert 0 up: %v", err)
	}
	if err := v41Q8CheckProjShape(&ff, hidden, 0, 2, hidden, 256); err != nil {
		t.Fatalf("expert 0 down: %v", err)
	}
	if err := v41Q8CheckProjShape(&ff, hidden, 1, 0, 512, hidden); err == nil {
		t.Fatal("expert 1 gate of width 512 must be refused against expert 0 width 256")
	}
	if ff != 256 {
		t.Fatalf("ff=%d want 256 unchanged by a later expert", ff)
	}
}

// TestV41Q8CheckProjShapeRejectsBadBlockWidth checks the expert width must be a q8 block multiple.
func TestV41Q8CheckProjShapeRejectsBadBlockWidth(t *testing.T) {
	ff := 0
	if err := v41Q8CheckProjShape(&ff, 512, 0, 0, 300, 512); err == nil {
		t.Fatal("ff 300 is not a block multiple and must be refused")
	}
}

// fakeV41Q8Stager is a CPU stager that counts releases and records Stage/Read calls.
type fakeV41Q8Stager struct {
	released atomic.Int32
	staged   atomic.Int32
}

func (f *fakeV41Q8Stager) Stage(call v41DeviceQ8Call) (v41DeviceQ8Args, error) {
	f.staged.Add(1)
	return v41DeviceQ8Args{Out: unsafe.Pointer(new(float32))}, nil
}

func (f *fakeV41Q8Stager) Read(out unsafe.Pointer, n int) ([]float32, error) {
	return make([]float32, n), nil
}

func (f *fakeV41Q8Stager) release() { f.released.Add(1) }

// TestV41DeviceQ8RunStagedSerializesCalls runs many concurrent staged calls and checks that the
// launch never overlaps another call's stage-to-read sequence.
func TestV41DeviceQ8RunStagedSerializesCalls(t *testing.T) {
	var mu sync.Mutex
	var inFlight, maxInFlight atomic.Int32
	stage := &fakeV41Q8Stager{}
	launch := func(a v41DeviceQ8Args, call v41DeviceQ8Call) error {
		n := inFlight.Add(1)
		for {
			m := maxInFlight.Load()
			if n <= m || maxInFlight.CompareAndSwap(m, n) {
				break
			}
		}
		time.Sleep(time.Millisecond)
		inFlight.Add(-1)
		return nil
	}
	call := v41DeviceQ8Call{Layer: 0, Rows: 1, K: 1, Hidden: 256,
		Picks: []v41HybridPick{{Expert: 0, Weight: 1}}, X: make([]float32, 256)}
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			out, err := v41DeviceQ8RunStaged(&mu, stage, call, launch)
			if err != nil || len(out) != 256 {
				t.Errorf("run: len=%d err=%v", len(out), err)
			}
		}()
	}
	wg.Wait()
	if got := maxInFlight.Load(); got != 1 {
		t.Fatalf("max concurrent launches=%d want 1", got)
	}
	if stage.staged.Load() != 16 {
		t.Fatalf("staged=%d want 16", stage.staged.Load())
	}
}

// TestV41DeviceQ8RunStagedRefusesMissingOutput checks a stager with no output buffer fails before launch.
func TestV41DeviceQ8RunStagedRefusesMissingOutput(t *testing.T) {
	var mu sync.Mutex
	launched := false
	noOut := stagerFunc(func() (v41DeviceQ8Args, error) { return v41DeviceQ8Args{}, nil })
	_, err := v41DeviceQ8RunStaged(&mu, noOut, v41DeviceQ8Call{Rows: 1, K: 1, Hidden: 256}, func(v41DeviceQ8Args, v41DeviceQ8Call) error {
		launched = true
		return nil
	})
	if !errors.Is(err, ErrV41HybridRouting) || launched {
		t.Fatalf("err=%v launched=%v want routing error and no launch", err, launched)
	}
}

// stagerFunc adapts a stage closure into a v41DeviceQ8Stager with a no-op read and release.
type stagerFunc func() (v41DeviceQ8Args, error)

func (f stagerFunc) Stage(v41DeviceQ8Call) (v41DeviceQ8Args, error) { return f() }
func (f stagerFunc) Read(unsafe.Pointer, int) ([]float32, error)    { return nil, nil }
func (f stagerFunc) release()                                       {}

// TestV41ReleaseDeviceQ8ReleasesOnceAndUnbinds checks teardown frees the stager once, unbinds the
// dispatcher, and is safe to call again.
func TestV41ReleaseDeviceQ8ReleasesOnceAndUnbinds(t *testing.T) {
	m := &Model{}
	m.Cfg.HiddenSize = 512
	m.v41Hybrid = newV41HybridServeState(V41StaticPlacementOutcome{DeviceLayers: []int{0}}, nil)
	stage := &fakeV41Q8Stager{}
	m.v41Hybrid.stager = stage
	m.v41Hybrid.device = &fakeV41DeviceQ8{}
	m.v41ReleaseDeviceQ8()
	m.v41ReleaseDeviceQ8()
	if got := stage.released.Load(); got != 1 {
		t.Fatalf("release count=%d want 1", got)
	}
	if m.v41Hybrid.device != nil || m.v41Hybrid.stager != nil {
		t.Fatal("release must unbind the dispatcher and clear the stager")
	}
	var nilModel *Model
	nilModel.v41ReleaseDeviceQ8()
}
