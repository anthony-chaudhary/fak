package model

import (
	"math"
	"os"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// v41ResidentLayerLoopEnv opts a V4.1 single-session decode step into
// step-resident activation inputs. Default off.
//
// One decode layer uploads the same host activation many times: the FFN input
// feeds the router gate, every routed gate/up projection (per pick, or once in
// the exact batch) and the shared expert, and each seam uploads it separately.
// With the flag on, the step keeps the first device copy of each activation
// and later read-only consumers reuse it. A copy is reused only when the
// caller's host bytes are bit-identical to the bytes that were uploaded, so
// every consumer sees exactly the operand a fresh upload would produce.
const v41ResidentLayerLoopEnv = "FAK_V41_RESIDENT_LAYER_LOOP"

// v41ResidentInputSlots bounds the step-resident copies. A layer has a few
// distinct read-only activations; older copies are evicted once unreferenced.
const v41ResidentInputSlots = 4

func v41ResidentLayerLoopEnabled() bool { return os.Getenv(v41ResidentLayerLoopEnv) == "1" }

type v41ResidentInput struct {
	shape []int
	host  []float32
	t     compute.Tensor
	refs  int
}

// v41ResidentInputs is the step-scoped set of resident activation copies. It
// owns every tensor it holds; consumers borrow them and must never write them.
type v41ResidentInputs struct {
	mu      sync.Mutex
	be      compute.Backend
	slots   []*v41ResidentInput // least recently used first
	uploads int
	hits    int
	closed  bool
}

// v41BeginResidentInputs installs step-resident inputs on a device session
// when the flag is on. The returned end frees every held copy; call it after
// the step's last device consumer, including deferred batch flushes.
func (s *Session) v41BeginResidentInputs() (end func()) {
	if s == nil || s.Backend == nil || s.v41Inputs != nil || !v41ResidentLayerLoopEnabled() ||
		!s.Backend.Caps().DeviceMemory {
		return func() {}
	}
	r := &v41ResidentInputs{be: s.Backend}
	s.v41Inputs = r
	return func() {
		if s.v41Inputs == r {
			s.v41Inputs = nil
		}
		r.close()
	}
}

// v41UploadActivation uploads a read-only F32 activation operand. The tensor
// must only be read (MatMul operand); release must be called after its last
// use. Without step-resident inputs it is a plain upload freed by release.
func (s *Session) v41UploadActivation(shape []int, data []float32, site string) (compute.Tensor, func()) {
	if r := s.v41Inputs; r != nil && r.be == s.Backend {
		if t, release, ok := r.acquire(shape, data, site); ok {
			return t, release
		}
	}
	t := s.uploadHostF32(shape, data, compute.MemoryActivation, site)
	be := s.Backend
	return t, func() { be.Free(t) }
}

func (r *v41ResidentInputs) acquire(shape []int, data []float32, site string) (compute.Tensor, func(), bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return compute.Tensor{}, nil, false
	}
	for i, e := range r.slots {
		if v41ResidentShapeEqual(e.shape, shape) && v41ResidentBitsEqual(e.host, data) {
			r.slots = append(append(r.slots[:i:i], r.slots[i+1:]...), e)
			e.refs++
			r.hits++
			return e.t, r.releaser(e), true
		}
	}
	if len(r.slots) >= v41ResidentInputSlots {
		victim := -1
		for i, e := range r.slots {
			if e.refs == 0 {
				victim = i
				break
			}
		}
		if victim < 0 {
			return compute.Tensor{}, nil, false
		}
		e := r.slots[victim]
		r.slots = append(r.slots[:victim:victim], r.slots[victim+1:]...)
		r.be.Free(e.t)
	}
	t := uploadHostF32Class(r.be, shape, data, compute.MemoryActivation, site)
	e := &v41ResidentInput{
		shape: append([]int(nil), shape...),
		host:  append([]float32(nil), data...),
		t:     t,
		refs:  1,
	}
	r.slots = append(r.slots, e)
	r.uploads++
	return t, r.releaser(e), true
}

func (r *v41ResidentInputs) releaser(e *v41ResidentInput) func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			r.mu.Lock()
			e.refs--
			r.mu.Unlock()
		})
	}
}

func (r *v41ResidentInputs) close() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.closed {
		return
	}
	r.closed = true
	for i := len(r.slots) - 1; i >= 0; i-- {
		r.be.Free(r.slots[i].t)
	}
	r.slots = nil
}

func (r *v41ResidentInputs) stats() (uploads, hits int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.uploads, r.hits
}

func v41ResidentShapeEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// v41ResidentBitsEqual compares IEEE bit patterns, so -0/+0 and NaN payloads
// never alias a different upload.
func v41ResidentBitsEqual(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}
