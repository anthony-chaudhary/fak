package compute

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
	"sync"
	"sync/atomic"
)

type HotKernelModule interface {
	Unload() error
}

type hotKernelGen struct {
	gen      uint64
	mod      HotKernelModule
	digest   string
	inflight atomic.Int64
	retired  atomic.Bool
	once     sync.Once
	slot     *HotKernelSlot
}

func (g *hotKernelGen) release() {
	if g.inflight.Add(-1) == 0 && g.retired.Load() {
		g.unload()
	}
}

func (g *hotKernelGen) unload() {
	g.once.Do(func() {
		if err := g.mod.Unload(); err != nil {
			g.slot.unloadErrs.Add(1)
		}
		g.slot.unloads.Add(1)
	})
}

type HotKernelSlot struct {
	name       string
	mu         sync.Mutex
	active     atomic.Pointer[hotKernelGen]
	nextGen    uint64
	launches   atomic.Uint64
	unloads    atomic.Uint64
	unloadErrs atomic.Uint64
	rejected   atomic.Uint64
	onSwap     func(HotKernelModule)
}

type HotKernelSlotStatus struct {
	Name         string `json:"name"`
	Armed        bool   `json:"armed"`
	Generation   uint64 `json:"generation"`
	Digest       string `json:"digest,omitempty"`
	Launches     uint64 `json:"launches"`
	Unloads      uint64 `json:"unloads"`
	UnloadErrors uint64 `json:"unload_errors,omitempty"`
	Rejected     uint64 `json:"rejected"`
	InFlight     int64  `json:"in_flight"`
}

func NewHotKernelSlot(name string) *HotKernelSlot {
	return &HotKernelSlot{name: name}
}

func (s *HotKernelSlot) Name() string { return s.name }

func (s *HotKernelSlot) acquire() *hotKernelGen {
	for {
		g := s.active.Load()
		if g == nil {
			return nil
		}
		g.inflight.Add(1)
		if s.active.Load() == g {
			return g
		}
		g.release()
	}
}

func (s *HotKernelSlot) With(fn func(HotKernelModule)) bool {
	g := s.acquire()
	if g == nil {
		return false
	}
	defer g.release()
	s.launches.Add(1)
	fn(g.mod)
	return true
}

func (s *HotKernelSlot) swap(mod HotKernelModule, digest string) uint64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.nextGen++
	var next *hotKernelGen
	if mod != nil {
		next = &hotKernelGen{gen: s.nextGen, mod: mod, digest: digest, slot: s}
	}
	old := s.active.Swap(next)
	if s.onSwap != nil {
		s.onSwap(mod)
	}
	if old != nil {
		old.retired.Store(true)
		if old.inflight.Load() == 0 {
			old.unload()
		}
	}
	return s.nextGen
}

func (s *HotKernelSlot) Disarm() { s.swap(nil, "") }

func (s *HotKernelSlot) Status() HotKernelSlotStatus {
	st := HotKernelSlotStatus{
		Name:         s.name,
		Launches:     s.launches.Load(),
		Unloads:      s.unloads.Load(),
		UnloadErrors: s.unloadErrs.Load(),
		Rejected:     s.rejected.Load(),
	}
	s.mu.Lock()
	st.Generation = s.nextGen
	s.mu.Unlock()
	if g := s.active.Load(); g != nil {
		st.Armed = true
		st.Digest = g.digest
		st.InFlight = g.inflight.Load()
	}
	return st
}

type HotKernelParity struct {
	Probes     int      `json:"probes"`
	Matched    int      `json:"matched"`
	Passed     bool     `json:"passed"`
	Mode       string   `json:"mode"`
	Mismatches []string `json:"mismatches,omitempty"`
}

type HotKernelCandidate struct {
	slot   *HotKernelSlot
	mod    HotKernelModule
	digest string
	parity HotKernelParity
	done   atomic.Bool
}

var ErrHotKernelParity = errors.New("compute: hot kernel candidate failed parity")

func NewHotKernelCandidate(slot *HotKernelSlot, mod HotKernelModule, image []byte, parity HotKernelParity) *HotKernelCandidate {
	sum := sha256.Sum256(image)
	return &HotKernelCandidate{slot: slot, mod: mod, digest: "sha256:" + hex.EncodeToString(sum[:]), parity: parity}
}

func (c *HotKernelCandidate) Parity() HotKernelParity { return c.parity }
func (c *HotKernelCandidate) Digest() string          { return c.digest }

func (c *HotKernelCandidate) Activate() (uint64, error) {
	if !c.done.CompareAndSwap(false, true) {
		return 0, errors.New("compute: hot kernel candidate already consumed")
	}
	if !c.parity.Passed {
		c.slot.rejected.Add(1)
		_ = c.mod.Unload()
		return 0, ErrHotKernelParity
	}
	return c.slot.swap(c.mod, c.digest), nil
}

func (c *HotKernelCandidate) Discard() error {
	if !c.done.CompareAndSwap(false, true) {
		return nil
	}
	if !c.parity.Passed {
		c.slot.rejected.Add(1)
	}
	return c.mod.Unload()
}

type HotKernelStager interface {
	Slot() *HotKernelSlot
	Stage(image []byte, entry string) (*HotKernelCandidate, error)
}

var (
	hotStagersMu sync.RWMutex
	hotStagers   = map[string]HotKernelStager{}
)

func RegisterHotKernelStager(name string, st HotKernelStager) {
	hotStagersMu.Lock()
	defer hotStagersMu.Unlock()
	if st == nil {
		delete(hotStagers, name)
		return
	}
	hotStagers[name] = st
}

func LookupHotKernelStager(name string) (HotKernelStager, bool) {
	hotStagersMu.RLock()
	defer hotStagersMu.RUnlock()
	st, ok := hotStagers[name]
	return st, ok
}

func HotKernelStagers() []string {
	hotStagersMu.RLock()
	defer hotStagersMu.RUnlock()
	out := make([]string, 0, len(hotStagers))
	for k := range hotStagers {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

func ArgmaxParityProbes() [][]float32 {
	r := rand.New(rand.NewPCG(0x14656, 0x5eed))
	randVec := func(n int) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(r.NormFloat64() * 4)
		}
		return v
	}
	var out [][]float32
	for _, n := range []int{1, 2, 255, 256, 257, 1000, 4097, 32000, 151936} {
		out = append(out, randVec(n))
	}
	tie := make([]float32, 4096)
	for i := range tie {
		tie[i] = 1.5
	}
	out = append(out, tie)
	dup := randVec(50000)
	dup[777], dup[43210] = 1e6, 1e6
	out = append(out, dup)
	neg := randVec(8192)
	for i := range neg {
		neg[i] = -float32(math.Abs(float64(neg[i]))) - 10
	}
	neg[8191] = -1
	out = append(out, neg)
	inf := randVec(3000)
	for i := 0; i < len(inf); i += 3 {
		inf[i] = float32(math.Inf(-1))
	}
	out = append(out, inf)
	last := randVec(151936)
	last[len(last)-1] = 1e9
	out = append(out, last)
	return out
}

func ArgmaxRef(v []float32) int { return argmaxF32(v) }

func CheckArgmaxParity(probes [][]float32, incumbent, candidate func([]float32) (int, error)) HotKernelParity {
	p := HotKernelParity{Probes: len(probes), Mode: "bit-exact-index"}
	for i, v := range probes {
		want := ArgmaxRef(v)
		inc, err := incumbent(v)
		if err != nil {
			p.Mismatches = append(p.Mismatches, fmt.Sprintf("probe %d n=%d incumbent error: %v", i, len(v), err))
			continue
		}
		got, err := candidate(v)
		if err != nil {
			p.Mismatches = append(p.Mismatches, fmt.Sprintf("probe %d n=%d candidate error: %v", i, len(v), err))
			continue
		}
		if inc != want {
			p.Mismatches = append(p.Mismatches, fmt.Sprintf("probe %d n=%d incumbent=%d ref=%d", i, len(v), inc, want))
			continue
		}
		if got != inc {
			p.Mismatches = append(p.Mismatches, fmt.Sprintf("probe %d n=%d candidate=%d incumbent=%d", i, len(v), got, inc))
			continue
		}
		p.Matched++
	}
	p.Passed = p.Probes > 0 && p.Matched == p.Probes
	return p
}
