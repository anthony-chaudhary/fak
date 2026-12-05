package model

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type WeightDeltaKind uint8

const (
	WeightDeltaLoRAAdapterAdd WeightDeltaKind = iota
)

func (k WeightDeltaKind) String() string {
	switch k {
	case WeightDeltaLoRAAdapterAdd:
		return "lora_adapter_add"
	default:
		return fmt.Sprintf("unknown_weight_delta_kind(%d)", uint8(k))
	}
}

type WeightDeltaKVCompat uint8

const (
	// KVCompatCompatible: spans stamped under prior epochs remain servable.
	KVCompatCompatible WeightDeltaKVCompat = iota
	// KVCompatEpochBump: spans stamped under prior epochs must not be served.
	KVCompatEpochBump
)

func (c WeightDeltaKVCompat) String() string {
	switch c {
	case KVCompatCompatible:
		return "compatible"
	case KVCompatEpochBump:
		return "epoch_bump"
	default:
		return fmt.Sprintf("unknown_kv_compat(%d)", uint8(c))
	}
}

// WeightDelta is one typed, CAS-named mutation against a live weight state.
type WeightDelta struct {
	Kind       WeightDeltaKind     // closed set; unknown kinds fail with ErrUnknownWeightDeltaKind
	BaseDigest string              // CAS guard: the state digest the delta was computed against
	Adapters   []*LoRAAdapter      // KindLoRAAdapterAdd: factors composed additively, in add order
	KVCompat   WeightDeltaKVCompat // declared impact on KV spans stamped under earlier epochs
}

// WeightDeltaReceipt is the per-apply witness: a delta without a receipt did not happen.
type WeightDeltaReceipt struct {
	Kind         WeightDeltaKind // meaningful for applies; zero for reverts
	BaseDigest   string          // state digest before the transition
	ResultDigest string          // state digest after the transition (the delta's CAS identity)
	KVCompat     WeightDeltaKVCompat
	MovedBytes   int64 // materialized patched-tensor bytes resident after the transition
	EpochFrom    uint64
	EpochTo      uint64
	NoOp         bool // true when the delta was already active (idempotent re-apply)
	Reverted     bool // true when the transition restored the last-known-good state
}

type WeightEpochStamp struct {
	Generation uint64
	Digest     string
}

var (
	// ErrUnknownWeightDeltaKind: the delta's kind is outside the closed set.
	ErrUnknownWeightDeltaKind = errors.New("model: unknown weight-delta kind")
	// ErrEmptyWeightDelta: the delta carries no adapters to apply.
	ErrEmptyWeightDelta             = errors.New("model: weight delta carries no adapters")
	ErrWeightDeltaBaseMismatch      = errors.New("model: weight-delta base digest does not match the live weight state")
	ErrWeightDeltaTargetNotResident = errors.New("model: weight-delta target is not an f32-resident 2-D weight")
	// ErrWeightDeltaRevertEmpty: Revert with an empty active chain.
	ErrWeightDeltaRevertEmpty         = errors.New("model: nothing to revert: weight-state history is empty")
	ErrPatchedWeightQuantStoreRefused = errors.New("model: patched weight cannot be served from a quantized store (delta layer serves f32 and Q8_0 only)")
)

type WeightDeltaSource struct {
	m     *Model
	be    compute.Backend
	base  *ModelWeightSource
	invFP string // base-inventory fingerprint: the state-digest seed

	mu      sync.RWMutex
	epoch   uint64                // monotonic generation; never reused or rewound
	digest  string                // content identity of the current state
	active  []WeightDelta         // committed chain, in apply order (deduplicated by payload)
	patched map[string][]float32  // materialized patched f32 per target name (nil when none)
	decls   []WeightDeltaKVCompat // decls[i] = the declaration of the transition that produced epoch i+1
	q8cache map[string]*q8Tensor  // memoized on-demand Q8_0 of patched f32; cleared on every transition
}

func NewWeightDeltaSource(m *Model, be compute.Backend) *WeightDeltaSource {
	if be == nil {
		be = compute.Default()
	}
	invFP := baseInventoryFingerprint(m)
	return &WeightDeltaSource{
		m:      m,
		be:     be,
		base:   m.WeightSource(be),
		invFP:  invFP,
		digest: baseStateDigest(invFP),
	}
}

func baseInventoryFingerprint(m *Model) string {
	names := make([]string, 0, len(m.manifest))
	for name := range m.manifest {
		names = append(names, name)
	}
	sort.Strings(names)
	h := sha256.New()
	for _, name := range names {
		io.WriteString(h, name)
		io.WriteString(h, "\x00")
		for _, d := range m.manifest[name].Shape {
			fmt.Fprintf(h, "%d,", d)
		}
		io.WriteString(h, "\n")
	}
	return hex.EncodeToString(h.Sum(nil))
}

func baseStateDigest(invFP string) string {
	sum := sha256.Sum256([]byte(invFP))
	return hex.EncodeToString(sum[:])
}

func (s *WeightDeltaSource) stateDigestOf(active []WeightDelta) string {
	if len(active) == 0 {
		return baseStateDigest(s.invFP)
	}
	h := sha256.New()
	io.WriteString(h, s.invFP)
	for _, d := range active {
		h.Write([]byte{byte(d.Kind)})
		for _, a := range d.Adapters {
			if a == nil {
				continue
			}
			var buf [8]byte
			binary.LittleEndian.PutUint32(buf[:4], uint32(a.In))
			binary.LittleEndian.PutUint32(buf[4:], uint32(a.Out))
			h.Write(buf[:])
			binary.LittleEndian.PutUint32(buf[:4], uint32(a.Rank))
			h.Write(buf[:4])
			binary.LittleEndian.PutUint64(buf[:], math.Float64bits(a.Alpha))
			h.Write(buf[:])
			io.WriteString(h, a.Target)
			writeF32s(h, a.A)
			writeF32s(h, a.B)
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func writeF32s(h io.Writer, v []float32) {
	for _, f := range v {
		var b [4]byte
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(f))
		_, _ = h.Write(b[:])
	}
}

func f32sEqual(a, b []float32) bool {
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

func weightDeltaSamePayload(a, b WeightDelta) bool {
	if a.Kind != b.Kind || len(a.Adapters) != len(b.Adapters) {
		return false
	}
	for i := range a.Adapters {
		x, y := a.Adapters[i], b.Adapters[i]
		if x == nil || y == nil {
			if x != y {
				return false
			}
			continue
		}
		if x.Target != y.Target || x.Adapter != y.Adapter || x.In != y.In || x.Out != y.Out || x.Rank != y.Rank || x.Alpha != y.Alpha {
			return false
		}
		if !f32sEqual(x.A, y.A) || !f32sEqual(x.B, y.B) {
			return false
		}
	}
	return true
}

func targetNames(d WeightDelta) []string {
	seen := map[string]bool{}
	var out []string
	for _, a := range d.Adapters {
		if a != nil && !seen[a.Target] {
			seen[a.Target] = true
			out = append(out, a.Target)
		}
	}
	sort.Strings(out)
	return out
}

func (s *WeightDeltaSource) materialize(active []WeightDelta) (map[string][]float32, error) {
	targets := map[string]bool{}
	for _, d := range active {
		for _, a := range d.Adapters {
			if a != nil {
				targets[a.Target] = true
			}
		}
	}
	if len(targets) == 0 {
		return nil, nil
	}
	out := make(map[string][]float32, len(targets))
	for target := range targets {
		w := append([]float32(nil), s.m.tensor(target)...)
		set := NewLoRASet()
		for _, d := range active {
			for _, a := range d.Adapters {
				if a == nil || a.Target != target {
					continue
				}
				if err := set.Add(a); err != nil {
					return nil, err
				}
			}
		}
		if err := set.MergeInto(target, w); err != nil {
			return nil, err
		}
		out[target] = w
	}
	return out, nil
}

func movedBytes(patched map[string][]float32) int64 {
	var n int64
	for _, w := range patched {
		n += int64(len(w)) * 4
	}
	return n
}

func (s *WeightDeltaSource) Epoch() uint64 {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.epoch
}

// Digest reports the content identity of the current weight state.
func (s *WeightDeltaSource) Digest() string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return s.digest
}

func (s *WeightDeltaSource) Stamp() WeightEpochStamp {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return WeightEpochStamp{Generation: s.epoch, Digest: s.digest}
}

func (s *WeightDeltaSource) DeclarationsSince(stamped uint64) []WeightDeltaKVCompat {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if stamped >= uint64(len(s.decls)) {
		return nil
	}
	return s.decls[stamped:]
}

func (s *WeightDeltaSource) Apply(d WeightDelta) (WeightDeltaReceipt, error) {
	if d.Kind != WeightDeltaLoRAAdapterAdd {
		return WeightDeltaReceipt{}, fmt.Errorf("%w: %v", ErrUnknownWeightDeltaKind, d.Kind)
	}
	if len(d.Adapters) == 0 {
		return WeightDeltaReceipt{}, ErrEmptyWeightDelta
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	for _, prev := range s.active {
		if weightDeltaSamePayload(prev, d) {
			return WeightDeltaReceipt{
				Kind: d.Kind, BaseDigest: s.digest, ResultDigest: s.digest,
				KVCompat: d.KVCompat, MovedBytes: movedBytes(s.patched),
				EpochFrom: s.epoch, EpochTo: s.epoch, NoOp: true,
			}, nil
		}
	}

	if d.BaseDigest != s.digest {
		return WeightDeltaReceipt{}, ErrWeightDeltaBaseMismatch
	}

	for _, a := range d.Adapters {
		if a == nil {
			return WeightDeltaReceipt{}, fmt.Errorf("%w: nil adapter", ErrWeightDeltaTargetNotResident)
		}
		meta, ok := s.m.manifest[a.Target]
		if !ok || len(meta.Shape) != 2 {
			return WeightDeltaReceipt{}, fmt.Errorf("%w: %q", ErrWeightDeltaTargetNotResident, a.Target)
		}
		if a.Out != meta.Shape[0] || a.In != meta.Shape[1] {
			return WeightDeltaReceipt{}, fmt.Errorf("model: lora %q adapter dims [out=%d,in=%d] != base %q [out=%d,in=%d]",
				a.Adapter, a.Out, a.In, a.Target, meta.Shape[0], meta.Shape[1])
		}
	}

	nextActive := append(append([]WeightDelta{}, s.active...), d)
	candidate, err := s.materialize(nextActive)
	if err != nil {
		return WeightDeltaReceipt{}, err
	}
	resultDigest := s.stateDigestOf(nextActive)

	fromDigest := s.digest
	s.active = nextActive
	s.patched = candidate
	s.digest = resultDigest
	s.epoch++
	s.decls = append(s.decls, d.KVCompat)
	s.q8cache = nil
	return WeightDeltaReceipt{
		Kind: d.Kind, BaseDigest: fromDigest, ResultDigest: s.digest,
		KVCompat: d.KVCompat, MovedBytes: movedBytes(candidate),
		EpochFrom: s.epoch - 1, EpochTo: s.epoch,
	}, nil
}

func (s *WeightDeltaSource) Revert() (WeightDeltaReceipt, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.active) == 0 {
		return WeightDeltaReceipt{}, ErrWeightDeltaRevertEmpty
	}
	// Materialize FIRST: a failure leaves the state exactly as it was.
	prevActive := s.active[:len(s.active)-1]
	candidate, err := s.materialize(prevActive)
	if err != nil {
		return WeightDeltaReceipt{}, err
	}
	fromDigest := s.digest
	s.active = prevActive
	s.patched = candidate
	s.digest = s.stateDigestOf(prevActive)
	s.epoch++
	s.decls = append(s.decls, KVCompatEpochBump) // a revert is a weight change: spans stamped between prev and now refuse
	s.q8cache = nil
	return WeightDeltaReceipt{
		BaseDigest: fromDigest, ResultDigest: s.digest,
		MovedBytes: movedBytes(candidate),
		EpochFrom:  s.epoch - 1, EpochTo: s.epoch, Reverted: true,
	}, nil
}

func (s *WeightDeltaSource) Weight(name string, want compute.Dtype) (compute.Tensor, error) {
	switch want {
	case compute.F32, compute.F16, compute.BF16, compute.Q8_0:
	default:
		if s.isPatched(name) {
			return compute.Tensor{}, fmt.Errorf("%w: %s", ErrPatchedWeightQuantStoreRefused, name)
		}
		return s.base.Weight(name, want)
	}

	s.mu.RLock()
	p, ok := s.patched[name]
	var cached *q8Tensor
	if want == compute.Q8_0 && ok {
		cached = s.q8cache[name]
	}
	s.mu.RUnlock()

	if !ok {
		return s.base.Weight(name, want)
	}
	if want == compute.Q8_0 {
		if cached != nil {
			return compute.NewQ8(s.be, []int{cached.out, cached.in}, cached.q, cached.d, qBlk), nil
		}
		meta := s.m.manifest[name] // present: Apply validated it
		qt := quantizeQ8(p, meta.Shape[0], meta.Shape[1])
		s.mu.Lock()
		if s.q8cache == nil {
			s.q8cache = map[string]*q8Tensor{}
		}
		s.q8cache[name] = qt
		s.mu.Unlock()
		return compute.NewQ8(s.be, []int{meta.Shape[0], meta.Shape[1]}, qt.q, qt.d, qBlk), nil
	}
	meta := s.m.manifest[name]
	return compute.NewF32(s.be, append([]int(nil), meta.Shape...), p), nil
}

// isPatched reports whether the name has a materialized patched form.
func (s *WeightDeltaSource) isPatched(name string) bool {
	s.mu.RLock()
	defer s.mu.RUnlock()
	_, ok := s.patched[name]
	return ok
}

var _ compute.WeightSource = (*WeightDeltaSource)(nil)

func (m *Model) SetWeightDeltaSource(wds *WeightDeltaSource) {
	if m == nil {
		return
	}
	m.wds = wds
}

func (m *Model) WeightEpoch() WeightEpochStamp {
	if m == nil {
		return WeightEpochStamp{}
	}
	if m.wds != nil {
		return m.wds.Stamp()
	}
	return WeightEpochStamp{Digest: baseStateDigest(baseInventoryFingerprint(m))}
}

func LoadLoRADelta(dir, baseDigest string, kvCompat WeightDeltaKVCompat) (WeightDelta, error) {
	set := NewLoRASet()
	if err := AddLoRAAdapter(set, dir); err != nil {
		return WeightDelta{}, err
	}
	out := WeightDelta{Kind: WeightDeltaLoRAAdapterAdd, BaseDigest: baseDigest, KVCompat: kvCompat}
	for _, target := range set.Targets() {
		for _, a := range set.activeFor(target) {
			out.Adapters = append(out.Adapters, a)
		}
	}
	if len(out.Adapters) == 0 {
		return WeightDelta{}, ErrEmptyWeightDelta
	}
	return out, nil
}
