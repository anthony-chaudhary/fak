package model

import (
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/polymodel"
)

type ExpertCheckpointQuant int

const (
	ExpertCheckpointQ4K ExpertCheckpointQuant = iota
	ExpertCheckpointQ5K
	ExpertCheckpointQ6K
	ExpertCheckpointQ2K
	ExpertCheckpointQ3K
	ExpertCheckpointIQ2XXS
	ExpertCheckpointIQ2XS
	ExpertCheckpointIQ1M
)

func (q ExpertCheckpointQuant) String() string {
	switch q {
	case ExpertCheckpointQ5K:
		return "Q5_K"
	case ExpertCheckpointQ6K:
		return "Q6_K"
	case ExpertCheckpointQ2K:
		return "Q2_K"
	case ExpertCheckpointQ3K:
		return "Q3_K"
	case ExpertCheckpointQ4K:
		return "Q4_K"
	case ExpertCheckpointIQ2XXS:
		return "IQ2_XXS"
	case ExpertCheckpointIQ2XS:
		return "IQ2_XS"
	case ExpertCheckpointIQ1M:
		return "IQ1_M"
	}
	return fmt.Sprintf("ExpertCheckpointQuant(%d)", int(q))
}

func (q ExpertCheckpointQuant) blockGeometry() (weights, bytes int, ok bool) {
	switch q {
	case ExpertCheckpointQ4K:
		return qkK, q4kBlockBytes, true
	case ExpertCheckpointQ5K:
		return qkK, kindQ5K.blockBytes(), true
	case ExpertCheckpointQ6K:
		return qkK, kindQ6K.blockBytes(), true
	case ExpertCheckpointQ2K:
		return qkK, q2kBlockBytes, true
	case ExpertCheckpointQ3K:
		return qkK, q3kBlockBytes, true
	case ExpertCheckpointIQ2XXS:
		return qkK, iq2xxsBlockBytes, true
	case ExpertCheckpointIQ2XS:
		return qkK, iq2xsBlockBytes, true
	case ExpertCheckpointIQ1M:
		return qkK, iq1mBlockBytes, true
	}
	return 0, 0, false
}

type FusedExpertTensor struct {
	Name       string
	Layer      int
	Proj       string
	Arch       string
	Quant      ExpertCheckpointQuant
	Offset     int64
	Experts    int
	Rows, Cols int
}

type expertCheckpointEntry struct {
	shard  int
	fused  string
	expert int
	quant  ExpertCheckpointQuant
	rows   int
	cols   int
	nblk   int
	stride int64
	group  string
	proj   string
	layer  int
}

func (e expertCheckpointEntry) halKey(name string) string {
	if e.quant == ExpertCheckpointQ4K {
		return "q4k:" + name
	}
	return "kquant-raw:" + name
}

func (e expertCheckpointEntry) dtype() compute.Dtype {
	switch e.quant {
	case ExpertCheckpointQ5K:
		return compute.Q5_K
	case ExpertCheckpointQ6K:
		return compute.Q6_K
	case ExpertCheckpointQ2K:
		return compute.Q2_K
	case ExpertCheckpointQ3K:
		return compute.Q3_K
	case ExpertCheckpointIQ2XXS:
		return compute.IQ2_XXS
	case ExpertCheckpointIQ2XS:
		return compute.IQ2_XS
	case ExpertCheckpointIQ1M:
		return compute.IQ1_M
	default:
		return compute.Q4_K
	}
}

func (e expertCheckpointEntry) weight(name string, raw []byte) expertWeight {
	switch e.quant {
	case ExpertCheckpointQ5K:
		return expertWeight{name: name, kq: &kQuantTensor{out: e.rows, in: e.cols, nblk: e.nblk, kind: kindQ5K, raw: raw}}
	case ExpertCheckpointQ6K:
		return expertWeight{name: name, kq: &kQuantTensor{out: e.rows, in: e.cols, nblk: e.nblk, kind: kindQ6K, raw: raw}}
	case ExpertCheckpointQ2K:
		return expertWeight{name: name, kq: &kQuantTensor{out: e.rows, in: e.cols, nblk: e.nblk, kind: kindQ2K, raw: raw}}
	case ExpertCheckpointQ3K:
		return expertWeight{name: name, kq: &kQuantTensor{out: e.rows, in: e.cols, nblk: e.nblk, kind: kindQ3K, raw: raw}}
	case ExpertCheckpointIQ2XXS:
		return expertWeight{name: name, kq: &kQuantTensor{out: e.rows, in: e.cols, nblk: e.nblk, kind: kindIQ2XXS, raw: raw}}
	case ExpertCheckpointIQ2XS:
		return expertWeight{name: name, kq: &kQuantTensor{out: e.rows, in: e.cols, nblk: e.nblk, kind: kindIQ2XS, raw: raw}}
	case ExpertCheckpointIQ1M:
		return expertWeight{name: name, kq: &kQuantTensor{out: e.rows, in: e.cols, nblk: e.nblk, kind: kindIQ1M, raw: raw}}
	default:
		return expertWeight{name: name, q4: &q4kTensor{out: e.rows, in: e.cols, nblk: e.nblk, raw: raw}}
	}
}

type ExpertCheckpointTier struct {
	mu               sync.Mutex
	shards           []*ggufExpertSource
	index            map[string]expertCheckpointEntry
	deviceRingBudget int64

	retainedLayers map[int]bool

	overlays map[string]*ExpertSparseOverlay

	deviceOrderLayers   map[int]bool
	deviceOrderIndexed  int
	deviceOrderOverlays int

	pool      *polymodel.Pool
	host      map[polymodel.ModelID]expertWeight
	peak      int64
	loading   map[polymodel.ModelID]*expertCheckpointLoad
	coalesced int

	prefetchJobs int

	ready         map[polymodel.ModelID]expertCheckpointReady
	readyGen      uint64
	prefetched    int
	prefetchHits  int
	prefetchStale int
	readahead     ExpertCheckpointReadaheadStats

	reads     int
	hits      int
	evictions int
	failures  int
	bytesRead int64
	lastErr   error

	overlayRows  int
	overlayBytes int64
}

type expertCheckpointLoad struct {
	done    chan struct{}
	weight  expertWeight
	err     error
	waiters int
}

type expertCheckpointReady struct {
	weight expertWeight
	gen    uint64
}

var ErrExpertCheckpointLoadAborted = errors.New("model: expert checkpoint load owner aborted")

func NewExpertCheckpointTier(hostBytes int64) *ExpertCheckpointTier {
	if hostBytes < 0 {
		hostBytes = 0
	}
	return &ExpertCheckpointTier{
		index: map[string]expertCheckpointEntry{},
		pool:  polymodel.NewPool(hostBytes),
		host:  map[polymodel.ModelID]expertWeight{},
	}
}

func (t *ExpertCheckpointTier) ExpertLayerBytes() (layers []int, bytes []int64) {
	if t == nil {
		return nil, nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	sums := map[int]int64{}
	for _, entry := range t.index {
		sums[entry.layer] += entry.stride
	}
	for l := range sums {
		layers = append(layers, l)
	}
	sort.Ints(layers)
	bytes = make([]int64, len(layers))
	for i, l := range layers {
		bytes[i] = sums[l]
	}
	return layers, bytes
}

func (t *ExpertCheckpointTier) SetRetainedExpertLayers(layers map[int]bool) {
	if t == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if len(layers) == 0 {
		t.retainedLayers = nil
		return
	}
	set := make(map[int]bool, len(layers))
	for l, on := range layers {
		if on {
			set[l] = true
		}
	}
	t.retainedLayers = set
}

var ErrExpertCheckpointDeviceBudget = errors.New("model: checkpoint expert device ring budget refused")

type ExpertCheckpointDeviceBudgetError struct {
	Tensor string
	Bytes  int64
	Budget int64
}

func (e *ExpertCheckpointDeviceBudgetError) Error() string {
	return fmt.Sprintf("%v: tensor %s, bytes %d, budget %d", ErrExpertCheckpointDeviceBudget, e.Tensor, e.Bytes, e.Budget)
}

func (e *ExpertCheckpointDeviceBudgetError) Unwrap() error {
	return ErrExpertCheckpointDeviceBudget
}

func (t *ExpertCheckpointTier) SetDeviceRingBudget(bytes int64) error {
	if t == nil || bytes < 0 {
		return fmt.Errorf("%w: invalid device ring budget", ErrGGUFExpertMetadata)
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.deviceRingBudget > 0 {
		if bytes == t.deviceRingBudget {
			return nil
		}
		return &ExpertCheckpointDeviceBudgetError{Tensor: "sealed index", Bytes: t.deviceRingBudget, Budget: bytes}
	}
	if bytes == 0 {
		return nil
	}
	tensor, required, err := t.maxExpertGroupBytesLocked()
	if err != nil {
		return err
	}
	if bytes < required {
		return &ExpertCheckpointDeviceBudgetError{Tensor: tensor, Bytes: required, Budget: bytes}
	}
	t.deviceRingBudget = bytes
	return nil
}

func (t *ExpertCheckpointTier) DeviceRingBudget() int64 {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.deviceRingBudget
}

func (t *ExpertCheckpointTier) maxExpertGroupBytesLocked() (string, int64, error) {
	type groupGeometry struct {
		bytes       int64
		projections uint8
	}
	groups := make(map[string]groupGeometry)
	for name, entry := range t.index {
		var projection uint8
		switch entry.proj {
		case "gate_proj":
			projection = 1
		case "up_proj":
			projection = 2
		case "down_proj":
			projection = 4
		default:
			return "", 0, fmt.Errorf("%w: %s has unknown expert projection", ErrGGUFExpertMetadata, name)
		}
		group := groups[entry.group]
		if entry.group == "" || entry.stride <= 0 || group.projections&projection != 0 || group.bytes > math.MaxInt64-entry.stride {
			return "", 0, fmt.Errorf("%w: %s has invalid expert group geometry", ErrGGUFExpertMetadata, name)
		}
		group.bytes += entry.stride
		group.projections |= projection
		groups[entry.group] = group
	}
	if len(groups) == 0 {
		return "", 0, fmt.Errorf("%w: empty expert index", ErrGGUFExpertMetadata)
	}
	var tensor string
	var required int64
	for name, group := range groups {
		if group.projections != 7 && group.projections != 6 {
			return "", 0, fmt.Errorf("%w: %s has incomplete expert projections", ErrGGUFExpertMetadata, name)
		}
		if group.bytes > required || group.bytes == required && name < tensor {
			tensor, required = name, group.bytes
		}
	}
	return tensor, required, nil
}

func (t *ExpertCheckpointTier) Has(name string) bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	_, ok := t.index[name]
	t.mu.Unlock()
	return ok
}

func (t *ExpertCheckpointTier) AddShard(r io.ReaderAt, size int64, fused []FusedExpertTensor) error {
	return t.AddShardData(r, size, nil, fused)
}

func (t *ExpertCheckpointTier) AddShardData(r io.ReaderAt, size int64, data []byte, fused []FusedExpertTensor) error {
	if t == nil {
		return fmt.Errorf("%w: nil tier", ErrGGUFExpertMetadata)
	}
	descs := make([]ggufExpertTensorDesc, 0, len(fused))
	for _, f := range fused {
		blockWeights, blockBytes, ok := f.Quant.blockGeometry()
		if !ok {
			return fmt.Errorf("%w: %s declares unstageable representation %s",
				ErrGGUFExpertMetadata, f.Name, f.Quant)
		}
		if f.Layer < 0 {
			return fmt.Errorf("%w: %s declares negative layer %d", ErrGGUFExpertMetadata, f.Name, f.Layer)
		}
		if f.Proj == "" {
			return fmt.Errorf("%w: %s declares no projection", ErrGGUFExpertMetadata, f.Name)
		}
		descs = append(descs, ggufExpertTensorDesc{
			Name: f.Name, Offset: f.Offset, Experts: f.Experts, Rows: f.Rows, Cols: f.Cols,
			BlockWeights: blockWeights, BlockBytes: blockBytes,
		})
	}
	src, err := newGGUFExpertSource(r, size, descs)
	if err != nil {
		return err
	}
	src.enablePageCache(data)

	t.mu.Lock()
	defer t.mu.Unlock()
	if t.deviceRingBudget > 0 {
		return fmt.Errorf("%w: device ring budget seals expert index", ErrGGUFExpertMetadata)
	}
	shard := len(t.shards)
	staged := make(map[string]expertCheckpointEntry, len(fused)*8)
	for i, f := range fused {
		blockWeights, _, _ := f.Quant.blockGeometry()
		for e := 0; e < f.Experts; e++ {
			name := expertNameArch(f.Arch, f.Layer, e, f.Proj+".weight")
			if _, dup := t.index[name]; dup {
				return fmt.Errorf("%w: %s already indexed when adding %s", ErrGGUFExpertMetadata, name, f.Name)
			}
			if _, dup := staged[name]; dup {
				return fmt.Errorf("%w: %s indexed twice by shard %d", ErrGGUFExpertMetadata, name, shard)
			}
			stride, _ := src.expertStride(descs[i].Name) // validated at construction
			staged[name] = expertCheckpointEntry{
				shard: shard, fused: descs[i].Name, expert: e, quant: f.Quant,
				rows: f.Rows, cols: f.Cols, nblk: f.Cols / blockWeights, stride: stride,
				group: expertNameArch(f.Arch, f.Layer, e, "gate_proj.weight"), proj: f.Proj,
				layer: f.Layer,
			}
		}
	}
	t.shards = append(t.shards, src)
	for name, entry := range staged {
		t.index[name] = entry
	}
	return nil
}

type checkpointStaging struct {
	key   string
	mk    func() compute.Tensor
	dt    compute.Dtype
	bytes int64
}

func (t *ExpertCheckpointTier) staging(name string) (*checkpointStaging, bool) {
	return t.stagingForBackend(name, nil)
}

type borrowedExpertUploadBackend interface {
	SupportsBorrowedExpertUploads() bool
}

func (t *ExpertCheckpointTier) stagingForBackend(name string, be compute.Backend) (*checkpointStaging, bool) {
	if t == nil {
		return nil, false
	}
	t.mu.Lock()
	entry, indexed := t.index[name]
	t.mu.Unlock()
	if !indexed {
		return nil, false
	}
	if be != nil && (entry.quant == ExpertCheckpointIQ2XXS || entry.quant == ExpertCheckpointIQ2XS || entry.quant == ExpertCheckpointIQ1M) && !compute.BackendSupportsDeviceWeightDtype(be, entry.dtype()) {
		return nil, false
	}
	capability, capable := be.(borrowedExpertUploadBackend)
	borrowSafe := capable && capability.SupportsBorrowedExpertUploads()
	return &checkpointStaging{
		key: entry.halKey(name),
		mk: func() compute.Tensor {
			w, err := t.fault(name)
			if err != nil {
				panic("model: checkpoint expert read " + name + ": " + err.Error())
			}
			if w.borrowed && !borrowSafe {
				var raw []byte
				if w.q4 != nil {
					raw = w.q4.raw
				} else {
					raw = w.kq.raw
				}
				w = entry.weight(name, append([]byte(nil), raw...))
			}
			if w.q4 != nil {
				return compute.NewQ4K(compute.Default(), []int{w.q4.out, w.q4.in}, w.q4.raw)
			}
			if w.kq.kind == kindQ6K {
				return compute.NewQ6K(compute.Default(), []int{w.kq.out, w.kq.in}, w.kq.raw)
			}
			if w.kq.kind == kindQ2K {
				return compute.NewQ2K(compute.Default(), []int{w.kq.out, w.kq.in}, w.kq.raw)
			}
			if w.kq.kind == kindQ3K {
				return compute.NewQ3K(compute.Default(), []int{w.kq.out, w.kq.in}, w.kq.raw)
			}
			if w.kq.kind == kindIQ2XXS || w.kq.kind == kindIQ2XS || w.kq.kind == kindIQ1M {
				return compute.NewRawIQ(compute.Default(), entry.dtype(), []int{w.kq.out, w.kq.in}, w.kq.raw)
			}
			return compute.NewQ5K(compute.Default(), []int{w.kq.out, w.kq.in}, w.kq.raw)
		},
		dt:    entry.dtype(),
		bytes: entry.stride,
	}, true
}

var ErrExpertCheckpointBudget = errors.New("model: checkpoint expert exceeds the bounded host residency budget")

type ExpertCheckpointBudgetError struct {
	Tensor string
	Bytes  int64
	Budget int64
}

func (e *ExpertCheckpointBudgetError) Error() string {
	return fmt.Sprintf("%v: tensor %s (slab %d bytes) cannot be made resident within budget %d bytes",
		ErrExpertCheckpointBudget, e.Tensor, e.Bytes, e.Budget)
}

func (e *ExpertCheckpointBudgetError) Unwrap() error { return ErrExpertCheckpointBudget }
