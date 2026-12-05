package ggufload

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

// inkling2VRAMBudgetEnv caps the bytes bindInkling2Device may place on the
// device, overriding the free-memory probe.
const inkling2VRAMBudgetEnv = "FAK_INKLING2_VRAM_BUDGET_BYTES"

// inkling2VRAMHeadroomPct of the free reading, capped at
// inkling2VRAMHeadroomCap, is left for activations, KV cache, graph scratch and
// allocator rounding. The cap keeps a near-full card (Mini UD-Q3_K_XL on a
// 16 GiB card) from spilling experts that uploaded fine with no budget.
const (
	inkling2VRAMHeadroomPct = 15
	inkling2VRAMHeadroomCap = int64(1) << 30
)

type DeviceBudgetSpec struct {
	ModelFamily string
	BudgetEnv   string
	HeadroomPct int64
	HeadroomCap int64
}

func (s DeviceBudgetSpec) normalized() DeviceBudgetSpec {
	if s.ModelFamily == "" {
		s.ModelFamily = "model"
	}
	if s.HeadroomPct <= 0 {
		s.HeadroomPct = inkling2VRAMHeadroomPct
	}
	if s.HeadroomCap <= 0 {
		s.HeadroomCap = inkling2VRAMHeadroomCap
	}
	return s
}

func (s DeviceBudgetSpec) headroom(free int64) int64 {
	s = s.normalized()
	return min(free*s.HeadroomPct/100, s.HeadroomCap)
}

type DevicePlacementPlan struct {
	ModelFamily                        string
	BudgetBytes                        int64
	DenseBytes                         int64
	ResidentBytes                      int64
	ColdBytes                          int64
	MappedHostBytes                    int64
	MappedHostStacks, MappedHostLayers int
	ResidentLayers, ColdLayers         int

	RAMBytes, NVMeBytes         int64
	RAMLayers, NVMeLayers       int
	RAMBudgetBytes              int64
	RAMAvailableBytes           int64
	RAMNeededForAllExpertsBytes int64

	KVBytes int64
}

type Inkling2DevicePlacement = DevicePlacementPlan

func (p DevicePlacementPlan) FullyResident() bool { return p.ColdLayers == p.MappedHostLayers }

func (p DevicePlacementPlan) VRAMBytes() int64 { return p.DenseBytes + p.ResidentBytes }

func (p DevicePlacementPlan) Format(label string) string {
	if label == "" {
		label = p.ModelFamily
	}
	if label == "" {
		label = "inkling2"
	}
	tail := "no NVMe streaming"
	if p.NVMeBytes > 0 {
		tail = fmt.Sprintf("+%.0f GiB RAM would remove NVMe streaming", math.Ceil(inkling2GiB(p.RAMNeededForAllExpertsBytes)))
	}
	if p.KVBytes > 0 {
		tail += fmt.Sprintf("; kv cache %.2f GiB", inkling2GiB(p.KVBytes))
	}
	if p.MappedHostBytes > 0 {
		tail += fmt.Sprintf("; mapped-host experts %.2f GiB (%d stacks)", inkling2GiB(p.MappedHostBytes), p.MappedHostStacks)
	}
	return fmt.Sprintf("%s placement: vram %.1f GiB (dense+hot, %d expert layers), ram %.1f GiB (%d layers), nvme %.1f GiB (%d layers); %s",
		label, inkling2GiB(p.VRAMBytes()), p.ResidentLayers, inkling2GiB(p.RAMBytes), p.RAMLayers, inkling2GiB(p.NVMeBytes), p.NVMeLayers, tail)
}

func (p DevicePlacementPlan) String() string {
	return p.Format(p.ModelFamily)
}

func inkling2GiB(b int64) float64 { return float64(b) / (1 << 30) }

type DenseOverBudgetError struct {
	ModelFamily             string
	BudgetEnv               string
	DenseBytes, BudgetBytes int64
}

func (e *DenseOverBudgetError) Error() string {
	family := e.ModelFamily
	if family == "" {
		family = "inkling2"
	}
	env := e.BudgetEnv
	if env == "" {
		env = inkling2VRAMBudgetEnv
	}
	return fmt.Sprintf("%s: dense weights need %d bytes but the device budget is %d bytes (set %s to override)",
		family, e.DenseBytes, e.BudgetBytes, env)
}

type Inkling2DenseOverBudgetError struct {
	DenseBytes, BudgetBytes int64
}

func (e *Inkling2DenseOverBudgetError) Error() string {
	return (&DenseOverBudgetError{
		ModelFamily: "inkling2",
		BudgetEnv:   inkling2VRAMBudgetEnv,
		DenseBytes:  e.DenseBytes,
		BudgetBytes: e.BudgetBytes,
	}).Error()
}

func ResolveDeviceBudget(be compute.Backend, spec DeviceBudgetSpec, lookup func(string) (string, bool)) (int64, error) {
	spec = spec.normalized()
	if spec.BudgetEnv != "" && lookup != nil {
		if v, ok := lookup(spec.BudgetEnv); ok && strings.TrimSpace(v) != "" {
			n, err := strconv.ParseInt(strings.TrimSpace(v), 10, 64)
			if err != nil || n < 0 {
				return 0, fmt.Errorf("%s: %s=%q is not a non-negative byte count", spec.ModelFamily, spec.BudgetEnv, v)
			}
			return n, nil
		}
	}
	_, free, known := compute.DeviceMemoryInfo(be)
	if !known || free == compute.FreeUnknown || free < 0 {
		return -1, nil
	}
	return free - spec.headroom(free), nil
}

func inkling2DeviceHeadroom(free int64) int64 {
	return min(free*inkling2VRAMHeadroomPct/100, inkling2VRAMHeadroomCap)
}

func inkling2DeviceBudget(be compute.Backend, lookup func(string) (string, bool)) (int64, error) {
	return ResolveDeviceBudget(be, DeviceBudgetSpec{
		ModelFamily: "inkling2",
		BudgetEnv:   inkling2VRAMBudgetEnv,
		HeadroomPct: inkling2VRAMHeadroomPct,
		HeadroomCap: inkling2VRAMHeadroomCap,
	}, lookup)
}

// Inkling2KVOverBudgetError refuses a resident session whose device allocations cannot
// fit the memory left after the weights. Experts stay resident, so a smaller context
// is the only lever; MaxCtx is the largest context that fits (0 when none does).
type Inkling2KVOverBudgetError struct {
	Ctx, MaxCtx          int
	NeedBytes, FreeBytes int64
}

func (e *Inkling2KVOverBudgetError) Error() string {
	free := "unknown"
	if e.FreeBytes != compute.FreeUnknown {
		free = fmt.Sprintf("%d bytes", e.FreeBytes)
	}
	return fmt.Sprintf("inkling2: %d-token resident session needs %d bytes but free device memory is %s; the largest context that fits is %d (lower FAK_INKLING2_CTX)",
		e.Ctx, e.NeedBytes, free, e.MaxCtx)
}

// inkling2KVFit returns the KV bytes at ctx after checking KV plus other, the non-KV
// device allocations of the session, against free (compute.FreeUnknown when the device
// reports none). Unknown free refuses any ctx above the backend ceiling, naming that
// ceiling, rather than clamping silently. A known free refuses any ctx whose total
// exceeds free minus headroom, and MaxCtx is 0 when even the smallest accepted context
// would not fit. Speculative draft caches and verify state are allocated after the
// build and are not counted in other.
func inkling2KVFit(hp model.Inkling2LoopHParams, ctx int, batched bool, chunk int, other, free int64) (int64, error) {
	return inkling2KVFitDtype(hp, ctx, batched, chunk, false, other, free)
}

// inkling2KVFitDtype is inkling2KVFit with the global-slot caches f16 when half.
func inkling2KVFitDtype(hp model.Inkling2LoopHParams, ctx int, batched bool, chunk int, half bool, other, free int64) (int64, error) {
	dtype := Inkling2KVF32
	if half {
		dtype = Inkling2KVF16
	}
	return inkling2KVFitForDtype(hp, ctx, batched, chunk, dtype, other, free)
}

// inkling2KVFitForDtype is inkling2KVFit sized for dtype's global-slot caches
// (f32, f16, fp8, or nvfp4), refusing with Inkling2KVOverBudgetError when ctx does not fit.
func inkling2KVFitForDtype(hp model.Inkling2LoopHParams, ctx int, batched bool, chunk int, dtype Inkling2KVDType, other, free int64) (int64, error) {
	return inkling2KVFitFor(hp, ctx, batched, chunk, dtype, other, free)
}

// noteInkling2KVBytes records the KV bytes of a session built at ctx on its device
// placement. A ctx 0 cohort binding holds no KV and must not overwrite the resident
// session's figure.
func noteInkling2KVBytes(m *Inkling2LoopModel, ctx int, kv int64) {
	if ctx <= 0 {
		return
	}
	if s, ok := m.closer.(*inkling2DeviceSet); ok {
		s.mu.Lock()
		s.placement.KVBytes = kv
		s.mu.Unlock()
	}
}

// inkling2DeviceBytes estimates the device footprint of one uploaded matrix.
// Float weights are widened to F32; Q8_0 becomes int8 codes plus an f32 scale
// per 32 values; IQ4_NL rows are padded to 256 values. NVFP4 repacks to the
// same byte count it has in the GGUF.
func inkling2DeviceBytes(typ TensorType, rawLen, rows, cols int) int64 {
	if rows <= 0 || cols <= 0 {
		return 0
	}
	r, c := int64(rows), int64(cols)
	mul := func(a, b int64) int64 {
		if a > 0 && b > math.MaxInt64/a {
			return math.MaxInt64
		}
		return a * b
	}
	switch typ {
	case TensorF32, TensorF16, TensorBF16:
		return mul(mul(r, c), 4)
	case TensorQ8_0:
		n := mul(r, c)
		extra := (n / 32) * 4
		if n > math.MaxInt64-extra {
			return math.MaxInt64
		}
		return n + extra
	case TensorIQ4_NL:
		if rawLen <= 0 {
			return 0
		}
		padK := mul((c-1)/256+1, 256)
		return mul(int64(rawLen)/c, padK)
	default:
		if rawLen <= 0 {
			return 0
		}
		return int64(rawLen)
	}
}

// inkling2MatrixDeviceBytes is the device footprint of m, 0 when it stays host.
func inkling2MatrixDeviceBytes(m model.Inkling2LoopMatrix) int64 {
	q, ok := m.(*inkling2QuantMatrix)
	if !ok {
		return 0
	}
	switch q.typ {
	case TensorF32, TensorF16, TensorBF16:
		if q.rows*q.cols < inkling2HostDenseLimit {
			return 0
		}
	default:
		// Quantized and other dense-free formats always go to the device when resident.
	}
	return inkling2DeviceBytes(q.typ, len(q.raw), q.rows, q.cols)
}

func inkling2ExpertsDeviceBytes(e model.Inkling2LoopExperts) int64 {
	q, ok := e.(*inkling2QuantExperts)
	if !ok {
		return 0
	}
	return inkling2DeviceBytes(q.typ, len(q.raw), q.experts*q.rows, q.cols)
}

func PlanDevicePlacement(order []int, layerBytes []int64, denseBytes, budget int64, spec DeviceBudgetSpec) (resident []bool, p DevicePlacementPlan, err error) {
	spec = spec.normalized()
	p = DevicePlacementPlan{ModelFamily: spec.ModelFamily, BudgetBytes: budget, DenseBytes: denseBytes}
	if budget >= 0 && denseBytes > budget {
		return nil, p, &DenseOverBudgetError{
			ModelFamily: spec.ModelFamily,
			BudgetEnv:   spec.BudgetEnv,
			DenseBytes:  denseBytes,
			BudgetBytes: budget,
		}
	}
	resident = make([]bool, len(layerBytes))
	used := denseBytes
	for _, i := range order {
		if i < 0 || i >= len(layerBytes) {
			continue
		}
		b := layerBytes[i]
		if b == 0 {
			continue
		}
		if budget < 0 || used+b <= budget {
			resident[i] = true
			used += b
			p.ResidentBytes += b
			p.ResidentLayers++
			continue
		}
		p.ColdBytes += b
		p.ColdLayers++
	}
	return resident, p, nil
}

func inkling2PlanExpertResidency(order []int, layerBytes []int64, denseBytes, budget int64) (resident []bool, p Inkling2DevicePlacement, err error) {
	resident, p, err = PlanDevicePlacement(order, layerBytes, denseBytes, budget, DeviceBudgetSpec{
		ModelFamily: "inkling2",
		BudgetEnv:   inkling2VRAMBudgetEnv,
	})
	if err != nil {
		return nil, p, &Inkling2DenseOverBudgetError{DenseBytes: denseBytes, BudgetBytes: budget}
	}
	return resident, p, nil
}

// planInkling2Device sizes every upload bindInkling2Device would make, plans
// expert residency under budget, then tiers the cold stacks into RAM / NVMe,
// returning the RAM-tier regions for bind to prefetch once uploads are done.
func planInkling2Device(m *Inkling2LoopModel, budget int64) ([]bool, Inkling2DevicePlacement, [][]byte, error) {
	w := m.Weights
	dense := inkling2MatrixDeviceBytes(w.Output)
	for i := range w.Layers {
		lw := &w.Layers[i]
		for _, mm := range []model.Inkling2LoopMatrix{lw.Wq, lw.Wk, lw.Wv, lw.Wo, lw.Gate, lw.Rel,
			lw.SinkProj, lw.Router, lw.KConvProj, lw.VConvProj} {
			dense += inkling2MatrixDeviceBytes(mm)
		}
	}
	for i := range w.Controllers {
		cw := &w.Controllers[i]
		for c := range cw.Down {
			dense += inkling2MatrixDeviceBytes(cw.Down[c]) + inkling2MatrixDeviceBytes(cw.Gain[c]) + inkling2MatrixDeviceBytes(cw.Forget[c])
		}
	}
	layerBytes := make([]int64, len(w.Layers))
	for i := range w.Layers {
		layerBytes[i] = inkling2ExpertsDeviceBytes(w.Layers[i].GateUp) + inkling2ExpertsDeviceBytes(w.Layers[i].Down)
	}
	resident, p, err := inkling2PlanExpertResidency(inkling2ExpertResidencyOrder(m.HP, len(w.Layers)), layerBytes, dense, budget)
	if err != nil {
		return nil, p, nil, err
	}
	ram, err := applyInkling2RAMTier(m, resident, &p)
	if err != nil {
		return nil, p, nil, err
	}
	return resident, p, ram, nil
}

// Inkling2DevicePlacementOf returns the placement of a device-bound model.
func Inkling2DevicePlacementOf(m *Inkling2LoopModel) (Inkling2DevicePlacement, bool) {
	if m == nil {
		return Inkling2DevicePlacement{}, false
	}
	switch s := m.closer.(type) {
	case *inkling2DeviceSet:
		s.mu.Lock()
		defer s.mu.Unlock()
		return s.placement, true
	case *inkling2VMMSlabCloser:
		return s.placement, true
	default:
		return Inkling2DevicePlacement{}, false
	}
}

// inkling2ExpertsAllResident reports whether every non-nil expert stack is a
// device stack; the resident forward has no host-expert fallback.
func inkling2ExpertsAllResident(w *model.Inkling2LoopWeights) bool {
	if w == nil || len(w.Layers) == 0 {
		return false
	}
	for i := range w.Layers {
		for _, e := range []model.Inkling2LoopExperts{w.Layers[i].GateUp, w.Layers[i].Down} {
			if e == nil {
				continue
			}
			if _, ok := e.(*inkling2DeviceExperts); !ok {
				return false
			}
		}
	}
	return true
}
