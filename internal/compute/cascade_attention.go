package compute

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"
)

type CascadeArchKind uint8

const (
	CascadeArchGQA CascadeArchKind = iota
	CascadeArchHybrid
	CascadeArchMLA
	CascadeArchQwen38 = CascadeArchHybrid
)

type CascadeAttentionParams struct {
	Arch     CascadeArchKind
	Heads    int
	KVHeads  int
	HeadDim  int
	KeyDim   int
	ValueDim int
	Window   int
	PrefLen  int
	PrefCap  int
	SufCap   int
	Scale    float32
	HasSink  bool
	KVHalf   bool
}

func (p CascadeAttentionParams) effectiveKeyDim() int {
	if p.KeyDim > 0 {
		return p.KeyDim
	}
	return p.HeadDim
}

func (p CascadeAttentionParams) effectiveValueDim() int {
	if p.ValueDim > 0 {
		return p.ValueDim
	}
	return p.HeadDim
}

func (p CascadeAttentionParams) validate() error {
	if p.Heads <= 0 || p.KVHeads <= 0 {
		return fmt.Errorf("cascade attention: invalid heads=%d kvHeads=%d", p.Heads, p.KVHeads)
	}
	if p.Heads%p.KVHeads != 0 {
		return fmt.Errorf("cascade attention: heads=%d not divisible by kvHeads=%d", p.Heads, p.KVHeads)
	}
	kd := p.effectiveKeyDim()
	vd := p.effectiveValueDim()
	if kd <= 0 || vd <= 0 {
		return fmt.Errorf("cascade attention: invalid keyDim=%d valueDim=%d", kd, vd)
	}
	if p.PrefLen < 0 || p.SufCap <= 0 {
		return fmt.Errorf("cascade attention: invalid prefLen=%d sufCap=%d", p.PrefLen, p.SufCap)
	}
	return nil
}

type SharedPrefixPool struct {
	mu       sync.RWMutex
	refs     atomic.Int64
	KVHeads  int
	KeyDim   int
	ValueDim int
	PrefLen  int
	PrefCap  int
	KVHalf   bool
	PrefK    []float32
	PrefV    []float32
}

func NewSharedPrefixPool(kvHeads, keyDim, valueDim, prefLen, prefCap int, kvHalf bool) (*SharedPrefixPool, error) {
	if kvHeads <= 0 || keyDim <= 0 || valueDim <= 0 || prefLen < 0 || prefCap < prefLen {
		return nil, fmt.Errorf("shared prefix pool: invalid geometry kvHeads=%d keyDim=%d valueDim=%d prefLen=%d prefCap=%d",
			kvHeads, keyDim, valueDim, prefLen, prefCap)
	}
	kStride := kvHeads * keyDim
	vStride := kvHeads * valueDim
	pool := &SharedPrefixPool{
		KVHeads:  kvHeads,
		KeyDim:   keyDim,
		ValueDim: valueDim,
		PrefLen:  prefLen,
		PrefCap:  prefCap,
		KVHalf:   kvHalf,
		PrefK:    make([]float32, prefCap*kStride),
		PrefV:    make([]float32, prefCap*vStride),
	}
	pool.refs.Store(1)
	return pool, nil
}

func (p *SharedPrefixPool) Acquire() int64 {
	return p.refs.Add(1)
}

func (p *SharedPrefixPool) Release() int64 {
	n := p.refs.Add(-1)
	if n <= 0 {
		p.mu.Lock()
		p.PrefK = nil
		p.PrefV = nil
		p.mu.Unlock()
	}
	return n
}

func (p *SharedPrefixPool) RefCount() int64 {
	return p.refs.Load()
}

func (p *SharedPrefixPool) LoadPrefix(k, v []float32) error {
	kNeed := p.PrefLen * p.KVHeads * p.KeyDim
	vNeed := p.PrefLen * p.KVHeads * p.ValueDim
	if len(k) < kNeed || len(v) < vNeed {
		return fmt.Errorf("shared prefix pool: short prefix k=%d (need %d) v=%d (need %d)", len(k), kNeed, len(v), vNeed)
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	copy(p.PrefK[:kNeed], k[:kNeed])
	copy(p.PrefV[:vNeed], v[:vNeed])
	return nil
}

func (p *SharedPrefixPool) MemoryBytes() int64 {
	elemBytes := int64(4)
	if p.KVHalf {
		elemBytes = 2
	}
	return int64(p.PrefCap) * int64(p.KVHeads) * int64(p.KeyDim+p.ValueDim) * elemBytes
}

type CascadeDevice interface {
	CascadeAttendBatch(params CascadeAttentionParams, pool *SharedPrefixPool, sufK, sufV, q, sinks, out []float32, positions []int) error
}

var (
	cascadeDevicesMu sync.RWMutex
	cascadeDevices   = map[string]CascadeDevice{}
)

func RegisterCascadeDevice(name string, dev CascadeDevice) {
	cascadeDevicesMu.Lock()
	defer cascadeDevicesMu.Unlock()
	cascadeDevices[name] = dev
}

func LookupCascadeDevice(name string) (CascadeDevice, bool) {
	cascadeDevicesMu.RLock()
	defer cascadeDevicesMu.RUnlock()
	d, ok := cascadeDevices[name]
	return d, ok
}

func CascadeAttendCPU(params CascadeAttentionParams, q, sinks, prefK, prefV, sufK, sufV, out []float32, pos int) error {
	if err := params.validate(); err != nil {
		return err
	}
	kd := params.effectiveKeyDim()
	vd := params.effectiveValueDim()
	gqa := params.Heads / params.KVHeads
	kRowStride := params.KVHeads * kd
	vRowStride := params.KVHeads * vd
	scale := params.Scale
	if scale == 0 {
		scale = float32(1.0 / math.Sqrt(float64(kd)))
	}
	if len(q) < params.Heads*kd || len(out) < params.Heads*vd {
		return fmt.Errorf("cascade attention: short q=%d or out=%d", len(q), len(out))
	}
	if params.HasSink && len(sinks) < params.Heads {
		return fmt.Errorf("cascade attention: short sinks=%d < heads=%d", len(sinks), params.Heads)
	}

	if pos < 0 {
		return fmt.Errorf("cascade attention: invalid pos=%d", pos)
	}
	first := 0
	if params.Window > 0 && pos+1 > params.Window {
		first = pos + 1 - params.Window
	}
	prefEnd := params.PrefLen
	if pos+1 < prefEnd {
		prefEnd = pos + 1
	}
	if prefEnd > first {
		if len(prefK) < prefEnd*kRowStride || len(prefV) < prefEnd*vRowStride {
			return fmt.Errorf("cascade attention: short prefK=%d or prefV=%d", len(prefK), len(prefV))
		}
	}
	sufStart := params.PrefLen
	if first > sufStart {
		sufStart = first
	}
	if pos >= sufStart {
		maxSlot := 0
		for p := sufStart; p <= pos; p++ {
			if slot := (p - params.PrefLen) % params.SufCap; slot > maxSlot {
				maxSlot = slot
			}
		}
		if len(sufK) < (maxSlot+1)*kRowStride || len(sufV) < (maxSlot+1)*vRowStride {
			return fmt.Errorf("cascade attention: short sufK=%d or sufV=%d", len(sufK), len(sufV))
		}
	}

	acc := make([]float64, vd)
	for h := 0; h < params.Heads; h++ {
		kvh := h / gqa
		qh := q[h*kd : (h+1)*kd]
		m := math.Inf(-1)
		l := 0.0
		var sinkBias float32
		if params.HasSink {
			m = 0.0
			l = 1.0
			sinkBias = -sinks[h]
		}
		for i := range acc {
			acc[i] = 0
		}

		step := func(kr, vr []float32) {
			dot := float32(0)
			for i := 0; i < kd; i++ {
				dot += qh[i] * kr[i]
			}
			s := float64(dot*scale + sinkBias)
			mn := math.Max(m, s)
			a := math.Exp(m - mn)
			b := math.Exp(s - mn)
			l = l*a + b
			m = mn
			for i := 0; i < vd; i++ {
				acc[i] = acc[i]*a + b*float64(vr[i])
			}
		}

		for p := first; p < prefEnd; p++ {
			kOff := p*kRowStride + kvh*kd
			vOff := p*vRowStride + kvh*vd
			step(prefK[kOff:kOff+kd], prefV[vOff:vOff+vd])
		}
		for p := sufStart; p <= pos; p++ {
			slot := (p - params.PrefLen) % params.SufCap
			kOff := slot*kRowStride + kvh*kd
			vOff := slot*vRowStride + kvh*vd
			step(sufK[kOff:kOff+kd], sufV[vOff:vOff+vd])
		}

		oh := out[h*vd : (h+1)*vd]
		if l == 0 {
			for i := range oh {
				oh[i] = 0
			}
			continue
		}
		invL := 1.0 / l
		for i := 0; i < vd; i++ {
			oh[i] = float32(acc[i] * invL)
		}
	}
	return nil
}

func CascadeAttendBatchCPU(params CascadeAttentionParams, pool *SharedPrefixPool, sufK, sufV, q, sinks, out []float32, positions []int) error {
	if pool == nil {
		return fmt.Errorf("cascade attention batch: nil SharedPrefixPool")
	}
	if err := params.validate(); err != nil {
		return err
	}
	c := len(positions)
	if c == 0 {
		return nil
	}
	kd := params.effectiveKeyDim()
	vd := params.effectiveValueDim()
	qStride := params.Heads * kd
	oStride := params.Heads * vd
	skStride := params.SufCap * params.KVHeads * kd
	svStride := params.SufCap * params.KVHeads * vd

	pool.mu.RLock()
	defer pool.mu.RUnlock()
	if pool.PrefK == nil || pool.PrefV == nil {
		return fmt.Errorf("cascade attention batch: released SharedPrefixPool")
	}
	if len(q) < c*qStride || len(out) < c*oStride {
		return fmt.Errorf("cascade attention batch: short q=%d or out=%d", len(q), len(out))
	}
	if len(sufK) < c*skStride || len(sufV) < c*svStride {
		return fmt.Errorf("cascade attention batch: short sufK=%d or sufV=%d", len(sufK), len(sufV))
	}
	if params.HasSink && len(sinks) < c*params.Heads {
		return fmt.Errorf("cascade attention batch: short sinks=%d < %d", len(sinks), c*params.Heads)
	}

	for i := 0; i < c; i++ {
		var sinkRow []float32
		if params.HasSink {
			sinkRow = sinks[i*params.Heads : (i+1)*params.Heads]
		}
		if err := CascadeAttendCPU(
			params,
			q[i*qStride:(i+1)*qStride],
			sinkRow,
			pool.PrefK,
			pool.PrefV,
			sufK[i*skStride:(i+1)*skStride],
			sufV[i*svStride:(i+1)*svStride],
			out[i*oStride:(i+1)*oStride],
			positions[i],
		); err != nil {
			return fmt.Errorf("seq %d: %w", i, err)
		}
	}
	return nil
}
