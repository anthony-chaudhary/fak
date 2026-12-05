// SPDX-License-Identifier: Apache-2.0
package model

import (
	"errors"
	"expvar"
	"fmt"
	"log"
	"os"
	"sync"
	"sync/atomic"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

const (
	v41FP4Env = "FAK_V41_FP4"
	// v41FP4LaunchVar is the /debug/vars key for the device launch counter.
	v41FP4LaunchVar = "inference.v41_fp4_gemm_launches"
)

var errV41FP4NoTwin = errors.New("model: no V4.1 FP4 twin for projection")

// Cold multi-token attention calls the bound dense projection for these matrices.
var v41FP4Leaves = []string{
	"attn.wq_a.weight",
	"attn.wq_b.weight",
	"attn.wkv.weight",
}

// v41FP4Twins holds the resident NVFP4 payloads keyed by weight name.
type v41FP4Twins struct {
	owner   compute.Backend
	be      compute.V41FP4DenseBackend
	handles map[string]compute.V41FP4Handle
	bytes   int64
}

type v41FP4Holder struct {
	mu sync.Mutex
	// done records a completed scan of the model weights.
	done bool
	set  *v41FP4Twins
	warn sync.Once
}

// Serializes model holder creation and removal. Projection execution uses the bound set.
var v41FP4CreateMu sync.Mutex

func v41FP4Enabled() bool { return os.Getenv(v41FP4Env) == "1" }

// v41FP4Holder returns the Model's holder, creating it on first use.
func (m *Model) v41FP4Holder() *v41FP4Holder {
	v41FP4CreateMu.Lock()
	defer v41FP4CreateMu.Unlock()
	if m.fp4 == nil {
		m.fp4 = &v41FP4Holder{}
	}
	return m.fp4
}

func (m *Model) v41FP4EnsureTwins(be compute.Backend) (*v41FP4Twins, error) {
	if m == nil || !v41FP4Enabled() || !backendHasComparableIdentity(be) {
		return nil, nil
	}
	h := m.v41FP4Holder()
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.done {
		if h.set != nil && h.set.owner == be {
			return h.set, nil
		}
		return nil, nil
	}
	d, ok := compute.V41FP4DenseOf(be)
	if !ok || !d.V41FP4Available() {
		h.warn.Do(func() {
			log.Printf("WARNING: %s=1 but the NVFP4 dense MMA is not available yet (no sm_120f/sm_120a image, graph capture open, or stream fault); using the default dense path and retrying on later binds", v41FP4Env)
		})
		return nil, nil
	}
	set, err := m.buildV41FP4Twins(be, d)
	if err != nil {
		return nil, err
	}
	h.set, h.done = set, true
	return h.set, nil
}

func (m *Model) releaseV41FP4Twins() {
	if m == nil {
		return
	}
	v41FP4CreateMu.Lock()
	h := m.fp4
	m.fp4 = nil
	v41FP4CreateMu.Unlock()
	if h == nil {
		return
	}
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.set != nil {
		h.set.free()
		h.set = nil
	}
	h.done = true
}

func (m *Model) buildV41FP4Twins(owner compute.Backend, d compute.V41FP4DenseBackend) (*v41FP4Twins, error) {
	tw := &v41FP4Twins{owner: owner, be: d, handles: make(map[string]compute.V41FP4Handle)}
	for l := 0; l < m.Cfg.NumLayers; l++ {
		for _, leaf := range v41FP4Leaves {
			name := layerName(l, leaf)
			if err := tw.addTensor(m, name); err != nil {
				tw.free()
				return nil, fmt.Errorf("v41 fp4: prepare %s: %w", name, err)
			}
		}
	}
	if len(tw.handles) == 0 {
		return nil, nil
	}
	log.Printf("v41 fp4: built %d NVFP4 dense twins, %.1f MiB device payload", len(tw.handles), float64(tw.bytes)/(1<<20))
	publishV41FP4Launches(d)
	return tw, nil
}

func (tw *v41FP4Twins) free() {
	for _, weight := range tw.handles {
		weight.Free()
	}
}

func (tw *v41FP4Twins) addTensor(m *Model, name string) error {
	var (
		w       []float32
		out, in int
		err     error
		rawQ5K  []byte
		haveSrc bool
		kq      *kQuantTensor
	)
	switch {
	case m.q8w[name] != nil:
		q := m.q8w[name]
		out, in = q.out, q.in
		w = dequantQ8Tensor(q)
		haveSrc = true
	case m.kqw[name] != nil && m.kqw[name].kind == kindQ5K:
		kq = m.kqw[name]
		out, in = kq.out, kq.in
		rawQ5K, err = kq.materializeRaw()
		if err != nil {
			return err
		}
		w, err = compute.V41FP4DequantQ5K(rawQ5K, out, in)
		if err != nil {
			return err
		}
		haveSrc = true
	}
	if !haveSrc {
		return nil
	}
	packed, scales, ts := compute.QuantizeNVFP4Rows(w, out, in)
	h, err := tw.be.V41FP4UploadWeight(packed, scales, ts, out, in)
	if err != nil {
		return err
	}
	tw.handles[name] = h
	tw.bytes += int64(len(packed) + len(scales))
	return nil
}

func (set *v41FP4Twins) v41FP4Handle(name string, rows int) compute.V41FP4Handle {
	if rows <= 1 {
		return nil
	}
	if set == nil {
		return nil
	}
	return set.handles[name]
}

var v41FP4FirstGEMM sync.Once

func (set *v41FP4Twins) v41FP4DenseGEMM(name string, x compute.Tensor, rows int) (compute.Tensor, error) {
	if rows <= 1 {
		return compute.Tensor{}, fmt.Errorf("%w: %s rows=%d", errV41FP4NoTwin, name, rows)
	}
	var h compute.V41FP4Handle
	if set != nil {
		h = set.handles[name]
	}
	if h == nil {
		return compute.Tensor{}, fmt.Errorf("%w: %s rows=%d", errV41FP4NoTwin, name, rows)
	}
	y, err := set.be.V41FP4GEMM(h, x, rows)
	if err == nil {
		v41FP4FirstGEMM.Do(func() {
			log.Printf("v41 fp4: first prefill projection ran on the NVFP4 dense MMA (%s rows=%d); launch counter is expvar %s", name, rows, v41FP4LaunchVar)
		})
	}
	return y, err
}

type v41FP4LiveBox struct{ d compute.V41FP4DenseBackend }

var (
	v41FP4Live        atomic.Value
	v41FP4PublishOnce sync.Once
)

func publishV41FP4Launches(d compute.V41FP4DenseBackend) {
	v41FP4Live.Store(v41FP4LiveBox{d: d})
	v41FP4PublishOnce.Do(func() {
		expvar.Publish(v41FP4LaunchVar, expvar.Func(func() any {
			box, ok := v41FP4Live.Load().(v41FP4LiveBox)
			if !ok || box.d == nil {
				return nil
			}
			n, err := box.d.V41FP4LaunchCount()
			if err != nil {
				return nil
			}
			return n
		}))
	})
}

var v41FP4FallbackOnce sync.Once

// v41FP4NoteFallback logs the first refused NVFP4 launch; later refusals are silent.
func v41FP4NoteFallback(err error) {
	v41FP4FallbackOnce.Do(func() {
		log.Printf("v41 fp4: NVFP4 dense GEMM refused (%v); using the default dense path for this projection", err)
	})
}
