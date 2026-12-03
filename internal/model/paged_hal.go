package model

import (
	"fmt"
	"os"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// newHALKVStore selects the KV store for Backend-backed sessions. The default remains the
// backend's existing contiguous store; FAK_PAGED_KV=1 opts into a block-paged store:
// device-side paged KV on backends implementing compute.PagedKVBackend (e.g. CUDA), or
// the host block-paged allocator on cpu-ref.
func newHALKVStore(be compute.Backend, cfg Config) compute.KVStore {
	return newHALKVStoreAt(be, cfg, compute.KVPrecisionF32)
}

// newHALKVStoreAt is newHALKVStore at an explicit device KV tier. Only f32 reaches the
// paged store; SetDeviceKVPrecision refuses a 16-bit tier under FAK_PAGED_KV.
func newHALKVStoreAt(be compute.Backend, cfg Config, prec compute.KVPrecision) compute.KVStore {
	if !pagedHALKVEnabled() {
		kc := halKVConfig(cfg)
		kc.Precision = prec
		kc.GraphCapture, _ = cudaGraphCaptureEligible(cfg, be)
		return be.NewKV(kc)
	}
	if cfg.isGLMMoeDsa() {
		panic("model: FAK_PAGED_KV does not yet support GLM-DSA's separate index/state cache")
	}
	if pb, ok := be.(compute.PagedKVBackend); ok {
		kc := halKVConfig(cfg)
		kc.Precision = prec
		if kv, ok := pb.NewPagedKV(kc); ok {
			return kv
		}
		panic(fmt.Sprintf("model: FAK_PAGED_KV is not supported for backend %q with precision=%s head_dim=%d", be.Name(), prec, cfg.HeadDim))
	}
	if be.Name() != "cpu-ref" {
		panic("model: FAK_PAGED_KV is currently supported only on the cpu-ref and CUDA HAL paths")
	}
	return newPagedHALKV(be, cfg, envIntMin("FAK_PAGED_KV_BLOCK_TOKENS", 1, 16))
}

func pagedHALKVEnabled() bool {
	switch os.Getenv("FAK_PAGED_KV") {
	case "1", "true", "TRUE", "True", "on", "ON":
		return true
	default:
		return false
	}
}

// halKVConfig sizes the resident store to the layers that append to it: a Qwen3.5
// hybrid writes only its compact full-attention layers, so whole-store walks such as
// Evict never touch a never-populated linear-attention slot.
func halKVConfig(cfg Config) compute.KVConfig {
	return compute.KVConfig{
		NumLayers:  qwen35HALKVLayer(cfg, cfg.NumLayers),
		NumKVHeads: cfg.NumKVHeads,
		HeadDim:    cfg.HeadDim,
		RopeTheta:  cfg.RopeTheta,
	}
}

type pagedHALKV struct {
	be   compute.Backend
	cfg  Config
	kcfg compute.KVConfig
	pool *PagedKVPool
	seq  *PagedKV
	pos  []int
}

func newPagedHALKV(be compute.Backend, cfg Config, blockTokens int) *pagedHALKV {
	pool := NewPagedKVPoolWithRaw(cfg, blockTokens)
	return &pagedHALKV{
		be:   be,
		cfg:  cfg,
		kcfg: halKVConfig(cfg),
		pool: pool,
		seq:  pool.NewSequence(),
	}
}

func (k *pagedHALKV) KVConfig() compute.KVConfig { return k.kcfg }

func (k *pagedHALKV) AppendKV(layer int, kRaw, kRoPE, v compute.Tensor, pos int) {
	raw := k.hostRow("kRaw", kRaw)
	rope := k.hostRow("kRoPE", kRoPE)
	val := k.hostRow("v", v)
	k.seq.AppendLayerRaw(layer, rope, raw, val)
	if layer == 0 {
		k.pos = append(k.pos, pos)
	}
}

func (k *pagedHALKV) hostRow(name string, t compute.Tensor) []float32 {
	row := k.be.Read(t)
	if row == nil {
		panic("model: paged HAL KV requires host-readable " + name + " tensor")
	}
	if len(row) != k.kcfg.NumKVHeads*k.kcfg.HeadDim {
		panic("model: paged HAL KV row has wrong width")
	}
	return append([]float32(nil), row...)
}

func (k *pagedHALKV) Len() int { return len(k.pos) }

func (k *pagedHALKV) ResidentBytes() int64 {
	if k == nil || k.seq == nil {
		return 0
	}
	rows := int64(k.seq.Len()) * int64(k.cfg.NumLayers) * int64(k.kcfg.NumKVHeads*k.kcfg.HeadDim)
	return rows*3*int64(compute.F32.Bytes()) + int64(len(k.pos))*8
}

func (k *pagedHALKV) KeysView(layer int) compute.Tensor {
	return compute.NewF32(k.be, []int{k.seq.Len(), k.kcfg.NumKVHeads * k.kcfg.HeadDim}, k.seq.GatherK(layer))
}

func (k *pagedHALKV) ValuesView(layer int) compute.Tensor {
	return compute.NewF32(k.be, []int{k.seq.Len(), k.kcfg.NumKVHeads * k.kcfg.HeadDim}, k.seq.GatherV(layer))
}

func (k *pagedHALKV) Pos() []int { return append([]int(nil), k.pos...) }

func (k *pagedHALKV) Evict(from, n int) int {
	removed := k.seq.Evict(from, n, k.cfg)
	if removed == 0 {
		return 0
	}
	end := from + removed
	k.pos = append(k.pos[:from], k.pos[end:]...)
	for i := range k.pos {
		k.pos[i] = i
	}
	return removed
}

func (k *pagedHALKV) Clone() compute.KVStore {
	return &pagedHALKV{
		be:   k.be,
		cfg:  k.cfg,
		kcfg: k.kcfg,
		pool: k.pool,
		seq:  k.seq.Clone(),
		pos:  append([]int(nil), k.pos...),
	}
}

func (k *pagedHALKV) Free() {
	if k.seq != nil {
		k.seq.Free()
	}
	k.pos = nil
}
