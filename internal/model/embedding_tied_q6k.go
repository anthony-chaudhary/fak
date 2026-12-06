package model

import (
	"fmt"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

var halLMHeadMu sync.RWMutex

const tiedEmbeddingName = "model.embed_tokens.weight"

func (b *QuantBuilder) SetTiedQ6KEmbedding(shape []int, raw []byte) error {
	if err := b.refuseV41(); err != nil {
		return err
	}
	if b.built {
		return fmt.Errorf("model: QuantBuilder already built")
	}
	if !b.tied {
		return fmt.Errorf("model: tied Q6_K embedding requires tie_word_embeddings")
	}
	b.started = true
	return b.m.attachTiedQ6KEmbedding(shape, raw)
}

// attachTiedQ6KEmbedding validates and installs the shared tied Q6_K table on m.
func (m *Model) attachTiedQ6KEmbedding(shape []int, raw []byte) error {
	if !m.Cfg.TieWordEmbeddings {
		return fmt.Errorf("model: tied Q6_K embedding requires tie_word_embeddings")
	}
	if len(shape) != 2 || shape[0] <= 0 || shape[1] <= 0 {
		return fmt.Errorf("model: tied Q6_K embedding shape %v is not [vocab, hidden]", shape)
	}
	vocab, hidden := shape[0], shape[1]
	if hidden%qkK != 0 {
		return fmt.Errorf("model: tied Q6_K embedding hidden %d is not divisible by %d", hidden, qkK)
	}
	if want := int64(vocab) * int64(hidden/qkK) * q6kBlockBytes; int64(len(raw)) != want {
		return fmt.Errorf("model: tied Q6_K embedding payload %d bytes, want %d", len(raw), want)
	}
	if m.Q2KEmbedding != nil {
		return fmt.Errorf("model: Q2KEmbedding already set")
	}
	if m.kqw[tiedEmbeddingName] != nil || m.kqw["lm_head.weight"] != nil {
		return fmt.Errorf("model: tied Q6_K embedding conflicts with an existing resident head")
	}
	qt := quantizeKQuantFromRaw(raw, vocab, hidden, kindQ6K)
	if m.kqw == nil {
		m.kqw = map[string]*kQuantTensor{}
	}
	m.kqw[tiedEmbeddingName] = qt
	m.Q2KEmbedding = &Q2KEmbedding{raw: qt.raw, vocab: vocab, hidden: hidden, format: packedEmbeddingQ6K}
	return nil
}

func (m *Model) tiedQ6KHead() *kQuantTensor {
	if m == nil || m.kqw == nil || m.Q2KEmbedding == nil || m.Q2KEmbedding.format != packedEmbeddingQ6K {
		return nil
	}
	qt := m.kqw[tiedEmbeddingName]
	if qt == nil || qt.kind != kindQ6K || len(qt.raw) == 0 || len(m.Q2KEmbedding.raw) == 0 || &qt.raw[0] != &m.Q2KEmbedding.raw[0] {
		return nil
	}
	return qt
}

func (m *Model) TiedQ6KEmbeddingShared() bool { return m.tiedQ6KHead() != nil }

func (m *Model) setHALLMHeadRoute(route string) {
	if m == nil {
		return
	}
	halLMHeadMu.Lock()
	m.halLMHeadRoute = route
	halLMHeadMu.Unlock()
}

func (m *Model) getHALLMHeadRoute() string {
	if m == nil {
		return ""
	}
	halLMHeadMu.RLock()
	route := m.halLMHeadRoute
	halLMHeadMu.RUnlock()
	return route
}

func halBackendSupportsQ6KHead(backend compute.Backend, qt *kQuantTensor, alreadyResident bool) bool {
	if backend == nil || qt == nil || qt.kind != kindQ6K {
		return false
	}
	caps := backend.Caps()
	if !caps.DeviceMemory || !caps.UploadDtype || !compute.BackendSupportsDeviceWeightDtype(backend, compute.Q6_K) {
		return false
	}
	if native, ok := backend.(compute.Qwen35MTPQ6KBackend); ok && !native.SupportsQ6KMatMul() {
		return false
	}
	bytes := kQuantResidentBytes(qt)
	if bytes <= 0 {
		return false
	}
	if capper, ok := backend.(weightBufferCapBackend); ok {
		if maxBytes := capper.MaxWeightBufferBytes(); maxBytes > 0 && bytes > maxBytes {
			return false
		}
	}
	if !alreadyResident {
		if _, free, known := compute.DeviceMemoryInfo(backend); known && free > 0 && bytes > free {
			return false
		}
	}
	return true
}

func (m *Model) BindHALLMHeadBackend(backend compute.Backend) string {
	if m == nil {
		return ""
	}
	if name := m.kqHeadName(); name != "" {
		if qt := m.kqw[name]; qt != nil && halBackendSupportsQ6KHead(backend, qt, false) {
			route := backend.Name() + "-q6k"
			m.setHALLMHeadRoute(route)
			return route
		}
	}
	m.setHALLMHeadRoute("")
	return m.LMHeadRoute()
}

func (m *Model) LMHeadRoute() string {
	if m == nil {
		return ""
	}
	if m.q4khead != nil || m.q4kw[m.q4kHeadName()] != nil {
		return "cpu-q4k"
	}
	if name := m.kqHeadName(); name != "" {
		if m.kqw[name].kind != kindQ6K {
			return "cpu-kquant"
		}
		if route := m.getHALLMHeadRoute(); route != "" {
			return route
		}
		if m.metalQ6KHeadResident(name) {
			return "metal-q6k"
		}
		return "cpu-q6k"
	}
	q8Mu.RLock()
	residentHead := m.residentHeadName()
	_, hasQ8 := m.q8w[m.headName()]
	q8Mu.RUnlock()
	if m.q2w[residentHead] != nil {
		return "cpu-q2"
	}
	if m.q4head != nil {
		return "cpu-q4"
	}
	if hasQ8 {
		return "cpu-q8"
	}
	if m.hasGPTQ("lm_head.weight") {
		return "cpu-gptq"
	}
	return "cpu-f32"
}
