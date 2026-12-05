package model

import "fmt"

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
