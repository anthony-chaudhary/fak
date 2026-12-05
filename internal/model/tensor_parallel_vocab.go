package model

import "fmt"

func maskedVocabShardInput(s TPShard, ids []int) (local []int, mask []bool) {
	local = make([]int, len(ids))
	mask = make([]bool, len(ids))
	for i, id := range ids {
		if id >= s.Lo && id < s.Hi {
			local[i] = id - s.Lo
		} else {
			local[i] = 0   // upstream masked_input: out-of-band ids look up the shard's row 0...
			mask[i] = true // ...and are zeroed by masked_fill_ before the reduce
		}
	}
	return local, mask
}

func tpVocabPlan(cfg Config, ranks int) (TPPlan, error) {
	if ranks < 0 {
		return TPPlan{}, fmt.Errorf("model: vocab-parallel ranks = %d, want >= 0", ranks)
	}
	return NewTPPlan(cfg.VocabSize, clampRanks(ranks, cfg.VocabSize))
}

func (m *Model) requireTPVocabResidentF32() error {
	if m.Q2KEmbedding != nil {
		return fmt.Errorf("model: vocab-parallel embedding needs the unpacked f32 table (the Q2K packed-embedding store has no f32 rows to shard)")
	}
	if !m.has("model.embed_tokens.weight") {
		return fmt.Errorf("model: vocab-parallel embedding: model.embed_tokens.weight is not resident f32")
	}
	return nil
}

func (m *Model) requireTPHeadResidentF32() error {
	name := m.headName()
	if !m.has(name) {
		if m.hasWeight(name) {
			return fmt.Errorf("model: vocab-parallel head %s is quant-resident; the sharded band matmul slices raw f32 rows (quant-aware head sharding is a later lever)", name)
		}
		return fmt.Errorf("model: vocab-parallel head %s has no resident tensor", name)
	}
	if m.prism != nil && m.prism.weightWidth[name] != 0 {
		return fmt.Errorf("model: vocab-parallel head %s has a prism input transform; the sharded band matmul bypasses residentMatRows (prism-aware head sharding is a later lever)", name)
	}
	if m.lora != nil && len(m.lora.activeFor(name)) > 0 {
		return fmt.Errorf("model: vocab-parallel head %s has an active LoRA delta; the sharded band matmul bypasses residentMatRows' loraApply (LoRA-aware head sharding is a later lever)", name)
	}
	return nil
}

func (m *Model) tpEmbedShardPartials(ids []int, plan TPPlan) ([][][]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if err := m.requireTPVocabResidentF32(); err != nil {
		return nil, err
	}
	cfg := m.Cfg
	H := cfg.HiddenSize
	for _, id := range ids {
		if id < 0 || id >= cfg.VocabSize {
			return nil, fmt.Errorf("model: vocab-parallel embedding token id %d outside [0,%d)", id, cfg.VocabSize)
		}
	}
	embed := m.embedRows()
	seq := len(ids)
	rankPartials := make([][][]float32, len(plan.Shards))
	for r, s := range plan.Shards {
		lo, w := s.Lo, s.Width()
		rows := embed[lo*H : (lo+w)*H] // the rank's contiguous band of the table (zero-copy view)
		local, mask := maskedVocabShardInput(s, ids)
		part := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			row := make([]float32, H)
			copy(row, rows[local[t]*H:(local[t]+1)*H])
			if mask[t] {
				for i := range row {
					row[i] = 0 // upstream masked_fill_(input_mask.unsqueeze(-1), 0)
				}
			}
			part[t] = row
		}
		rankPartials[r] = part
	}
	return rankPartials, nil
}

func (m *Model) tpEmbedLayer(ids []int, plan TPPlan, coll Collective) ([][]float32, error) {
	parts, err := m.tpEmbedShardPartials(ids, plan)
	if err != nil {
		return nil, err
	}
	if coll == nil {
		coll = LocalCollective{}
	}
	H := m.Cfg.HiddenSize
	out := make([][]float32, len(ids))
	for t := range ids {
		col := make([][]float32, len(parts))
		for r := range parts {
			col[r] = parts[r][t]
		}
		row, err := coll.AllReduceSum(col)
		if err != nil {
			return nil, fmt.Errorf("model: vocab-parallel embedding reduce: %w", err)
		}
		if len(row) != H {
			return nil, fmt.Errorf("model: vocab-parallel embedding reduce produced %d elements, want hidden %d", len(row), H)
		}
		scaleEmbedInPlace(row, m.Cfg)
		out[t] = row
	}
	return out, nil
}

func (m *Model) tpHeadBandPartials(xf [][]float32, plan TPPlan) ([][][]float32, error) {
	if err := plan.Validate(); err != nil {
		return nil, err
	}
	if plan.Dim != m.Cfg.VocabSize {
		return nil, fmt.Errorf("model: vocab-parallel head plan.Dim = %d, want vocab = %d", plan.Dim, m.Cfg.VocabSize)
	}
	if err := m.requireTPHeadResidentF32(); err != nil {
		return nil, err
	}
	H := m.Cfg.HiddenSize
	head := m.tensor(m.headName())
	seq := len(xf)
	rankPartials := make([][][]float32, len(plan.Shards))
	for r, s := range plan.Shards {
		band := shardWeightRows(head, H, s.Lo, s.Hi) // the rank's zero-copy [w,H] row band
		w := s.Width()
		part := make([][]float32, seq)
		for t := 0; t < seq; t++ {
			if len(xf[t]) != H {
				return nil, fmt.Errorf("model: vocab-parallel head position %d hidden length = %d, want %d", t, len(xf[t]), H)
			}
			part[t] = matRows(band, xf[t], w, H)
		}
		rankPartials[r] = part
	}
	return rankPartials, nil
}

func (m *Model) tpHeadLogits(x [][]float32, plan TPPlan, coll Collective) ([][]float32, error) {
	if coll == nil {
		coll = LocalCollective{}
	}
	seq := len(x)
	xf := make([][]float32, seq)
	for t := range x {
		xf[t] = m.finalNorm(x[t])
	}
	parts, err := m.tpHeadBandPartials(xf, plan)
	if err != nil {
		return nil, err
	}
	out := make([][]float32, seq)
	for t := 0; t < seq; t++ {
		col := make([][]float32, len(parts))
		for r := range parts {
			col[r] = parts[r][t]
		}
		logits, err := coll.AllGather(col, plan)
		if err != nil {
			return nil, fmt.Errorf("model: vocab-parallel head gather: %w", err)
		}
		if len(logits) != m.Cfg.VocabSize {
			return nil, fmt.Errorf("model: vocab-parallel head gather produced %d logits, want vocab %d", len(logits), m.Cfg.VocabSize)
		}
		logitScaleInPlace(logits, m.Cfg)
		out[t] = logits
	}
	return out, nil
}
