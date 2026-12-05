package model

import "github.com/anthony-chaudhary/fak/internal/compute"

func (m *Model) residentDecodeRegions() [][]byte {
	regions := make([][]byte, 0, len(m.q4kw)+len(m.kqw)+1)
	seen := make(map[*byte]bool, len(m.q4kw)+len(m.kqw)+1)
	add := func(raw []byte) {
		if len(raw) == 0 {
			return
		}
		base := &raw[0]
		if seen[base] {
			return
		}
		seen[base] = true
		regions = append(regions, raw)
	}
	for _, qt := range m.q4kw {
		if qt != nil {
			add(qt.raw)
		}
	}
	if m.q4khead != nil { // a raw lm_head that q4kHeadName()/the q4kw map may not surface
		add(m.q4khead.raw)
	}
	for _, qt := range m.kqw { // the q4_k_m Q5_K/Q6_K minority, streamed by kQuantMatRows
		if qt != nil {
			add(qt.raw)
		}
	}
	return regions
}

func (m *Model) ApplyDecodeNUMAInterleave() string {
	res := compute.ApplyDecodeInterleave(m.residentDecodeRegions())
	m.numaInterleaveLabel = res.Label()
	return m.numaInterleaveLabel
}

func (m *Model) NUMAInterleaveLabel() string {
	if m.numaInterleaveLabel == "" {
		return "interleave=unrun"
	}
	return m.numaInterleaveLabel
}
