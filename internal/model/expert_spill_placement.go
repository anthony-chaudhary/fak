package model

import (
	"errors"
	"fmt"
	"sort"
	"strings"
)

func expertLayerIndex(name string) (int, bool) {
	const seg = "model.layers."
	i := strings.Index(name, seg)
	if i < 0 {
		return 0, false
	}
	rest := name[i+len(seg):]
	j := strings.IndexByte(rest, '.')
	if j <= 0 || j > 9 { // >9 digits is not a layer ordinal; refuse rather than overflow
		return 0, false
	}
	n := 0
	for k := 0; k < j; k++ {
		c := rest[k]
		if c < '0' || c > '9' {
			return 0, false
		}
		n = n*10 + int(c-'0')
	}
	return n, true
}

func (m *Model) MoEExpertLayers() []int {
	if m == nil {
		return nil
	}
	seen := map[int]bool{}
	note := func(name string) {
		if !isRoutedExpertTensor(name) {
			return
		}
		if l, ok := expertLayerIndex(name); ok {
			seen[l] = true
		}
	}
	for name := range m.q4kw {
		note(name)
	}
	for name := range m.q2w {
		note(name)
	}
	for name := range m.q8w {
		note(name)
	}
	for name := range m.kqw {
		note(name)
	}
	for name := range m.manifest {
		note(name)
	}
	if len(seen) == 0 {
		return nil
	}
	out := make([]int, 0, len(seen))
	for l := range seen {
		out = append(out, l)
	}
	sort.Ints(out)
	return out
}

func (m *Model) ExpertSpillBudgetFor(deviceBudgetBytes int64) (ExpertSpillBudget, bool) {
	replicated, expert, ok := m.MoEResidentWeightBytes()
	if !ok {
		return ExpertSpillBudget{}, false
	}
	layers := m.MoEExpertLayers()
	if len(layers) == 0 || expert <= 0 {
		return ExpertSpillBudget{}, false
	}
	n := int64(len(layers))

	layerCosts := make([]int64, len(layers))
	layerIdx := make(map[int]int, len(layers))
	for idx, l := range layers {
		layerIdx[l] = idx
	}
	addLayer := func(name string, b int64) {
		if b <= 0 || !isRoutedExpertTensor(name) {
			return
		}
		if l, ok := expertLayerIndex(name); ok {
			if idx, found := layerIdx[l]; found {
				layerCosts[idx] += b
			}
		}
	}
	for name, qt := range m.q4kw {
		addLayer(name, int64(len(qt.raw)))
	}
	for name, qt := range m.q2w {
		addLayer(name, int64(len(qt.raw))+int64(len(qt.q))+int64(len(qt.d))*4)
	}
	q8Mu.RLock()
	for name, qt := range m.q8w {
		addLayer(name, int64(len(qt.q))+int64(len(qt.d))*4)
	}
	q8Mu.RUnlock()
	tiedQ6K := m.tiedQ6KHead()
	for name, qt := range m.kqw {
		if qt == tiedQ6K {
			continue
		}
		addLayer(name, int64(len(qt.residentRawSnapshot())))
	}
	for name, meta := range m.manifest {
		addLayer(name, int64(meta.Nbytes))
	}

	return ExpertSpillBudget{
		MoELayers:           len(layers),
		ExpertBytesPerLayer: (expert + n - 1) / n,
		ExpertBytesByLayer:  layerCosts,
		DeviceBaseBytes:     replicated,
		BudgetBytes:         deviceBudgetBytes,
	}, true
}

func (b ExpertSpillBudget) RingBytesAt(n int) int64 {
	if n < 0 {
		n = 0
	}
	if n > b.MoELayers {
		n = b.MoELayers
	}
	avail := b.BudgetBytes - b.DeviceBaseBytes
	if avail <= 0 {
		return 0
	}
	var want int64
	if b.ExpertBytesByLayer != nil {
		for i := n; i < b.MoELayers; i++ {
			want += b.ExpertBytesByLayer[i]
		}
	} else {
		want = int64(b.MoELayers-n) * b.ExpertBytesPerLayer
	}
	if want < avail {
		return want
	}
	return avail
}

type ExpertSpillPlacement struct {
	// Budget is the sizing input this plan was resolved against (measured, per ExpertSpillBudgetFor).
	Budget    ExpertSpillBudget
	Fit       ExpertSpillFit
	RingBytes int64
	spilled   map[int]bool
	graded    bool
}

func (m *Model) ResolveExpertSpillPlacement(deviceBudgetBytes int64, userN int) (ExpertSpillPlacement, bool, error) {
	if m != nil && m.presolvedExpertSpill != nil {
		p := *m.presolvedExpertSpill
		if userN >= 0 && userN != p.Fit.SpillLayers {
			return ExpertSpillPlacement{}, false, fmt.Errorf("model: expert spill N = %d, but this model was loaded with a graded placement of N = %d; restart the serve with the matching grade", userN, p.Fit.SpillLayers)
		}
		return p, true, nil
	}
	b, ok := m.ExpertSpillBudgetFor(deviceBudgetBytes)
	if !ok {
		return ExpertSpillPlacement{}, false, nil
	}
	var (
		fit ExpertSpillFit
		err error
	)
	if userN < 0 {
		fit, err = AutoFitExpertSpill(b)
	} else {
		fit, err = ResolveExpertSpill(b, userN)
	}
	if err != nil {
		return ExpertSpillPlacement{}, false, err
	}
	return ExpertSpillPlacement{
		Budget:    b,
		Fit:       fit,
		RingBytes: b.RingBytesAt(fit.SpillLayers),
		spilled:   m.spilledExpertLayers(fit.SpillLayers),
	}, true, nil
}

func (m *Model) spilledExpertLayers(n int) map[int]bool {
	if n <= 0 {
		return nil
	}
	layers := m.MoEExpertLayers()
	if n >= len(layers) {
		return nil
	}
	spilled := make(map[int]bool, n)
	for _, l := range layers[:n] {
		spilled[l] = true
	}
	return spilled
}

func gradedExpertSpillPredicate(spilled map[int]bool) func(string) bool {
	if len(spilled) == 0 {
		return hostOffloadWeight
	}
	return func(name string) bool {
		if isSharedExpertWeight(name) {
			return false
		}
		if !isRoutedExpertWeight(name) {
			return false
		}
		l, ok := expertLayerIndex(name)
		if !ok {
			return true
		}
		return spilled[l]
	}
}

func (s *Session) ApplyExpertSpillPlacement(p ExpertSpillPlacement) {
	if s == nil {
		return
	}
	s.ExpertSpillLayers = p.Fit.SpillLayers
	s.ExpertRingBytes = p.RingBytes
	s.CPUOffloadExperts = p.Fit.SpillLayers > 0
	s.spillOnHost = gradedExpertSpillPredicate(p.spilled)
	// A graded plan that spills nothing (N=0) is not a grade: nothing is routed around the ring.
	s.expertSpillGraded = p.graded && p.spilled != nil
	s.armPrefillExpertWarmFromEnv()
}

func (s *Session) expertSpillOnHost() func(string) bool {
	if s.spillOnHost == nil {
		s.spillOnHost = gradedExpertSpillPredicate(s.M.spilledExpertLayers(s.ExpertSpillLayers))
	}
	return s.spillOnHost
}

var ErrExpertSpillUnfit = errors.New("model: graded expert spill does not fit the device budget")

func NewGradedExpertSpillPlacement(layers []int, layerBytes []int64, deviceBaseBytes, deviceBudgetBytes int64, userN int) (ExpertSpillPlacement, error) {
	if len(layers) == 0 || len(layers) != len(layerBytes) {
		return ExpertSpillPlacement{}, fmt.Errorf("model: graded expert spill needs one byte count per MoE layer (layers=%d bytes=%d)", len(layers), len(layerBytes))
	}
	var total int64
	for _, c := range layerBytes {
		if c < 0 || total > (1<<62)-c {
			return ExpertSpillPlacement{}, fmt.Errorf("model: graded expert spill: per-layer expert bytes out of range")
		}
		total += c
	}
	n := int64(len(layers))
	b := ExpertSpillBudget{
		MoELayers:           len(layers),
		ExpertBytesPerLayer: (total + n - 1) / n,
		ExpertBytesByLayer:  append([]int64(nil), layerBytes...),
		DeviceBaseBytes:     deviceBaseBytes,
		BudgetBytes:         deviceBudgetBytes,
	}
	var (
		fit ExpertSpillFit
		err error
	)
	if userN < 0 {
		fit, err = AutoFitExpertSpill(b)
	} else {
		fit, err = ResolveExpertSpill(b, userN)
	}
	if err != nil {
		return ExpertSpillPlacement{}, err
	}
	if !fit.Fits {
		return ExpertSpillPlacement{}, fmt.Errorf("%w: base %d + resident experts exceed budget %d at N = %d", ErrExpertSpillUnfit, deviceBaseBytes, deviceBudgetBytes, fit.SpillLayers)
	}
	ring := b.RingBytesAt(fit.SpillLayers)
	if fit.SpillLayers < len(layers) && ring <= 0 {
		return ExpertSpillPlacement{}, fmt.Errorf("%w: no device ring budget remains for the %d resident expert layer(s) at N = %d", ErrExpertSpillUnfit, len(layers)-fit.SpillLayers, fit.SpillLayers)
	}
	var spilled map[int]bool
	if fit.SpillLayers > 0 {
		spilled = make(map[int]bool, fit.SpillLayers)
		for _, l := range layers[:fit.SpillLayers] {
			spilled[l] = true
		}
	}
	return ExpertSpillPlacement{Budget: b, Fit: fit, RingBytes: ring, spilled: spilled, graded: true}, nil
}

func (m *Model) SetExpertSpillPlacement(p ExpertSpillPlacement) {
	if m == nil {
		return
	}
	m.presolvedExpertSpill = &p
}

func (s *Session) expertSpilledTransient(name string) bool {
	return s != nil && s.expertSpillGraded && s.CPUOffloadExperts && s.Backend != nil &&
		isRoutedExpertWeight(name) && s.expertSpillOnHost()(name)
}

func (s *Session) expertSpilledHostCompute(name string) bool {
	return s.expertSpilledTransient(name) && s.expertHostDecodeStep && s.M != nil &&
		s.M.HostExpertPackedWorkers() > 0 && s.M.hostPackedTierOnly(name) && s.M.expertCheckpoint.deviceOrderHostExpert(name)
}

func (m *Model) hostPackedTierOnly(name string) bool {
	for _, n := range expertProjectionSiblings(name) {
		if _, present := m.manifest[n]; present {
			return false
		}
		if _, _, resident := m.residentShape(n); resident {
			return false
		}
		if !m.expertCheckpoint.Has(n) {
			return false
		}
	}
	return true
}

func expertProjectionSiblings(name string) []string {
	for _, set := range [...][3]string{
		{".w1.weight", ".w3.weight", ".w2.weight"},
		{".gate_proj.weight", ".up_proj.weight", ".down_proj.weight"},
	} {
		for _, suffix := range set {
			if strings.HasSuffix(name, suffix) {
				stem := name[:len(name)-len(suffix)]
				return []string{stem + set[0], stem + set[1], stem + set[2]}
			}
		}
	}
	return []string{name}
}

func (p ExpertSpillPlacement) SpilledLayerOrdinals() []int {
	if len(p.spilled) == 0 {
		return nil
	}
	out := make([]int, 0, len(p.spilled))
	for l := range p.spilled {
		out = append(out, l)
	}
	sort.Ints(out)
	return out
}
