package ctxmmu

type ExpertResidencyAdvisor interface {
	Heat(layer, expert int) float64
	Admit(chHeat, vHeat float64) bool
	HotSet() []ExpertAccess
	ObservedCount() int
	MarkResident(layer, expert int)
	ClearResident(layer, expert int)
}

func NewExpertResidencyPolicyWithAdvisor(opts ExpertResidencyOptions, backing ResidencyBacking, advisor ExpertResidencyAdvisor) (*ExpertResidencyPolicy, error) {
	p, err := NewExpertResidencyPolicy(opts, backing)
	if err != nil {
		return nil, err
	}
	p.advisor = advisor
	return p, nil
}

func (p *ExpertResidencyPolicy) WarmStartFromAdvisor() int {
	if p == nil || p.advisor == nil {
		return 0
	}
	seeded := 0
	for _, u := range p.advisor.HotSet() {
		if u.Layer < 0 || u.Expert < 0 {
			continue
		}
		key := expertResidencyKey{u.Layer, u.Expert}
		if p.resident.has(key) {
			continue
		}
		d, ok := p.load(key.layer, key.expert)
		if !ok {
			continue
		}
		if p.resident.usedBytes()+d.Bytes > p.resident.budgetBytes() {
			break
		}
		p.promote(key, d)
		seeded++
	}
	return seeded
}

func SizeTransientRing(observed, hotSet int, avgExpertBytes, capBytes int64) int64 {
	if observed <= 0 || avgExpertBytes <= 0 || capBytes <= 0 {
		return 0
	}
	cold := observed - hotSet
	if cold <= 0 {
		return 0
	}
	n := int64(cold)
	if n > capBytes/avgExpertBytes {
		return capBytes
	}
	return n * avgExpertBytes
}
