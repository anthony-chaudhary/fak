package gateway

import "github.com/anthony-chaudhary/fak/internal/engine"

func ReportEngineCacheCapability(p engine.CacheCapabilityProducer) engine.CacheCapability {
	if p == nil {
		return engine.CacheCapability{Verdict: engine.CacheUnknown, Provenance: engine.ProvenanceKernel}
	}
	cc := p.CacheCapability()
	if !cc.Verdict.Valid() {
		cc.Verdict = engine.CacheUnknown
	}
	if !cc.Provenance.Valid() {
		cc.Provenance = engine.ProvenanceKernel
	}
	if cc.Verdict.Active() && !cc.ColdPathCorrect {
		cc.Verdict = engine.CacheUnknown
	}
	return cc
}
