package gateway

import "github.com/anthony-chaudhary/fak/internal/engine/cachecap"

func ReportEngineCacheCapability(p cachecap.CacheCapabilityProducer) cachecap.CacheCapability {
	if p == nil {
		return cachecap.CacheCapability{Verdict: cachecap.CacheUnknown, Provenance: cachecap.ProvenanceKernel}
	}
	cc := p.CacheCapability()
	if !cc.Verdict.Valid() {
		cc.Verdict = cachecap.CacheUnknown
	}
	if !cc.Provenance.Valid() {
		cc.Provenance = cachecap.ProvenanceKernel
	}
	if cc.Verdict.Active() && !cc.ColdPathCorrect {
		cc.Verdict = cachecap.CacheUnknown
	}
	return cc
}
