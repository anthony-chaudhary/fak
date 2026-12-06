package engine

import "github.com/anthony-chaudhary/fak/internal/engine/cachecap"

// This file re-exports the wire-neutral CacheCapability contract from
// internal/engine/cachecap so existing internal/engine callers compile unchanged
// while internal/gateway depends only on the leaf package.

type CacheVerdict = cachecap.CacheVerdict

const (
	CacheUnknown        = cachecap.CacheUnknown
	CachePassiveObserve = cachecap.CachePassiveObserve
	CacheActiveWarm     = cachecap.CacheActiveWarm
	CacheExactEvict     = cachecap.CacheExactEvict
	CachePrefixClone    = cachecap.CachePrefixClone
	CachePagedKV        = cachecap.CachePagedKV
)

func CacheVerdicts() []CacheVerdict {
	return cachecap.CacheVerdicts()
}

type CacheProvenance = cachecap.CacheProvenance

const (
	ProvenanceKernel   = cachecap.ProvenanceKernel
	ProvenanceProvider = cachecap.ProvenanceProvider
	ProvenanceContext  = cachecap.ProvenanceContext
	ProvenanceForecast = cachecap.ProvenanceForecast
)

func CacheProvenances() []CacheProvenance {
	return cachecap.CacheProvenances()
}

type CacheCapability = cachecap.CacheCapability

type CacheCapabilityProducer = cachecap.CacheCapabilityProducer
