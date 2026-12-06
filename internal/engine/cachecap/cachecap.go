package cachecap

type CacheVerdict string

const (
	CacheUnknown        CacheVerdict = "unknown"
	CachePassiveObserve CacheVerdict = "passive-observe"
	CacheActiveWarm     CacheVerdict = "active-warm"
	CacheExactEvict     CacheVerdict = "exact-evict"
	CachePrefixClone    CacheVerdict = "prefix-clone"
	CachePagedKV        CacheVerdict = "paged-kv"
)

func CacheVerdicts() []CacheVerdict {
	return []CacheVerdict{
		CacheUnknown,
		CachePassiveObserve,
		CacheActiveWarm,
		CacheExactEvict,
		CachePrefixClone,
		CachePagedKV,
	}
}

func (v CacheVerdict) Valid() bool {
	switch v {
	case CacheUnknown, CachePassiveObserve, CacheActiveWarm,
		CacheExactEvict, CachePrefixClone, CachePagedKV:
		return true
	default:
		return false
	}
}

func (v CacheVerdict) Active() bool {
	switch v {
	case CacheActiveWarm, CacheExactEvict, CachePrefixClone:
		return true
	default:
		return false
	}
}

type CacheProvenance string

const (
	ProvenanceKernel   CacheProvenance = "kernel"
	ProvenanceProvider CacheProvenance = "provider"
	ProvenanceContext  CacheProvenance = "context"
	ProvenanceForecast CacheProvenance = "forecast"
)

func CacheProvenances() []CacheProvenance {
	return []CacheProvenance{
		ProvenanceKernel,
		ProvenanceProvider,
		ProvenanceContext,
		ProvenanceForecast,
	}
}

func (p CacheProvenance) Valid() bool {
	switch p {
	case ProvenanceKernel, ProvenanceProvider, ProvenanceContext, ProvenanceForecast:
		return true
	default:
		return false
	}
}

type CacheCapability struct {
	Engine          string
	Verdict         CacheVerdict
	Provenance      CacheProvenance
	Evidence        string
	ColdPathCorrect bool
}

func (c CacheCapability) Valid() bool {
	return c.Verdict.Valid() && c.Provenance.Valid()
}

type CacheCapabilityProducer interface {
	CacheCapability() CacheCapability
}
