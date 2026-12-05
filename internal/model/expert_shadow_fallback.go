package model

import "fmt"

const ShadowNMSECeiling = 0.20

type ShadowExpert struct {
	Layer        int     `json:"layer"`
	Expert       int     `json:"expert"`
	Bytes        int64   `json:"bytes"`
	NMSE         float64 `json:"nmse"`
	NMSEMeasured bool    `json:"nmse_measured"`
	lastUse      uint64
}

// shadowKey identifies one routed expert within a layer.
type shadowKey struct {
	layer  int
	expert int
}

type ShadowCacheStats struct {
	Enabled         bool  `json:"enabled"`
	BudgetBytes     int64 `json:"budget_bytes"`
	Bytes           int64 `json:"bytes"`
	Count           int   `json:"count"`
	PeakBytes       int64 `json:"peak_bytes"`
	PeakCount       int   `json:"peak_count"`
	Hits            int   `json:"hits"`
	Exact           int   `json:"exact"`
	GuardRejections int   `json:"guard_rejections"`
	Lookups         int   `json:"lookups"`
	Evictions       int   `json:"evictions"`
	Admissions      int   `json:"admissions"`
}

type ShadowCache struct {
	budget  int64
	shadows map[shadowKey]ShadowExpert
	clock   uint64

	bytes     int64
	peakBytes int64
	peakCount int

	hits            int
	exact           int
	guardRejections int
	lookups         int
	evictions       int
	admissions      int
}

func NewShadowCache(budgetBytes int64) *ShadowCache {
	c := &ShadowCache{shadows: map[shadowKey]ShadowExpert{}}
	if budgetBytes > 0 {
		c.budget = budgetBytes
	}
	return c
}

func (c *ShadowCache) Enabled() bool { return c != nil && c.budget > 0 }

// Stats returns the cache's observable accounting.
func (c *ShadowCache) Stats() ShadowCacheStats {
	if c == nil {
		return ShadowCacheStats{}
	}
	return ShadowCacheStats{
		Enabled:         c.Enabled(),
		BudgetBytes:     c.budget,
		Bytes:           c.bytes,
		Count:           len(c.shadows),
		PeakBytes:       c.peakBytes,
		PeakCount:       c.peakCount,
		Hits:            c.hits,
		Exact:           c.exact,
		GuardRejections: c.guardRejections,
		Lookups:         c.lookups,
		Evictions:       c.evictions,
		Admissions:      c.admissions,
	}
}

type ShadowAdmitResult struct {
	Admitted bool   `json:"admitted"`
	Reason   string `json:"reason"`
	// NMSE is the measured NMSE the guard judged, echoed for the caller's receipt.
	NMSE float64 `json:"nmse"`
	// Evicted lists the shadows displaced to make room, in eviction order.
	Evicted []ShadowExpert `json:"evicted,omitempty"`
}

func (c *ShadowCache) AdmitShadowExpert(s ShadowExpert) ShadowAdmitResult {
	if c == nil || !c.Enabled() {
		return ShadowAdmitResult{Admitted: false, Reason: "shadow cache disabled"}
	}
	if s.NMSE < 0 || !finiteFloat(s.NMSE) {
		return ShadowAdmitResult{Admitted: false, Reason: fmt.Sprintf("shadow NMSE %.6g is not a finite measurement", s.NMSE)}
	}
	if !s.NMSEMeasured {
		return ShadowAdmitResult{Admitted: false, Reason: "shadow NMSE unmeasured"}
	}
	if s.NMSE > ShadowNMSECeiling {
		return ShadowAdmitResult{Admitted: false, NMSE: s.NMSE,
			Reason: fmt.Sprintf("shadow NMSE %.6g exceeds ceiling %.6g", s.NMSE, ShadowNMSECeiling)}
	}
	if s.Bytes <= 0 {
		return ShadowAdmitResult{Admitted: false, Reason: fmt.Sprintf("shadow bytes %d must be positive", s.Bytes)}
	}
	if s.Bytes > c.budget {
		return ShadowAdmitResult{Admitted: false, NMSE: s.NMSE,
			Reason: fmt.Sprintf("shadow bytes %d exceed cache budget %d", s.Bytes, c.budget)}
	}
	key := shadowKey{s.Layer, s.Expert}
	if old, ok := c.shadows[key]; ok {
		c.bytes -= old.Bytes
		delete(c.shadows, key)
	}
	evicted := c.evictToFit(s.Bytes)
	c.clock++
	s.lastUse = c.clock
	c.shadows[key] = s
	c.bytes += s.Bytes
	c.admissions++
	if c.bytes > c.peakBytes {
		c.peakBytes = c.bytes
	}
	if len(c.shadows) > c.peakCount {
		c.peakCount = len(c.shadows)
	}
	return ShadowAdmitResult{Admitted: true, NMSE: s.NMSE, Evicted: evicted}
}

func (c *ShadowCache) evictToFit(weightBytes int64) []ShadowExpert {
	var evicted []ShadowExpert
	for c.bytes+weightBytes > c.budget && len(c.shadows) > 0 {
		var (
			victim shadowKey
			found  bool
		)
		for k, s := range c.shadows {
			if !found || s.lastUse < c.shadows[victim].lastUse ||
				(s.lastUse == c.shadows[victim].lastUse && shadowKeyLess(k, victim)) {
				victim, found = k, true
			}
		}
		if !found {
			break
		}
		evicted = append(evicted, c.shadows[victim])
		c.bytes -= c.shadows[victim].Bytes
		delete(c.shadows, victim)
		c.evictions++
	}
	return evicted
}

// shadowKeyLess is the deterministic tie-break for equal last-use: lower layer, then lower expert.
func shadowKeyLess(a, b shadowKey) bool {
	if a.layer != b.layer {
		return a.layer < b.layer
	}
	return a.expert < b.expert
}

func (c *ShadowCache) ShadowLookup(layer, expert int) (ShadowExpert, bool) {
	if c == nil || !c.Enabled() {
		return ShadowExpert{}, false
	}
	s, ok := c.shadows[shadowKey{layer, expert}]
	if !ok {
		return ShadowExpert{}, false
	}
	c.clock++
	s.lastUse = c.clock
	c.shadows[shadowKey{layer, expert}] = s
	return s, true
}

type ExpertMissPolicy struct {
	// Enabled turns the shadow path on. False (the zero value) is the pre-#1299 behavior exactly.
	Enabled                bool
	Cache                  *ShadowCache
	ShadowComputeCostBytes int64
}

// ExpertMissResolution names the two closed outcomes of a miss.
type ExpertMissResolution int

const (
	MissResolveExact ExpertMissResolution = iota
	// MissResolveShadow computes from the resident low-precision copy.
	MissResolveShadow
)

func (r ExpertMissResolution) String() string {
	if r == MissResolveShadow {
		return "shadow"
	}
	return "exact"
}

type ExpertMissRequest struct {
	Layer  int
	Expert int
	// ExactLoadBytes / ExactLoadLatencyNanos are the exact-from-disk cost this miss would pay.
	ExactLoadBytes        int64
	ExactLoadLatencyNanos int64
}

type ExpertMissDecision struct {
	Resolution ExpertMissResolution `json:"resolution"`
	// NMSE is the quality of the shadow actually selected; it is 0 when Resolution is exact.
	NMSE        float64 `json:"nmse"`
	ShadowBytes int64   `json:"shadow_bytes"`
	// LatencySavedNanos is the exact-load latency the shadow choice avoids, or 0 for exact.
	LatencySavedNanos int64  `json:"latency_saved_nanos"`
	Reason            string `json:"reason"`
}

func (p ExpertMissPolicy) ResolveExpertMiss(req ExpertMissRequest) ExpertMissDecision {
	if !p.Enabled {
		return ExpertMissDecision{Resolution: MissResolveExact, Reason: "shadow fallback disabled"}
	}
	s, ok := p.Cache.ShadowLookup(req.Layer, req.Expert)
	if !ok {
		p.Cache.noteLookup(MissResolveExact, false)
		return ExpertMissDecision{Resolution: MissResolveExact,
			Reason: fmt.Sprintf("no shadow held for expert %d in layer %d", req.Expert, req.Layer)}
	}
	if !s.NMSEMeasured || !finiteFloat(s.NMSE) || s.NMSE < 0 || s.NMSE > ShadowNMSECeiling {
		p.Cache.noteLookup(MissResolveExact, true)
		return ExpertMissDecision{Resolution: MissResolveExact, NMSE: s.NMSE, ShadowBytes: s.Bytes,
			Reason: fmt.Sprintf("shadow NMSE %.6g not within measured ceiling %.6g; exact (fail closed)",
				s.NMSE, ShadowNMSECeiling)}
	}
	shadowCost := p.ShadowComputeCostBytes
	if shadowCost < 0 {
		shadowCost = 0
	}
	if shadowCost >= req.ExactLoadBytes {
		p.Cache.noteLookup(MissResolveExact, false)
		return ExpertMissDecision{Resolution: MissResolveExact, NMSE: s.NMSE, ShadowBytes: s.Bytes,
			Reason: fmt.Sprintf("shadow compute %d B not cheaper than exact load %d B; exact",
				shadowCost, req.ExactLoadBytes)}
	}
	p.Cache.noteLookup(MissResolveShadow, false)
	return ExpertMissDecision{
		Resolution:        MissResolveShadow,
		NMSE:              s.NMSE,
		ShadowBytes:       s.Bytes,
		LatencySavedNanos: req.ExactLoadLatencyNanos,
		Reason: fmt.Sprintf("shadow NMSE %.6g <= %.6g and compute %d B < exact load %d B; %d ns avoided",
			s.NMSE, ShadowNMSECeiling, shadowCost, req.ExactLoadBytes, req.ExactLoadLatencyNanos),
	}
}

func (c *ShadowCache) noteLookup(r ExpertMissResolution, guardReject bool) {
	if c == nil {
		return
	}
	c.lookups++
	switch {
	case r == MissResolveShadow:
		c.hits++
	case guardReject:
		c.guardRejections++
	default:
		c.exact++
	}
}

// finiteFloat reports whether v is neither NaN nor an infinity.
func finiteFloat(v float64) bool {
	return v == v && v-v == 0
}
