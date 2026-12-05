package model

import (
	"fmt"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/polymodel"
	"github.com/anthony-chaudhary/fak/pkg/moecache"
)

type ExpertCacheTier int

const (
	// ExpertCacheTierVRAM is the bounded DEVICE-resident ring (R0) — the fastest rung.
	ExpertCacheTierVRAM ExpertCacheTier = iota
	ExpertCacheTierL2
	// ExpertCacheTierNVMe is the streamed backing store the L2 tier reads from.
	ExpertCacheTierNVMe
)

// String names the tier for a report, a ledger line or a log.
func (t ExpertCacheTier) String() string {
	switch t {
	case ExpertCacheTierL2:
		return "l2"
	case ExpertCacheTierNVMe:
		return "nvme"
	case ExpertCacheTierVRAM:
		return "vram"
	}
	return fmt.Sprintf("ExpertCacheTier(%d)", int(t))
}

// valid reports whether t is a member of the closed three-tier vocabulary.
func (t ExpertCacheTier) valid() bool {
	return t == ExpertCacheTierVRAM || t == ExpertCacheTierL2 || t == ExpertCacheTierNVMe
}

func (t ExpertCacheTier) MoETier() moecache.Tier {
	switch t {
	case ExpertCacheTierL2:
		return moecache.TierCheckpoint
	case ExpertCacheTierNVMe:
		return moecache.TierNVMe
	default:
		return moecache.TierDRAM
	}
}

const expertTierDefaultAlignBytes = 4096

var maxExpertTierInt = int(^uint(0) >> 1)

// maxExpertTierInt64 is MaxInt64, used to saturate an aligned end rather than wrap it negative.
var maxExpertTierInt64 = int64(^uint64(0) >> 1)

type ExpertNVMeGeometry struct {
	// AlignBytes is the alignment granularity. <= 0 means the 4096 default.
	AlignBytes int64 `json:"align_bytes"`
}

// align resolves the effective alignment, clamping to the int range pageAlignDown/pageAlignUp take.
func (g ExpertNVMeGeometry) align() int {
	a := g.AlignBytes
	if a <= 0 {
		a = expertTierDefaultAlignBytes
	}
	if a > int64(maxExpertTierInt) {
		return maxExpertTierInt
	}
	return int(a)
}

func (g ExpertNVMeGeometry) AlignedSpan(offset, length int64) (start, end int64) {
	if length < 0 {
		length = 0
	}
	var rawEnd int64
	if offset > maxExpertTierInt64-length {
		rawEnd = maxExpertTierInt64
	} else {
		rawEnd = offset + length
	}
	page := g.align()
	start = pageAlignDown(offset, page)
	end = pageAlignUp(rawEnd, page)
	if end < start {
		end = start
	}
	return start, end
}

func (g ExpertNVMeGeometry) AlignedReadLen(offset, length int64) int64 {
	start, end := g.AlignedSpan(offset, length)
	return end - start
}

type ExpertTierPolicy struct {
	// Enabled turns the policy on. It is the master gate; the knobs below are inert without it.
	Enabled bool  `json:"enabled"`
	L2Bytes int64 `json:"l2_bytes"`
	// NVMeAlignBytes is the alignment the NVMe geometry rounds to. <= 0 means the 4096 default.
	NVMeAlignBytes int64 `json:"nvme_align_bytes"`
	// PromoteOnMiss fills L2 from NVMe when a checkpoint fault lands and L2 has room.
	PromoteOnMiss bool `json:"promote_on_miss"`
}

type ExpertTierCounters struct {
	Hits            int   `json:"hits"`
	Reads           int   `json:"reads"`
	Bytes           int64 `json:"bytes"`
	Promotions      int   `json:"promotions"`
	Demotions       int   `json:"demotions"`
	PinnedPreserved int   `json:"pinned_preserved"`
}

type ExpertTierStats struct {
	Enabled bool `json:"enabled"`
	// VRAM/L2/NVMe are the three rungs, fastest first.
	VRAM            ExpertTierCounters    `json:"vram"`
	L2              ExpertTierCounters    `json:"l2"`
	NVMe            ExpertTierCounters    `json:"nvme"`
	L2ResidentBytes int64                 `json:"l2_resident_bytes"`
	L2ResidentCount int                   `json:"l2_resident_count"`
	PeakBytes       int64                 `json:"peak_bytes"`
	Ring            ExpertRingStats       `json:"ring"`
	Checkpoint      ExpertCheckpointStats `json:"checkpoint"`
}

type ExpertTierLedger struct {
	From            ExpertCacheTier `json:"from"`
	To              ExpertCacheTier `json:"to"`
	Promoted        bool            `json:"promoted"`
	Demoted         bool            `json:"demoted"`
	PreservedPinned int             `json:"preserved_pinned"`
	Reason          string          `json:"reason"`
	// Bytes is the aligned span moved by this decision (0 for a refusal that moved nothing).
	Bytes int64 `json:"bytes"`
}

type expertTierEntry struct {
	layer, expert int
	identity      bool
	bytes         int64
	lastUse       uint64
}

type expertTierState struct {
	pool  *polymodel.Pool
	l2    map[polymodel.ModelID]expertTierEntry
	clock uint64
	peak  int64

	promotions      int
	demotions       int
	preservedPinned int
	promotedBytes   int64
	demotedBytes    int64
}

func (s *Session) tierState() *expertTierState {
	if s.expertTier == nil {
		s.expertTier = &expertTierState{
			pool: polymodel.NewPool(s.ExpertTier.L2Bytes),
			l2:   map[polymodel.ModelID]expertTierEntry{},
		}
	}
	return s.expertTier
}

func (s *Session) PromoteExpertTier(name string, offset, length int64) (ExpertTierLedger, bool) {
	if s == nil || !s.ExpertTier.Enabled || !s.ExpertTier.PromoteOnMiss {
		return ExpertTierLedger{}, false
	}
	geo := ExpertNVMeGeometry{AlignBytes: s.ExpertTier.NVMeAlignBytes}
	start, end := geo.AlignedSpan(offset, length)
	span := end - start
	if span <= 0 {
		return ExpertTierLedger{
			From: ExpertCacheTierNVMe, To: ExpertCacheTierL2,
			Reason: fmt.Sprintf("empty aligned span for offset %d length %d", offset, length),
		}, false
	}
	st := s.tierState()
	id := polymodel.ModelID(name)
	if e, live := st.l2[id]; live {
		st.clock++
		e.lastUse = st.clock
		st.l2[id] = e
		st.pool.Touch(id)
		return ExpertTierLedger{
			From: ExpertCacheTierL2, To: ExpertCacheTierL2,
			Reason: "already resident in L2", Bytes: e.bytes,
		}, false
	}
	if budget := st.pool.Budget(); span > budget || st.pool.Used()+span > budget {
		return ExpertTierLedger{
			From: ExpertCacheTierNVMe, To: ExpertCacheTierL2, Bytes: span,
			Reason: fmt.Sprintf("l2 full: %d aligned bytes need %d used of %d", span, st.pool.Used(), budget),
		}, false
	}
	if _, err := st.pool.Admit(polymodel.Model{ID: id, WeightBytes: span}); err != nil {
		return ExpertTierLedger{
			From: ExpertCacheTierNVMe, To: ExpertCacheTierL2, Bytes: span,
			Reason: "l2 admit refused: " + err.Error(),
		}, false
	}
	layer, expert, ok := routedExpertIdentity(name)
	st.clock++
	st.l2[id] = expertTierEntry{layer: layer, expert: expert, identity: ok, bytes: span, lastUse: st.clock}
	st.promotions++
	st.promotedBytes += span
	if used := st.pool.Used(); used > st.peak {
		st.peak = used
	}
	return ExpertTierLedger{
		From: ExpertCacheTierNVMe, To: ExpertCacheTierL2, Promoted: true, Bytes: span,
		Reason: fmt.Sprintf("filled %d aligned bytes (offset %d length %d -> [%d,%d))", span, offset, length, start, end),
	}, true
}

func (s *Session) DemoteExpertTier() (ExpertTierLedger, bool) {
	if s == nil || !s.ExpertTier.Enabled || s.expertTier == nil || len(s.expertTier.l2) == 0 {
		return ExpertTierLedger{}, false
	}
	st := s.expertTier
	ids := make([]polymodel.ModelID, 0, len(st.l2))
	for id := range st.l2 {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool {
		ei, ej := st.l2[ids[i]], st.l2[ids[j]]
		if ei.lastUse != ej.lastUse {
			return ei.lastUse < ej.lastUse
		}
		return ids[i] < ids[j]
	})

	preserved := 0
	var victim polymodel.ModelID
	var victimEntry expertTierEntry
	found := false
	for _, id := range ids {
		e := st.l2[id]
		if e.identity && s.expertRing != nil && s.expertRing.isExpertPinned(e.layer, e.expert) {
			preserved++ // warm/pinned: never demoted, however cold its recency stamp
			continue
		}
		victim, victimEntry = id, e
		found = true
		break
	}
	if !found {
		st.preservedPinned += preserved
		return ExpertTierLedger{
			From: ExpertCacheTierL2, To: ExpertCacheTierNVMe, PreservedPinned: preserved,
			Reason: fmt.Sprintf("all %d l2 candidates pinned; demoted nothing", preserved),
		}, false
	}
	delete(st.l2, victim)
	st.pool.Evict(victim)
	st.demotions++
	st.demotedBytes += victimEntry.bytes
	st.preservedPinned += preserved
	return ExpertTierLedger{
		From: ExpertCacheTierL2, To: ExpertCacheTierNVMe, Demoted: true,
		PreservedPinned: preserved, Bytes: victimEntry.bytes,
		Reason: fmt.Sprintf("demoted %s (%d aligned bytes) to nvme", victim, victimEntry.bytes),
	}, true
}

func (s *Session) ExpertTierStats() ExpertTierStats {
	if s == nil {
		return ExpertTierStats{}
	}
	ring := s.ExpertRing()
	var ck ExpertCheckpointStats
	if s.M != nil {
		ck = s.M.ExpertCheckpointStats()
	}
	st := ExpertTierStats{
		Enabled:    s.ExpertTier.Enabled || ring.Enabled || ck.Enabled,
		Ring:       ring,
		Checkpoint: ck,
		VRAM: ExpertTierCounters{
			Hits:            ring.Hits,
			Reads:           ring.PageIns,
			Bytes:           ring.PageInBytes,
			PinnedPreserved: ring.PinnedCount,
		},
		NVMe: ExpertTierCounters{
			Hits:  ck.Hits,
			Reads: ck.Reads,
			Bytes: ck.BytesRead,
		},
	}
	if ts := s.expertTier; ts != nil {
		st.L2 = ExpertTierCounters{
			Hits:            ts.l2Hits(),
			Reads:           ts.promotions,
			Bytes:           ts.promotedBytes,
			Promotions:      ts.promotions,
			Demotions:       ts.demotions,
			PinnedPreserved: ts.preservedPinned,
		}
		st.L2ResidentBytes = ts.pool.Used()
		st.L2ResidentCount = len(ts.l2)
		st.PeakBytes = ts.peak
	}
	return st
}

func (ts *expertTierState) l2Hits() int {
	if ts == nil {
		return 0
	}
	return 0
}
