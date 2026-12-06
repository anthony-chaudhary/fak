package selfupdate

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/anthony-chaudhary/fak/pkg/scorecard"
)

const CandidateCacheScorecardSchema = "fak-selfupdate-candidate-cache-scorecard/1"

const CandidateCacheScorecardDebtKey = "candidate_cache_debt"

const (
	candidateCacheKPIAdoption = "adoption_rate"
	candidateCacheKPIHitRate  = "reuse_hit_rate"
	candidateCacheKPIDrift    = "rejection_and_drift_health"
)

type CandidateCacheCounts struct {
	ReceiptsTotal   int `json:"receipts_total"`
	WithCacheField  int `json:"with_cache_field"`
	Hits            int `json:"hits"`
	Misses          int `json:"misses"`
	Rejected        int `json:"rejected"`
	Disabled        int `json:"disabled"`
	ProvenanceDrift int `json:"provenance_drift"`
}

func ScoreCandidateCacheJSONL(r io.Reader) (scorecard.Payload, error) {
	var receipts []Receipt
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var rec Receipt
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return scorecard.Payload{}, fmt.Errorf("line %d: %w", lineNo, err)
		}
		receipts = append(receipts, rec)
	}
	if err := sc.Err(); err != nil {
		return scorecard.Payload{}, err
	}
	return ScoreCandidateCacheReceipts(receipts), nil
}

func ScoreCandidateCacheReceipts(receipts []Receipt) scorecard.Payload {
	var counts CandidateCacheCounts
	counts.ReceiptsTotal = len(receipts)

	var adoptionDefects, hitDefects, driftDefects []string
	for idx, rec := range receipts {
		id := rec.CorrelationID
		if id == "" {
			id = fmt.Sprintf("receipt[%d]", idx)
		}
		if rec.CandidateCache == nil {
			continue
		}
		counts.WithCacheField++
		switch rec.CandidateCache.State {
		case CandidateCacheHit:
			counts.Hits++
			if rec.BuildProvenance != nil && !rec.BuildProvenance.Reused {
				counts.ProvenanceDrift++
				driftDefects = append(driftDefects, fmt.Sprintf("%s: candidate_cache=hit disagrees with build_provenance.reused=false", id))
			}
		case CandidateCacheMiss:
			counts.Misses++
			if rec.BuildProvenance != nil && rec.BuildProvenance.Reused {
				counts.ProvenanceDrift++
				driftDefects = append(driftDefects, fmt.Sprintf("%s: candidate_cache=miss disagrees with build_provenance.reused=true", id))
			}
		case CandidateCacheRejected:
			counts.Rejected++
			reason := strings.TrimSpace(rec.CandidateCache.Reason)
			if reason == "" {
				reason = "unspecified rejection"
			}
			driftDefects = append(driftDefects, fmt.Sprintf("%s: candidate_cache=rejected (%s)", id, reason))
		case CandidateCacheDisabled:
			counts.Disabled++
		}
	}

	enabled := counts.Hits + counts.Misses + counts.Rejected
	adoptionScore := 0.0
	if counts.WithCacheField == 0 {
		adoptionDefects = append(adoptionDefects, "no witnessed self-update receipts with candidate_cache telemetry")
	} else {
		adoptionScore = 100.0 * float64(enabled) / float64(counts.WithCacheField)
		if adoptionScore < 50.0 {
			adoptionDefects = append(adoptionDefects, fmt.Sprintf("candidate cache enabled on %d/%d receipts (%.1f%% < 50.0%%)", enabled, counts.WithCacheField, adoptionScore))
		}
	}

	hitScore := 0.0
	if enabled == 0 {
		hitDefects = append(hitDefects, "no enabled candidate-cache attempts witnessed")
	} else {
		hitScore = 100.0 * float64(counts.Hits) / float64(enabled)
		if hitScore < 50.0 {
			hitDefects = append(hitDefects, fmt.Sprintf("candidate cache hit rate %d/%d (%.1f%% < 50.0%%)", counts.Hits, enabled, hitScore))
		}
	}

	driftScore := 100.0
	if enabled == 0 {
		driftScore = 0.0
	} else {
		bad := counts.Rejected + counts.ProvenanceDrift
		if bad > enabled {
			bad = enabled
		}
		driftScore = 100.0 * float64(enabled-bad) / float64(enabled)
	}

	kpis := []scorecard.KPI{
		{
			Key:      candidateCacheKPIAdoption,
			Group:    "selfupdate_candidate_cache",
			Score:    scorecard.Round3(adoptionScore),
			PassLine: 50,
			Detail:   fmt.Sprintf("enabled=%d disabled=%d with_cache_field=%d total=%d", enabled, counts.Disabled, counts.WithCacheField, counts.ReceiptsTotal),
			Defects:  adoptionDefects,
		},
		{
			Key:      candidateCacheKPIHitRate,
			Group:    "selfupdate_candidate_cache",
			Score:    scorecard.Round3(hitScore),
			PassLine: 50,
			Detail:   fmt.Sprintf("hits=%d misses=%d rejected=%d enabled=%d", counts.Hits, counts.Misses, counts.Rejected, enabled),
			Defects:  hitDefects,
		},
		{
			Key:      candidateCacheKPIDrift,
			Group:    "selfupdate_candidate_cache",
			Score:    scorecard.Round3(driftScore),
			PassLine: 90,
			Detail:   fmt.Sprintf("rejected=%d provenance_drift=%d enabled=%d", counts.Rejected, counts.ProvenanceDrift, enabled),
			Defects:  driftDefects,
		},
	}

	weights := map[string]float64{
		candidateCacheKPIAdoption: 0.30,
		candidateCacheKPIHitRate:  0.35,
		candidateCacheKPIDrift:    0.35,
	}
	payload := scorecard.Fold(CandidateCacheScorecardSchema, kpis, CandidateCacheScorecardDebtKey, weights, scorecard.Messages{
		FindingClean:    "self-update candidate cache adoption, reuse, and provenance agreement are healthy",
		Finding:         "self-update candidate cache has witnessed adoption, hit-rate, rejection, or provenance-drift debt",
		NextActionClean: "keep collecting self-update receipts",
		NextAction:      "inspect rejected or drifted candidate-cache receipts and repair build-cache reuse",
	})
	payload.Corpus["receipts_total"] = counts.ReceiptsTotal
	payload.Corpus["with_cache_field"] = counts.WithCacheField
	payload.Corpus["hits"] = counts.Hits
	payload.Corpus["misses"] = counts.Misses
	payload.Corpus["rejected"] = counts.Rejected
	payload.Corpus["disabled"] = counts.Disabled
	payload.Corpus["provenance_drift"] = counts.ProvenanceDrift
	return payload
}
