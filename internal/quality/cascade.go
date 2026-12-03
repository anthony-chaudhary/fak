package quality

import (
	"fmt"
	"sort"
	"strings"
)

// CascadeSchema is the versioned envelope tag for a CascadeReport.
const CascadeSchema = "fak-quality-cascade/1"

// CascadeRung is one verification stage in a cost-ordered quality cascade.
type CascadeRung struct {
	Name        string        `json:"name"`
	Tier        Tier          `json:"tier"`
	CostSec     float64       `json:"cost_sec"`
	Cases       []QualityCase `json:"cases"`
	Oracles     []Oracle      `json:"-"`
	CertifyPass bool          `json:"certify_pass"`
}

// RungOutcome records the execution result of one CascadeRung.
type RungOutcome struct {
	Name          string   `json:"name"`
	Tier          Tier     `json:"tier"`
	CostSec       float64  `json:"cost_sec"`
	ActualCostSec float64  `json:"actual_cost_sec"`
	Status        string   `json:"status"` // "pass", "fail", "inconclusive", "skipped"
	CertifyPass   bool     `json:"certify_pass,omitempty"`
	Results       []Result `json:"results,omitempty"`
	Error         string   `json:"error,omitempty"`
}

// EfficiencyReceipt quantifies the compute savings of caching and early exit
// relative to running both reference and engine across every rung uncached.
type EfficiencyReceipt struct {
	BaselineCostSec float64 `json:"baseline_cost_sec"`
	ActualCostSec   float64 `json:"actual_cost_sec"`
	SpeedupX        float64 `json:"speedup_x"`
	CacheHits       int     `json:"cache_hits"`
	RungsRun        int     `json:"rungs_run"`
	RungsSkipped    int     `json:"rungs_skipped"`
}

// CascadeReport is the machine-readable verdict of RunCascade.
type CascadeReport struct {
	Schema        string            `json:"schema"`
	Pass          bool              `json:"pass"`
	Inconclusive  bool              `json:"inconclusive"`
	StoppedAtRung string            `json:"stopped_at_rung,omitempty"`
	StopReason    string            `json:"stop_reason"`
	Rungs         []RungOutcome     `json:"rungs"`
	Efficiency    EfficiencyReceipt `json:"efficiency"`
}

// RunCascade executes rungs cheapest-first with CachedRunner wrapping ref.
// It fails closed on any error or inconclusive verdict, exits early on the
// first failing rung ("defect_caught"), and exits early on a passing rung
// marked CertifyPass ("certified_parity").
func RunCascade(rungs []CascadeRung, ref, eng Runner, cache *TraceCache) (CascadeReport, error) {
	if len(rungs) == 0 {
		return CascadeReport{
			Schema:       CascadeSchema,
			Pass:         false,
			Inconclusive: true,
			StopReason:   "inconclusive",
		}, fmt.Errorf("cascade: no rungs provided")
	}
	if ref == nil || eng == nil {
		return CascadeReport{
			Schema:       CascadeSchema,
			Pass:         false,
			Inconclusive: true,
			StopReason:   "inconclusive",
		}, fmt.Errorf("cascade: reference and engine runners are required")
	}

	sorted := append([]CascadeRung(nil), rungs...)
	sort.SliceStable(sorted, func(i, j int) bool {
		return sorted[i].CostSec < sorted[j].CostSec
	})

	var baselineCostSec float64
	for _, r := range sorted {
		if r.CostSec > 0 {
			baselineCostSec += r.CostSec * 2
		}
	}

	report := CascadeReport{
		Schema:     CascadeSchema,
		Pass:       true,
		StopReason: "all_rungs_passed",
		Rungs:      make([]RungOutcome, 0, len(sorted)),
	}

	var actualCostSec float64
	var totalCacheHits int
	var rungsRun int
	var rungsSkipped int

	for idx, rung := range sorted {
		outcome := RungOutcome{
			Name:        rung.Name,
			Tier:        rung.Tier,
			CostSec:     rung.CostSec,
			CertifyPass: rung.CertifyPass,
		}

		// Fail-closed: a rung with no cases or no oracles provides no evidence.
		if len(rung.Cases) == 0 || len(rung.Oracles) == 0 {
			outcome.Status = "inconclusive"
			outcome.Error = "rung has no cases or oracles (missing evidence)"
			report.Rungs = append(report.Rungs, outcome)
			report.Pass = false
			report.Inconclusive = true
			report.StoppedAtRung = rung.Name
			report.StopReason = "inconclusive"
			rungsRun++
			rungsSkipped += appendSkipped(&report.Rungs, sorted[idx+1:])
			break
		}

		perCaseCost := rung.CostSec / float64(len(rung.Cases))
		var refRunner Runner = ref
		if cache != nil {
			refRunner = &CachedRunner{
				Inner:            ref,
				Cache:            cache,
				EstimatedCostSec: perCaseCost,
			}
		}

		hitsBefore := 0
		if cache != nil {
			hitsBefore = cache.Stats().Hits
		}

		rungFailed := false
		rungInconclusive := false
		var rungErr string

		for _, c := range rung.Cases {
			res, err := RunCase(c, refRunner, eng, rung.Oracles)
			if err != nil {
				rungInconclusive = true
				rungErr = err.Error()
				break
			}
			outcome.Results = append(outcome.Results, res)
			if len(res.Verdicts) == 0 {
				rungInconclusive = true
				rungErr = fmt.Sprintf("case %q produced no verdicts", c.ID)
				break
			}
			if !res.Pass {
				rungFailed = true
				break
			}
		}

		hitsDelta := 0
		if cache != nil {
			hitsDelta = cache.Stats().Hits - hitsBefore
			if hitsDelta < 0 {
				hitsDelta = 0
			}
		}
		totalCacheHits += hitsDelta

		refCost := rung.CostSec * (1.0 - float64(hitsDelta)/float64(len(rung.Cases)))
		if refCost < 0 {
			refCost = 0
		}
		rungActualCost := refCost + rung.CostSec
		outcome.ActualCostSec = rungActualCost
		actualCostSec += rungActualCost
		rungsRun++

		if rungInconclusive {
			outcome.Status = "inconclusive"
			outcome.Error = rungErr
			report.Rungs = append(report.Rungs, outcome)
			report.Pass = false
			report.Inconclusive = true
			report.StoppedAtRung = rung.Name
			report.StopReason = "inconclusive"
			rungsSkipped += appendSkipped(&report.Rungs, sorted[idx+1:])
			break
		}

		if rungFailed {
			outcome.Status = "fail"
			report.Rungs = append(report.Rungs, outcome)
			report.Pass = false
			report.StoppedAtRung = rung.Name
			report.StopReason = "defect_caught"
			rungsSkipped += appendSkipped(&report.Rungs, sorted[idx+1:])
			break
		}

		outcome.Status = "pass"
		report.Rungs = append(report.Rungs, outcome)

		if rung.CertifyPass && idx < len(sorted)-1 {
			report.StoppedAtRung = rung.Name
			report.StopReason = "certified_parity"
			rungsSkipped += appendSkipped(&report.Rungs, sorted[idx+1:])
			break
		}
	}

	speedup := 1.0
	if actualCostSec > 0 {
		speedup = baselineCostSec / actualCostSec
	}
	report.Efficiency = EfficiencyReceipt{
		BaselineCostSec: baselineCostSec,
		ActualCostSec:   actualCostSec,
		SpeedupX:        speedup,
		CacheHits:       totalCacheHits,
		RungsRun:        rungsRun,
		RungsSkipped:    rungsSkipped,
	}
	return report, nil
}

func appendSkipped(out *[]RungOutcome, rest []CascadeRung) int {
	for _, r := range rest {
		*out = append(*out, RungOutcome{
			Name:        r.Name,
			Tier:        r.Tier,
			CostSec:     r.CostSec,
			Status:      "skipped",
			CertifyPass: r.CertifyPass,
		})
	}
	return len(rest)
}

// ExplainCascade renders a human-readable summary of a CascadeReport and its EfficiencyReceipt.
func ExplainCascade(r CascadeReport) string {
	var b strings.Builder
	verdict := "PASS"
	if r.Inconclusive {
		verdict = "INCONCLUSIVE"
	} else if !r.Pass {
		verdict = "FAIL"
	}
	fmt.Fprintf(&b, "%s  cascade (%s)", verdict, r.StopReason)
	if r.StoppedAtRung != "" {
		fmt.Fprintf(&b, " at %s", r.StoppedAtRung)
	}
	b.WriteByte('\n')
	for _, rung := range r.Rungs {
		fmt.Fprintf(&b, "  %-16s %-8s %-12s cost=%.1fs actual=%.1fs\n",
			rung.Name, rung.Tier, rung.Status, rung.CostSec, rung.ActualCostSec)
		if rung.Error != "" {
			fmt.Fprintf(&b, "    error: %s\n", rung.Error)
		}
	}
	e := r.Efficiency
	fmt.Fprintf(&b, "  efficiency: baseline=%.1fs actual=%.1fs speedup=%.1fx cache_hits=%d run=%d skipped=%d\n",
		e.BaselineCostSec, e.ActualCostSec, e.SpeedupX, e.CacheHits, e.RungsRun, e.RungsSkipped)
	return b.String()
}

// DemoCascadeRungs builds the 4-rung demonstration cascade
// (deterministic 0.2s -> logit-oracle 2.0s -> adaptive-subset 45s -> full-suite 3600s).
func DemoCascadeRungs() ([]CascadeRung, error) {
	c := DemoCase()
	detOracles, err := Lookup([]string{"greedy-token-diff"})
	if err != nil {
		return nil, err
	}
	rubricOracles, err := Lookup([]string{"grounding-rubric"})
	if err != nil {
		return nil, err
	}
	allOracles, err := Lookup(c.Oracles)
	if err != nil {
		return nil, err
	}
	return []CascadeRung{
		{
			Name:        "deterministic",
			Tier:        TierPR,
			CostSec:     0.2,
			Cases:       []QualityCase{c},
			Oracles:     detOracles,
			CertifyPass: false,
		},
		{
			Name:        "logit-oracle",
			Tier:        TierPR,
			CostSec:     2.0,
			Cases:       []QualityCase{c},
			Oracles:     rubricOracles,
			CertifyPass: true,
		},
		{
			Name:        "adaptive-subset",
			Tier:        TierNightly,
			CostSec:     45.0,
			Cases:       []QualityCase{c},
			Oracles:     allOracles,
			CertifyPass: true,
		},
		{
			Name:        "full-suite",
			Tier:        TierRelease,
			CostSec:     3600.0,
			Cases:       []QualityCase{c},
			Oracles:     allOracles,
			CertifyPass: true,
		},
	}, nil
}

// DemoCascade runs the 4-rung demonstration cascade with an optional injected
// defect ("", "decode", "stop", or "report").
func DemoCascade(inject string) (CascadeReport, error) {
	return DemoCascadeWithCache(inject, NewTraceCache())
}

// DemoCascadeWithCache runs the 4-rung demonstration cascade using the supplied
// TraceCache for the reference runner.
func DemoCascadeWithCache(inject string, cache *TraceCache) (CascadeReport, error) {
	rungs, err := DemoCascadeRungs()
	if err != nil {
		return CascadeReport{}, err
	}
	return RunCascade(rungs, ReferenceRunner{}, DemoEngine(inject), cache)
}
