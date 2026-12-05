package gateway

import (
	"strconv"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/session"
)

type traceActivity struct {
	lastTool             string
	spawnCount           int
	lastActivityUnix     int64
	inflightSinceUnix    int64
	syscallTools         int
	syscallFailures      int
	syscallExecs         int
	syscallEffects       int
	hasExecCoverage      bool
	hasEffectCoverage    bool
	syscallSinceUnixNano int64
	syscallLastUnix      int64
	merger               *session.MultiSourceTokenMerger
	turnCounter          int
}

func (a *sessionActivity) observeSyscallResult(trace, verdict string, result *ResultEnvelope, now time.Time) {
	if a == nil || trace == "" || (verdict != "ALLOW" && verdict != "TRANSFORM") || result == nil ||
		(result.Status != "OK" && result.Status != "ERROR") {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	r := a.getOrMakeLocked(trace, now)
	if r.syscallSinceUnixNano == 0 {
		r.syscallSinceUnixNano = now.UnixNano()
	}
	r.syscallTools++
	if result.Status == "ERROR" {
		r.syscallFailures++
	}
	r.syscallLastUnix = now.Unix()

	isCached := false
	if result.Meta != nil {
		if result.Meta["served_by"] != "" || result.Meta["cached"] == "true" {
			isCached = true
		}
	}
	if !isCached && result.Meta != nil {
		if exec, ok := result.Meta["execution"]; ok {
			r.hasExecCoverage = true
			if exec == "subprocess" || exec == "witnessed" || exec == "true" {
				r.syscallExecs++
			}
		} else if result.Meta["subprocess"] == "true" || result.Meta["exec"] == "true" || result.Meta["executed"] == "true" {
			r.hasExecCoverage = true
			r.syscallExecs++
		}

		if eff, ok := result.Meta["effect"]; ok {
			r.hasEffectCoverage = true
			if eff == "file" || eff == "network" || eff == "true" {
				r.syscallEffects++
			}
		} else if effs, ok := result.Meta["effects"]; ok {
			r.hasEffectCoverage = true
			if n, err := strconv.Atoi(effs); err == nil && n > 0 {
				r.syscallEffects += n
			} else if effs != "0" && effs != "none" && effs != "false" {
				r.syscallEffects++
			}
		} else if result.Meta["file_effects"] != "" || result.Meta["network_effects"] != "" {
			r.hasEffectCoverage = true
			r.syscallEffects++
		}
	}
}

func (a *sessionActivity) actionCounts(trace string) ActionCounts {
	out := ActionCounts{Coverage: &ActivityCoverage{
		Tools: ActivityCoverageUnavailable, Execs: ActivityCoverageUnavailable,
		Fail: ActivityCoverageUnavailable, Effects: ActivityCoverageUnavailable,
	}}
	if a == nil {
		return out
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if r := a.rec[trace]; r != nil && r.syscallSinceUnixNano != 0 {
		out.Tools, out.Fail = r.syscallTools, r.syscallFailures
		out.Coverage.Tools, out.Coverage.Fail = ActivityCoverageNativeSyscallResults, ActivityCoverageNativeSyscallResults
		out.Coverage.SinceUnixNano = r.syscallSinceUnixNano
		if r.hasExecCoverage {
			out.Execs = r.syscallExecs
			out.Coverage.Execs = ActivityCoverageNativeSyscallResults
		}
		if r.hasEffectCoverage {
			out.Effects = r.syscallEffects
			out.Coverage.Effects = ActivityCoverageNativeSyscallResults
		}
	}
	return out
}

func (a *sessionActivity) observeTokenUsage(r session.TokenRecord) {
	if a == nil || r.SessionID == "" {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	rec := a.getOrMakeLocked(r.SessionID, time.Now())
	if rec.merger == nil {
		rec.merger = session.NewMultiSourceTokenMerger()
	}
	rec.merger.Ingest(r)
}

func (a *sessionActivity) tokenTotals(trace string) (prompt, output, total, cached, created int, ok bool) {
	if a == nil {
		return 0, 0, 0, 0, 0, false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if rec := a.rec[trace]; rec != nil && rec.merger != nil {
		p, o, tot, c, cr := rec.merger.Totals()
		return p, o, tot, c, cr, true
	}
	return 0, 0, 0, 0, 0, false
}

func (a *sessionActivity) nextTurnIndex(trace string) int {
	if a == nil || trace == "" {
		return 0
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	rec := a.getOrMakeLocked(trace, time.Now())
	rec.turnCounter++
	return rec.turnCounter
}

func (a *sessionActivity) tokenRecords(trace string) []session.TokenRecord {
	if a == nil || trace == "" {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if rec := a.rec[trace]; rec != nil && rec.merger != nil {
		return rec.merger.Records()
	}
	return nil
}

func (a *sessionActivity) traces() []string {
	if a == nil {
		return nil
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	res := make([]string, 0, len(a.rec))
	for id := range a.rec {
		res = append(res, id)
	}
	return res
}

func (a *sessionActivity) hasObserved(trace string) bool {
	if a == nil || trace == "" {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	r := a.rec[trace]
	if r == nil {
		return false
	}
	return r.merger != nil || r.syscallSinceUnixNano != 0 || r.lastActivityUnix != 0 || r.inflightSinceUnix != 0
}

type traceActivityView struct {
	LastTool        string
	SpawnCount      int
	InflightSeconds int64
	IdleSeconds     int64
}

const sessionActivityCap = 256

type sessionActivity struct {
	mu  sync.Mutex
	rec map[string]*traceActivity
}

// newSessionActivity builds an empty registry. New wires one onto every Server it returns.
func newSessionActivity() *sessionActivity {
	return &sessionActivity{rec: map[string]*traceActivity{}}
}

func (a *sessionActivity) getOrMakeLocked(trace string, now time.Time) *traceActivity {
	if r := a.rec[trace]; r != nil {
		return r
	}
	if len(a.rec) >= sessionActivityCap {
		a.evictColdestLocked(now)
	}
	r := &traceActivity{}
	a.rec[trace] = r
	return r
}

func (a *sessionActivity) evictColdestLocked(now time.Time) {
	var victim string
	var best int64
	nowU := now.Unix()
	for id, r := range a.rec {
		seen := r.lastActivityUnix
		if r.syscallLastUnix > seen {
			seen = r.syscallLastUnix
		}
		if r.inflightSinceUnix > 0 {
			seen = nowU
		}
		if victim == "" || seen < best || (seen == best && id < victim) {
			victim, best = id, seen
		}
	}
	delete(a.rec, victim)
}

func (a *sessionActivity) stampProposed(trace, tool string, now time.Time) {
	if a == nil || trace == "" || tool == "" {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	r := a.getOrMakeLocked(trace, now)
	r.lastTool = tool
	r.lastActivityUnix = now.Unix()
	if subagentSpawnTool(tool) {
		r.spawnCount++
	}
}

func (a *sessionActivity) beginTurn(trace string, now time.Time) {
	if a == nil || trace == "" {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	a.getOrMakeLocked(trace, now).inflightSinceUnix = now.Unix()
}

func (a *sessionActivity) endTurn(trace string) {
	if a == nil || trace == "" {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	if r := a.rec[trace]; r != nil {
		r.inflightSinceUnix = 0
	}
}

func (a *sessionActivity) snapshot(trace string, now time.Time) (traceActivityView, bool) {
	if a == nil || trace == "" {
		return traceActivityView{}, false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	r := a.rec[trace]
	if r == nil {
		return traceActivityView{}, false
	}
	v := traceActivityView{LastTool: r.lastTool, SpawnCount: r.spawnCount}
	nowU := now.Unix()
	switch {
	case r.inflightSinceUnix > 0:
		if d := nowU - r.inflightSinceUnix; d > 0 {
			v.InflightSeconds = d
		}
	case r.lastActivityUnix > 0:
		if d := nowU - r.lastActivityUnix; d > 0 {
			v.IdleSeconds = d
		}
	}
	return v, true
}

func (a *sessionActivity) retain(live map[string]struct{}) {
	if a == nil {
		return
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	for id := range a.rec {
		if _, ok := live[id]; !ok {
			delete(a.rec, id)
		}
	}
}
