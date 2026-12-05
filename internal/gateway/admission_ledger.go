package gateway

import "sync"

type admissionRecord struct {
	screened  bool
	verdict   WireVerdict // the recorded admission verdict (ALLOW/TRANSFORM/QUARANTINE/…)
	content   string      // the model-facing content to forward on replay (paged-out on a hold)
	rewrote   bool        // the screen paged the bytes out (QUARANTINE/TRANSFORM) — apply content on replay
	failNote  bool        // the exit-143 recovery note has already been surfaced for this result
	pagingOff bool
}

type admissionKey struct {
	callID string
	digest string
}

type admissionLedger struct {
	mu      sync.Mutex
	byTrace map[string]map[admissionKey]*admissionRecord
}

func (l *admissionLedger) traceLocked(trace string) map[admissionKey]*admissionRecord {
	if l.byTrace == nil {
		l.byTrace = map[string]map[admissionKey]*admissionRecord{}
	}
	if _, ok := l.byTrace[trace]; !ok && len(l.byTrace) >= maxResetHealthSessions {
		for k := range l.byTrace {
			if k == trace {
				continue
			}
			delete(l.byTrace, k)
			break
		}
	}
	seen := l.byTrace[trace]
	if seen == nil {
		seen = map[admissionKey]*admissionRecord{}
		l.byTrace[trace] = seen
	}
	return seen
}

func (l *admissionLedger) admit(trace, callID, digest string, screen func() (WireVerdict, string, bool)) (*admissionRecord, bool) {
	return l.admitPaging(trace, callID, digest, false, screen)
}

func (rec *admissionRecord) replayable(pagingOff bool) bool {
	if rec.pagingOff == pagingOff {
		return true
	}
	return rec.verdict.Kind != "ALLOW" && rec.verdict.Kind != "TRANSFORM"
}

func (l *admissionLedger) admitPaging(trace, callID, digest string, pagingOff bool, screen func() (WireVerdict, string, bool)) (*admissionRecord, bool) {
	key := admissionKey{callID: callID, digest: digest}
	if l == nil || trace == "" {
		v, c, rw := screen()
		return &admissionRecord{screened: true, verdict: v, content: c, rewrote: rw, pagingOff: pagingOff}, true
	}
	l.mu.Lock()
	prior := l.traceLocked(trace)[key]
	if prior != nil && prior.screened && prior.replayable(pagingOff) {
		l.mu.Unlock()
		return prior, false
	}
	l.mu.Unlock()

	v, c, rw := screen()

	l.mu.Lock()
	defer l.mu.Unlock()
	seen := l.traceLocked(trace)
	if rec := seen[key]; rec != nil && rec.screened {
		if rec.replayable(pagingOff) {
			return rec, false
		}
		next := &admissionRecord{screened: true, verdict: v, content: c, rewrote: rw, failNote: rec.failNote, pagingOff: pagingOff}
		seen[key] = next
		return next, false
	}
	rec := seen[key]
	if rec == nil {
		rec = &admissionRecord{}
		if note := seen[admissionKey{digest: digest}]; note != nil {
			rec.failNote = note.failNote
		}
		seen[key] = rec
	}
	rec.screened, rec.verdict, rec.content, rec.rewrote, rec.pagingOff = true, v, c, rw, pagingOff
	return rec, true
}

func (l *admissionLedger) failNoteFirst(trace, digest string) bool {
	if l == nil || trace == "" {
		return true
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	seen := l.traceLocked(trace)
	key := admissionKey{digest: digest}
	rec := seen[key]
	if rec == nil {
		rec = &admissionRecord{}
		seen[key] = rec
	}
	if rec.failNote {
		return false
	}
	rec.failNote = true
	return true
}

func (l *admissionLedger) records(trace string) int {
	if l == nil {
		return 0
	}
	l.mu.Lock()
	defer l.mu.Unlock()
	n := 0
	for _, rec := range l.byTrace[trace] {
		if rec.screened {
			n++
		}
	}
	return n
}
