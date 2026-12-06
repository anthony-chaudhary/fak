package sessionjournal

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	DefaultMaxJournalBytes int64 = 10 * 1024 * 1024
	EnvMaxBytes                  = "FAK_SESSION_JOURNAL_MAX_BYTES"
)

func maxJournalBytes() int64 {
	if raw := strings.TrimSpace(os.Getenv(EnvMaxBytes)); raw != "" {
		if n, err := strconv.ParseInt(raw, 10, 64); err == nil && n > 0 {
			return n
		}
	}
	return DefaultMaxJournalBytes
}

func compactTargetBytes(maxBytes int64) int64 {
	if maxBytes <= 1 {
		return maxBytes
	}
	return maxBytes / 2
}

func Compact(path string) (int, error) {
	return CompactToBudget(path, maxJournalBytes())
}

func CompactToBudget(path string, maxBytes int64) (int, error) {
	if strings.TrimSpace(path) == "" {
		path = DefaultPath()
	}
	if maxBytes <= 0 {
		maxBytes = maxJournalBytes()
	}
	kept := 0
	err := withJournalLock(path, func() error {
		if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
			return nil
		} else if err != nil {
			return err
		}
		var err error
		kept, err = compactLocked(path, maxBytes, compactTargetBytes(maxBytes), nil)
		return err
	})
	return kept, err
}

type compactSessionState struct {
	session      Session
	seq          int
	lastOpenAt   time.Time
	lastOpenSeq  int
	lastCloseAt  time.Time
	lastCloseSeq int
	hasOpen      bool
	hasClose     bool
}

type compactRefusal struct {
	ev  Event
	at  time.Time
	seq int
}

type compactRecord struct {
	lines    [][]byte
	byteSize int64
	active   bool
	recency  time.Time
	seq      int
	priority bool
}

func compactLocked(path string, maxBytes, targetBytes int64, extra *Event) (int, error) {
	if targetBytes <= 0 || targetBytes > maxBytes {
		targetBytes = maxBytes
	}

	byID := map[string]*compactSessionState{}
	var refusals []compactRefusal
	seq := 0

	applyEvent := func(ev Event) {
		seq++
		if ev.Kind == KindRefuse {
			refusals = append(refusals, compactRefusal{ev: ev, at: eventTime(ev), seq: seq})
			if len(refusals) > DefaultRefusalLimit*2 {
				refusals = trimRefusals(refusals, DefaultRefusalLimit)
			}
			return
		}
		st, ok := byID[ev.ID]
		if !ok {
			st = &compactSessionState{session: Session{ID: ev.ID}}
			byID[ev.ID] = st
		}
		applyCompactEvent(st, ev, seq)
	}

	if err := streamJournalEvents(path, applyEvent); err != nil {
		return 0, err
	}
	if extra != nil {
		applyEvent(*extra)
	}
	refusals = trimRefusals(refusals, DefaultRefusalLimit)

	extraID := ""
	extraIsRefusal := false
	if extra != nil {
		extraID = extra.ID
		extraIsRefusal = extra.Kind == KindRefuse
	}

	records := make([]compactRecord, 0, len(byID)+len(refusals))
	for _, st := range byID {
		evs := canonicalEventsForSession(st)
		lines, size, err := marshalEventLines(evs)
		if err != nil {
			return 0, err
		}
		recency := st.session.LastSeen
		if recency.IsZero() {
			recency = st.session.StartedAt
		}
		records = append(records, compactRecord{
			lines:    lines,
			byteSize: size,
			active:   !st.session.Closed,
			recency:  recency,
			seq:      st.seq,
			priority: !extraIsRefusal && extraID != "" && st.session.ID == extraID,
		})
	}

	sort.SliceStable(records, func(i, j int) bool {
		a, b := records[i], records[j]
		if a.priority != b.priority {
			return a.priority
		}
		if a.active != b.active {
			return a.active
		}
		if !a.recency.Equal(b.recency) {
			return a.recency.After(b.recency)
		}
		return a.seq > b.seq
	})

	refusalRecords := make([]compactRecord, 0, len(refusals))
	for i, r := range refusals {
		lines, size, err := marshalEventLines([]Event{r.ev})
		if err != nil {
			return 0, err
		}
		refusalRecords = append(refusalRecords, compactRecord{
			lines:    lines,
			byteSize: size,
			recency:  r.at,
			seq:      r.seq,
			priority: extraIsRefusal && i == 0 && r.ev.ID == extraID,
		})
	}

	var kept []compactRecord
	var usedBytes int64
	tryKeep := func(rec compactRecord, mustKeep bool) {
		if mustKeep && usedBytes == 0 {
			kept = append(kept, rec)
			usedBytes += rec.byteSize
			return
		}
		limit := targetBytes
		if mustKeep {
			limit = maxBytes
		}
		if usedBytes+rec.byteSize <= limit {
			kept = append(kept, rec)
			usedBytes += rec.byteSize
		}
	}

	if extraIsRefusal && len(refusalRecords) > 0 && refusalRecords[0].priority {
		tryKeep(refusalRecords[0], true)
		refusalRecords = refusalRecords[1:]
	}
	for _, rec := range records {
		tryKeep(rec, rec.priority)
		if !rec.priority && targetBytes-usedBytes < 64 {
			break
		}
	}
	for _, rec := range refusalRecords {
		if targetBytes-usedBytes < 64 {
			break
		}
		tryKeep(rec, false)
	}

	sort.SliceStable(kept, func(i, j int) bool {
		a, b := kept[i], kept[j]
		if !a.recency.Equal(b.recency) {
			return a.recency.Before(b.recency)
		}
		return a.seq < b.seq
	})

	dir := filepath.Dir(path)
	if dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return 0, err
		}
	}
	tmp, err := os.CreateTemp(dir, ".session-journal-compact-*")
	if err != nil {
		return 0, err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)

	bw := bufio.NewWriterSize(tmp, 64*1024)
	keptRows := 0
	for _, rec := range kept {
		for _, line := range rec.lines {
			if _, err = bw.Write(line); err != nil {
				break
			}
			keptRows++
		}
		if err != nil {
			break
		}
	}
	if err == nil {
		err = bw.Flush()
	}
	if err == nil {
		err = tmp.Sync()
	}
	if closeErr := tmp.Close(); err == nil {
		err = closeErr
	}
	if err != nil {
		return 0, err
	}
	if err := replaceJournalFile(tmpName, path); err != nil {
		return 0, err
	}
	return keptRows, nil
}

func streamJournalEvents(path string, fn func(Event)) error {
	f, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer f.Close()

	r := bufio.NewReaderSize(f, 256*1024)
	for {
		line, readErr := r.ReadBytes('\n')
		if len(line) > 0 {
			trimmed := bytes.TrimSpace(line)
			if len(trimmed) > 0 {
				var ev Event
				if json.Unmarshal(trimmed, &ev) == nil && ev.Schema == Schema && strings.TrimSpace(ev.ID) != "" {
					fn(ev)
				}
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return nil
			}
			return readErr
		}
	}
}

func applyCompactEvent(st *compactSessionState, ev Event, seq int) {
	t := eventTime(ev)
	switch ev.Kind {
	case KindOpen:
		if !st.hasOpen || !t.Before(st.lastOpenAt) {
			st.hasOpen = true
			st.lastOpenAt = t
			st.lastOpenSeq = seq
			st.session.StartedAt = t
		}
		applyProvenance(&st.session, ev)
	case KindBeat:
		applyProvenance(&st.session, ev)
	case KindClose:
		if !st.hasClose || !t.Before(st.lastCloseAt) {
			st.hasClose = true
			st.lastCloseAt = t
			st.lastCloseSeq = seq
			st.session.CloseReason = ev.Reason
		}
		applyProvenance(&st.session, ev)
	}
	if t.After(st.session.LastSeen) {
		st.session.LastSeen = t
	}
	if st.hasClose {
		closedAfterOpen := !st.hasOpen ||
			st.lastCloseAt.After(st.lastOpenAt) ||
			(st.lastCloseAt.Equal(st.lastOpenAt) && st.lastCloseSeq > st.lastOpenSeq)
		st.session.Closed = closedAfterOpen
		if !closedAfterOpen {
			st.session.CloseReason = ""
		}
	}
	st.seq = seq
}

func canonicalEventsForSession(st *compactSessionState) []Event {
	s := st.session
	base := Event{
		Schema:       Schema,
		ID:           s.ID,
		Boot:         s.Boot,
		PID:          s.PID,
		ParentPID:    s.ParentPID,
		Host:         s.Host,
		CWD:          s.CWD,
		Model:        s.Model,
		Agent:        s.Agent,
		Account:      s.Account,
		Argv:         s.Argv,
		StartSHA:     s.StartSHA,
		Gateway:      s.Gateway,
		Drive:        s.Drive,
		Registration: s.Registration,
	}
	formatTS := func(t time.Time) string {
		if t.IsZero() {
			return ""
		}
		return t.UTC().Format(time.RFC3339Nano)
	}
	if s.Closed {
		if st.hasOpen {
			openEv := base
			openEv.Kind = KindOpen
			openEv.TS = formatTS(s.StartedAt)
			closeTS := s.LastSeen
			if closeTS.IsZero() {
				closeTS = s.StartedAt
			}
			closeEv := Event{
				Schema: Schema,
				Kind:   KindClose,
				ID:     s.ID,
				TS:     formatTS(closeTS),
				Reason: s.CloseReason,
			}
			return []Event{openEv, closeEv}
		}
		closeEv := base
		closeEv.Kind = KindClose
		closeEv.TS = formatTS(s.LastSeen)
		closeEv.Reason = s.CloseReason
		return []Event{closeEv}
	}
	if st.hasOpen {
		openEv := base
		openEv.Kind = KindOpen
		openEv.TS = formatTS(s.StartedAt)
		if !s.LastSeen.IsZero() && s.LastSeen.After(s.StartedAt) {
			beatEv := Event{
				Schema: Schema,
				Kind:   KindBeat,
				ID:     s.ID,
				TS:     formatTS(s.LastSeen),
			}
			return []Event{openEv, beatEv}
		}
		return []Event{openEv}
	}
	beatEv := base
	beatEv.Kind = KindBeat
	beatEv.TS = formatTS(s.LastSeen)
	return []Event{beatEv}
}

func trimRefusals(refusals []compactRefusal, limit int) []compactRefusal {
	if len(refusals) <= 1 {
		return refusals
	}
	sort.SliceStable(refusals, func(i, j int) bool {
		if !refusals[i].at.Equal(refusals[j].at) {
			return refusals[i].at.After(refusals[j].at)
		}
		return refusals[i].seq > refusals[j].seq
	})
	if len(refusals) > limit {
		refusals = refusals[:limit]
	}
	return refusals
}

func marshalEventLines(evs []Event) ([][]byte, int64, error) {
	lines := make([][]byte, 0, len(evs))
	var total int64
	for _, ev := range evs {
		b, err := json.Marshal(ev)
		if err != nil {
			return nil, 0, err
		}
		line := append(b, '\n')
		lines = append(lines, line)
		total += int64(len(line))
	}
	return lines, total, nil
}

func replaceJournalFile(tmpName, path string) error {
	var lastErr error
	for attempt := 0; attempt < 20; attempt++ {
		if err := os.Remove(path); err != nil && !errors.Is(err, os.ErrNotExist) {
			lastErr = err
			time.Sleep(5 * time.Millisecond)
			continue
		}
		if err := os.Rename(tmpName, path); err != nil {
			lastErr = err
			time.Sleep(5 * time.Millisecond)
			continue
		}
		return nil
	}
	return lastErr
}
