package gateway

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/pkg/traceabi"
)

const (
	requestOutcomeSchema        = "fak.request.outcome.v1"
	requestOutcomeLimit         = 4096
	requestOutcomeMaxAge        = 168 * time.Hour
	requestOutcomeIdentityLimit = 512
)

type requestOutcomeKey struct {
	owner, traceID, traceparent string
}

type requestOutcomeRecord struct {
	key                      requestOutcomeKey
	sequence                 uint64
	started, finished        time.Time
	outcome, source          string
	errorClass               string
	backend, model, revision string
}

type durableOutcomeEntry struct {
	Owner      string `json:"owner,omitempty"`
	TraceID    string `json:"trace_id"`
	Parent     string `json:"traceparent"`
	Sequence   uint64 `json:"sequence"`
	Started    int64  `json:"started_unix_nanos"`
	Finished   int64  `json:"finished_unix_nanos"`
	Outcome    string `json:"outcome"`
	Source     string `json:"terminal_source"`
	ErrorClass string `json:"terminal_error_class,omitempty"`
	Backend    string `json:"backend,omitempty"`
	Model      string `json:"model,omitempty"`
	Revision   string `json:"revision,omitempty"`
}

type requestOutcomeStore struct {
	mu                           sync.Mutex
	rows                         map[requestOutcomeKey]requestOutcomeRecord
	offers                       atomic.Uint64
	dropped                      atomic.Uint64
	evicted, expired, duplicates uint64
	durablePath                  string
	persistCh                    chan requestOutcomeRecord
	writerDone                   chan struct{}
	persistClosed                bool
	closeOnce                    sync.Once
}

type requestOutcomeAccounting struct {
	Offers     uint64 `json:"offers"`
	Dropped    uint64 `json:"dropped"`
	Evicted    uint64 `json:"evicted"`
	Expired    uint64 `json:"expired"`
	Duplicates uint64 `json:"duplicates"`
}

func validOutcomeIdentity(value string) bool {
	return value != "" && len(value) <= requestOutcomeIdentityLimit &&
		utf8.ValidString(value) && strings.TrimSpace(value) == value &&
		!strings.ContainsAny(value, "\r\n\x00")
}

func validOutcomeKey(key requestOutcomeKey) bool {
	if len(key.owner) > requestOutcomeIdentityLimit || !utf8.ValidString(key.owner) ||
		!validOutcomeIdentity(key.traceID) || len(key.traceparent) != 55 {
		return false
	}
	tc, err := parseTraceparent(key.traceparent)
	return err == nil && tc.String() == key.traceparent
}

func validOutcomeValue(v string) bool {
	switch v {
	case "succeeded", "failed", "cancelled", "completion_unknown":
		return true
	default:
		return false
	}
}

func (s *requestOutcomeStore) openDurable(path string, now time.Time) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.durablePath != "" {
		return nil
	}
	s.durablePath = path
	if s.rows == nil {
		s.rows = make(map[requestOutcomeKey]requestOutcomeRecord)
	}
	if err := s.loadDurableLocked(path, now); err != nil {
		return err
	}
	if err := s.compactDurableLocked(); err != nil {
		return err
	}
	s.persistCh = make(chan requestOutcomeRecord, requestOutcomeLimit)
	s.writerDone = make(chan struct{})
	go s.runPersistWriter(s.durablePath, len(s.rows), s.persistCh, s.writerDone)
	return nil
}

func (s *requestOutcomeStore) loadDurableLocked(path string, now time.Time) error {
	f, err := os.Open(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil
		}
		return err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 0, 8192), 64*1024)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" {
			continue
		}
		var e durableOutcomeEntry
		if json.Unmarshal([]byte(line), &e) != nil {
			continue
		}
		row := requestOutcomeRecord{
			key:        requestOutcomeKey{e.Owner, e.TraceID, e.Parent},
			sequence:   e.Sequence,
			started:    time.Unix(0, e.Started),
			finished:   time.Unix(0, e.Finished),
			outcome:    e.Outcome,
			source:     e.Source,
			errorClass: e.ErrorClass,
			backend:    e.Backend,
			model:      e.Model,
			revision:   e.Revision,
		}
		if !validOutcomeKey(row.key) || !validOutcomeValue(row.outcome) || row.sequence == 0 ||
			row.started.IsZero() || row.finished.Before(row.started) {
			continue
		}
		if !now.Before(row.finished.Add(requestOutcomeMaxAge)) {
			s.expired++
			continue
		}
		if _, exists := s.rows[row.key]; exists {
			s.duplicates++
			continue
		}
		if len(s.rows) == requestOutcomeLimit {
			s.evictOldestLocked()
		}
		s.rows[row.key] = row
	}
	return sc.Err()
}

func (s *requestOutcomeStore) evictOldestLocked() {
	var oldest requestOutcomeRecord
	for _, existing := range s.rows {
		if oldest.sequence == 0 || existing.finished.Before(oldest.finished) ||
			(existing.finished.Equal(oldest.finished) && existing.sequence < oldest.sequence) {
			oldest = existing
		}
	}
	if oldest.sequence != 0 {
		delete(s.rows, oldest.key)
		s.evicted++
	}
}

func (s *requestOutcomeStore) compactDurableLocked() error {
	return writeDurableSnapshot(s.durablePath, s.snapshotRowsLocked())
}

func writeDurableSnapshot(path string, rows []requestOutcomeRecord) error {
	tmp := path + ".tmp"
	f, err := os.OpenFile(tmp, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	for _, row := range rows {
		data, merr := json.Marshal(toDurableEntry(row))
		if merr != nil {
			_ = f.Close()
			_ = os.Remove(tmp)
			return merr
		}
		if _, werr := w.Write(append(data, '\n')); werr != nil {
			_ = f.Close()
			_ = os.Remove(tmp)
			return werr
		}
	}
	if err := w.Flush(); err != nil {
		_ = f.Close()
		_ = os.Remove(tmp)
		return err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	if err := os.Rename(tmp, path); err != nil {
		_ = os.Remove(tmp)
		return err
	}
	return nil
}

func toDurableEntry(row requestOutcomeRecord) durableOutcomeEntry {
	return durableOutcomeEntry{
		Owner:      row.key.owner,
		TraceID:    row.key.traceID,
		Parent:     row.key.traceparent,
		Sequence:   row.sequence,
		Started:    row.started.UnixNano(),
		Finished:   row.finished.UnixNano(),
		Outcome:    row.outcome,
		Source:     row.source,
		ErrorClass: row.errorClass,
		Backend:    row.backend,
		Model:      row.model,
		Revision:   row.revision,
	}
}

func (s *requestOutcomeStore) runPersistWriter(path string, fileLines int, ch <-chan requestOutcomeRecord, done chan<- struct{}) {
	defer close(done)
	for row := range ch {
		batch := []requestOutcomeRecord{row}
	drain:
		for len(batch) < 256 {
			select {
			case next, ok := <-ch:
				if !ok {
					break drain
				}
				batch = append(batch, next)
			default:
				break drain
			}
		}
		var buf []byte
		written := 0
		for _, item := range batch {
			data, err := json.Marshal(toDurableEntry(item))
			if err != nil {
				s.dropped.Add(1)
				continue
			}
			buf = append(buf, data...)
			buf = append(buf, '\n')
			written++
		}
		if written > 0 {
			f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
			if err != nil {
				s.dropped.Add(uint64(written))
				continue
			}
			_, werr := f.Write(buf)
			cerr := f.Close()
			if werr != nil || cerr != nil {
				s.dropped.Add(uint64(written))
				continue
			}
		}
		fileLines += written
		if fileLines >= 2*requestOutcomeLimit {
			s.mu.Lock()
			snap := s.snapshotRowsLocked()
			s.mu.Unlock()
			if writeDurableSnapshot(path, snap) == nil {
				fileLines = len(snap)
			}
		}
	}
	s.mu.Lock()
	snap := s.snapshotRowsLocked()
	s.mu.Unlock()
	_ = writeDurableSnapshot(path, snap)
}

func (s *requestOutcomeStore) snapshotRowsLocked() []requestOutcomeRecord {
	snap := make([]requestOutcomeRecord, 0, len(s.rows))
	for _, r := range s.rows {
		snap = append(snap, r)
	}
	sort.Slice(snap, func(i, j int) bool {
		if !snap[i].finished.Equal(snap[j].finished) {
			return snap[i].finished.Before(snap[j].finished)
		}
		return snap[i].sequence < snap[j].sequence
	})
	return snap
}

func (s *requestOutcomeStore) close() {
	if s == nil {
		return
	}
	s.closeOnce.Do(func() {
		s.mu.Lock()
		s.persistClosed = true
		ch := s.persistCh
		done := s.writerDone
		s.mu.Unlock()
		if ch != nil {
			close(ch)
			<-done
		}
	})
}

func (s *requestOutcomeStore) expire(now time.Time) {
	for key, row := range s.rows {
		if !now.Before(row.finished.Add(requestOutcomeMaxAge)) {
			delete(s.rows, key)
			s.expired++
		}
	}
}

func (s *requestOutcomeStore) offer(row requestOutcomeRecord, now time.Time) {
	s.offers.Add(1)
	if !validOutcomeKey(row.key) || !validOutcomeValue(row.outcome) || row.sequence == 0 ||
		row.started.IsZero() || row.finished.Before(row.started) || !now.Before(row.finished.Add(requestOutcomeMaxAge)) {
		s.dropped.Add(1)
		return
	}
	if !s.mu.TryLock() {
		s.dropped.Add(1)
		return
	}
	defer s.mu.Unlock()
	s.expire(now)
	if _, exists := s.rows[row.key]; exists {
		s.duplicates++
		return
	}
	if len(s.rows) == requestOutcomeLimit {
		s.evictOldestLocked()
	}
	if s.rows == nil {
		s.rows = make(map[requestOutcomeKey]requestOutcomeRecord)
	}
	// Clone bounded strings rather than retaining a slice of a larger buffer.
	row.key = requestOutcomeKey{strings.Clone(row.key.owner), strings.Clone(row.key.traceID), strings.Clone(row.key.traceparent)}
	row.backend = strings.Clone(row.backend)
	row.model = strings.Clone(row.model)
	row.revision = strings.Clone(row.revision)
	row.errorClass = strings.Clone(row.errorClass)
	s.rows[row.key] = row
	if s.persistCh != nil && !s.persistClosed {
		select {
		case s.persistCh <- row:
		default:
			s.dropped.Add(1)
		}
	}
}

func (s *requestOutcomeStore) lookup(key requestOutcomeKey, now time.Time) (requestOutcomeRecord, bool, requestOutcomeAccounting) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.expire(now)
	row, ok := s.rows[key]
	return row, ok, requestOutcomeAccounting{
		Offers: s.offers.Load(), Dropped: s.dropped.Load(),
		Evicted: s.evicted, Expired: s.expired, Duplicates: s.duplicates,
	}
}

func (s *requestOutcomeStore) persistenceMode() string {
	s.mu.Lock()
	durable := s.durablePath != ""
	s.mu.Unlock()
	if durable {
		return "durable"
	}
	return "memory_only"
}

func requestOutcomeQuery(r *http.Request) (url.Values, bool, error) {
	if r.URL.Path != "/v1/fak/observation/requests" {
		return nil, false, nil
	}
	values, err := url.ParseQuery(r.URL.RawQuery)
	_, trace := values["trace_id"]
	_, parent := values["traceparent"]
	return values, err != nil || trace || parent, err
}

func requiresRequestOutcomeAuth(r *http.Request) bool {
	_, selected, _ := requestOutcomeQuery(r)
	return selected
}

type requestOutcomeWireRecord struct {
	TraceID        string                  `json:"trace_id"`
	Traceparent    string                  `json:"traceparent"`
	Started        int64                   `json:"started_unix_nanos"`
	Finished       int64                   `json:"finished_unix_nanos"`
	Outcome        string                  `json:"outcome"`
	TerminalSource string                  `json:"terminal_source"`
	ErrorClass     string                  `json:"terminal_error_class,omitempty"`
	Backend        *string                 `json:"backend"`
	Model          *string                 `json:"model"`
	Revision       *string                 `json:"revision"`
	IdentityStatus string                  `json:"identity_status"`
	Causal         traceabi.CausalEnvelope `json:"causal"`
}

type requestOutcomeWire struct {
	Schema        string                    `json:"schema"`
	Availability  string                    `json:"availability"`
	Scope         string                    `json:"scope"`
	Persistence   string                    `json:"persistence"`
	MaxRecords    int                       `json:"max_records"`
	MaxAgeSeconds int64                     `json:"max_age_seconds"`
	Accounting    *requestOutcomeAccounting `json:"accounting,omitempty"`
	Record        *requestOutcomeWireRecord `json:"record,omitempty"`
}

func optionalIdentityField(v string) *string {
	v = strings.TrimSpace(v)
	if v == "" {
		return nil
	}
	return &v
}

func outcomeIdentityProjection(backend, model, revision string) (*string, *string, *string, string) {
	b, m, r := optionalIdentityField(backend), optionalIdentityField(model), optionalIdentityField(revision)
	present := 0
	for _, f := range []*string{b, m, r} {
		if f != nil {
			present++
		}
	}
	switch present {
	case 3:
		return b, m, r, "complete"
	case 0:
		return nil, nil, nil, "unknown"
	default:
		return b, m, r, "incomplete"
	}
}

func classifyRequestOutcomeError(err error) string {
	switch {
	case err == nil:
		return ""
	case errors.Is(err, context.Canceled):
		return "context_canceled"
	case errors.Is(err, context.DeadlineExceeded):
		return "deadline_exceeded"
	default:
		return "planner_error"
	}
}

func (s *Server) handleRequestOutcome(w http.ResponseWriter, r *http.Request, values url.Values, queryErr error) {
	w.Header().Set("Cache-Control", "no-store")
	// Do not include raw query values in refusal messages.
	if queryErr != nil || len(values["trace_id"]) != 1 || len(values["traceparent"]) != 1 {
		writeErrCode(w, http.StatusBadRequest, "outcome_identity_invalid", "require exactly one trace_id and traceparent")
		return
	}
	key := requestOutcomeKey{principalFromContext(r.Context()), values.Get("trace_id"), values.Get("traceparent")}
	if !validOutcomeKey(key) {
		writeErrCode(w, http.StatusBadRequest, "outcome_identity_invalid", "require bounded canonical identities")
		return
	}
	persistence := "memory_only"
	if s.metrics != nil {
		persistence = s.metrics.requestOutcomes.persistenceMode()
	}
	out := requestOutcomeWire{
		Schema: requestOutcomeSchema, Availability: "not_found", Scope: "buffered_generation",
		Persistence: persistence, MaxRecords: requestOutcomeLimit,
		MaxAgeSeconds: int64(requestOutcomeMaxAge / time.Second),
	}
	if s.metrics != nil {
		row, ok, accounting := s.metrics.requestOutcomes.lookup(key, time.Now())
		out.Accounting = &accounting
		if ok {
			tc, _ := parseTraceparent(row.key.traceparent)
			backendPtr, modelPtr, revPtr, idStatus := outcomeIdentityProjection(row.backend, row.model, row.revision)
			out.Availability = "observed"
			out.Record = &requestOutcomeWireRecord{
				TraceID: row.key.traceID, Traceparent: row.key.traceparent,
				Started: row.started.UnixNano(), Finished: row.finished.UnixNano(),
				Outcome: row.outcome, TerminalSource: row.source, ErrorClass: row.errorClass,
				Backend: backendPtr, Model: modelPtr, Revision: revPtr, IdentityStatus: idStatus,
				Causal: traceabi.CausalEnvelope{
					Schema: traceabi.Schema, TraceID: tc.TraceID, TraceFormat: traceabi.TraceW3C,
					SpanID: tc.ParentID, ParentStatus: traceabi.ParentUnknown,
					Sequence: row.sequence, LogicalID: row.key.traceparent,
					Operation: "legacy_buffered_generation", Phase: "terminal_observation",
					Correlations: []traceabi.Correlation{{Kind: traceabi.CorrelationProducerNative, Value: row.key.traceID}},
					SourceSchema: requestOutcomeSchema, SourceVersion: "1", MappingStatus: traceabi.MappingUnknown,
				},
			}
			writeJSON(w, http.StatusOK, out)
			return
		}
	}
	writeJSON(w, http.StatusNotFound, out)
}

type requestOutcomeCtxKey struct{}

func withRequestOutcomeFinisher(ctx context.Context, fn func(*agent.Completion, error)) context.Context {
	return context.WithValue(ctx, requestOutcomeCtxKey{}, fn)
}

func finishRequestOutcomeFromContext(ctx context.Context, comp *agent.Completion, err error) {
	if fn, ok := ctx.Value(requestOutcomeCtxKey{}).(func(*agent.Completion, error)); ok && fn != nil {
		fn(comp, err)
	}
}

func (s *Server) authoritativeOutcomeIdentity(native bool, selected *agent.InKernelPlanner, comp *agent.Completion) (string, string, string) {
	var backend, model, revision string
	if native && selected != nil {
		backend = "inkernel"
		if comp != nil && strings.TrimSpace(comp.Model) != "" {
			model = strings.TrimSpace(comp.Model)
		} else if m := strings.TrimSpace(selected.Model()); m != "" {
			model = m
		}
	} else if s.upstream != nil {
		if p := strings.TrimSpace(s.provider); p != "" {
			backend = p
		} else {
			backend = "http"
		}
	}
	if model == "" {
		model = strings.TrimSpace(s.model)
	}
	revision = strings.TrimSpace(s.version)
	return backend, model, revision
}

func (s *Server) beginRequestOutcome(ctx context.Context, owner, acceptedTrace string, headers http.Header) func(*agent.Completion, error) {
	selected, native := s.chatPlanner(ctx).(*agent.InKernelPlanner)
	key := requestOutcomeKey{owner, acceptedTrace, headers.Get(traceparentHeader)}
	valid := acceptedTrace == headers.Get(traceHeader)
	row := requestOutcomeRecord{key: key, sequence: inflightIDFromCtx(ctx), started: time.Now()}
	done := false
	return func(comp *agent.Completion, err error) {
		if done {
			return
		}
		done = true
		if s.metrics == nil {
			return
		}
		row.finished = time.Now()
		row.outcome, row.source = "completion_unknown", "served_call_unproven"
		if valid && native && selected != nil {
			switch {
			case err == nil && comp != nil && comp.NativeDecode != nil &&
				(comp.FinishReason == "stop" || comp.FinishReason == "length" || comp.FinishReason == "tool_calls"):
				row.outcome, row.source = "succeeded", "native_generate_return"
			case errors.Is(err, context.Canceled):
				row.outcome, row.source = "cancelled", "native_generate_canceled"
				row.errorClass = "context_canceled"
			case err != nil:
				row.outcome, row.source = "failed", "native_generate_error"
				row.errorClass = classifyRequestOutcomeError(err)
			}
		} else if err != nil {
			row.errorClass = classifyRequestOutcomeError(err)
		}
		row.backend, row.model, row.revision = s.authoritativeOutcomeIdentity(native, selected, comp)
		if !valid {
			row.key.traceID = ""
		}
		s.metrics.requestOutcomes.offer(row, row.finished)
	}
}
