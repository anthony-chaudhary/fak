package gateway

import (
	"bytes"
	"compress/flate"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/blob"
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
	"github.com/anthony-chaudhary/fak/internal/sessionread"
	"github.com/anthony-chaudhary/fak/internal/sessionread/screen"
)

const maxCtxRestoreSessions = 8192

const maxCtxRestoreEntriesPerSession = 8

const ctxRestoreCompressThreshold = 4 << 10 // 4 KiB

const ctxRestoreMediaThreshold = 32 << 10 // 32 KiB

const maxCtxRestoreMediaEntriesPerSession = 2

var ErrRestoreMiss = errors.New("gateway: no restorable context for that id")

var ErrRestoreEvicted = fmt.Errorf("%w (evicted from the per-trace stash after capacity overflow)", ErrRestoreMiss)

var ErrRestoreRefused = errors.New("gateway: context restore refused by the trust gate")

type restoreEntry struct {
	id         string
	excerpt    string
	bytes      []byte
	sealed     bool
	tombstoned bool
	compressed bool
	rawLen     int
	media      bool
	cluster    string
	kind       string
}

type sessionCtxRestore struct {
	entries []restoreEntry
}

func (s *Server) stashRestore(trace, id, excerpt string, taskBytes []byte) {
	if s == nil || strings.TrimSpace(trace) == "" || strings.TrimSpace(id) == "" || len(taskBytes) == 0 {
		return
	}
	media := len(taskBytes) >= ctxRestoreMediaThreshold
	if media {
		persistRestoreCAS(id, taskBytes)
	}
	s.ctxRestoreMu.Lock()
	defer s.ctxRestoreMu.Unlock()
	if s.ctxRestore == nil {
		s.ctxRestore = make(map[string]*sessionCtxRestore)
	}
	if _, ok := s.ctxRestore[trace]; !ok && len(s.ctxRestore) >= maxCtxRestoreSessions {
		s.ctxRestore = make(map[string]*sessionCtxRestore) // generational reset, like ctxValue
	}
	sess := s.ctxRestore[trace]
	if sess == nil {
		sess = &sessionCtxRestore{}
		s.ctxRestore[trace] = sess
	}
	stored, compressed := stashPayload(taskBytes)
	for i := range sess.entries {
		if sess.entries[i].id == id {
			sess.entries[i].excerpt = excerpt
			sess.entries[i].bytes = stored
			sess.entries[i].compressed = compressed
			sess.entries[i].rawLen = len(taskBytes)
			sess.entries[i].media = media
			return
		}
	}
	sess.entries = append(sess.entries, restoreEntry{
		id:         id,
		excerpt:    excerpt,
		bytes:      stored,
		compressed: compressed,
		rawLen:     len(taskBytes),
		media:      media,
	})
	if media {
		for countMediaEntries(sess.entries) > maxCtxRestoreMediaEntriesPerSession {
			for i := range sess.entries {
				if sess.entries[i].media {
					sess.entries = append(sess.entries[:i], sess.entries[i+1:]...)
					break
				}
			}
		}
	}
	if len(sess.entries) > maxCtxRestoreEntriesPerSession {
		sess.entries = sess.entries[len(sess.entries)-maxCtxRestoreEntriesPerSession:]
	}
}

func countMediaEntries(entries []restoreEntry) int {
	n := 0
	for i := range entries {
		if entries[i].media {
			n++
		}
	}
	return n
}

func stashPayload(taskBytes []byte) (stored []byte, compressed bool) {
	if len(taskBytes) >= ctxRestoreCompressThreshold {
		var buf bytes.Buffer
		w, err := flate.NewWriter(&buf, flate.DefaultCompression)
		if err == nil {
			if _, werr := w.Write(taskBytes); werr == nil && w.Close() == nil && buf.Len() < len(taskBytes) {
				return buf.Bytes(), true
			}
		}
	}
	return append([]byte(nil), taskBytes...), false
}

func (e *restoreEntry) payload() ([]byte, error) {
	if !e.compressed {
		return e.bytes, nil
	}
	r := flate.NewReader(bytes.NewReader(e.bytes))
	defer r.Close()
	return io.ReadAll(r)
}

func (s *Server) bindTraceOwner(trace, principal string) {
	if s == nil || strings.TrimSpace(trace) == "" {
		return
	}
	s.traceOwnerMu.Lock()
	defer s.traceOwnerMu.Unlock()
	if s.traceOwner == nil {
		s.traceOwner = make(map[string]string)
	}
	if _, ok := s.traceOwner[trace]; ok {
		return // first-writer-wins
	}
	if len(s.traceOwner) >= maxCtxRestoreSessions {
		s.traceOwner = make(map[string]string) // generational reset, like ctxRestore/ctxValue
	}
	s.traceOwner[trace] = principal
}

func (s *Server) traceOwnerOf(trace string) (string, bool) {
	s.traceOwnerMu.RLock()
	defer s.traceOwnerMu.RUnlock()
	owner, ok := s.traceOwner[trace]
	return owner, ok
}

var (
	pagedRefMu    sync.RWMutex
	pagedRefOwner = make(map[string]string)
)

func (s *Server) recordPagedRef(cleanID, owner string) {
	if cleanID == "" {
		return
	}
	pagedRefMu.Lock()
	defer pagedRefMu.Unlock()
	if len(pagedRefOwner) >= maxCtxRestoreSessions {
		pagedRefOwner = make(map[string]string)
	}
	pagedRefOwner[cleanID] = owner
}

// pagedRefOwnerOf returns the principal that authored a paged-out MMU blob ref, if recorded.
func (s *Server) pagedRefOwnerOf(cleanID string) (string, bool) {
	if cleanID == "" {
		return "", false
	}
	pagedRefMu.RLock()
	defer pagedRefMu.RUnlock()
	owner, ok := pagedRefOwner[cleanID]
	return owner, ok
}

func (s *Server) scopeReadSelf(caller string, op sessionread.ReadOp, trace string) error {
	owner, _ := s.traceOwnerOf(trace)
	if caller == owner || caller == string(PrincipalHuman) || (owner == "" && caller == "") {
		return nil
	}
	return screen.Authorize(screen.ScopeRequest{Op: op, Caller: caller, TargetOwner: owner})
}

type RestoreContinuation struct {
	Tool              string                `json:"tool,omitempty"`
	Name              string                `json:"name,omitempty"`
	Arguments         ContextRestoreRequest `json:"arguments"`
	ID                string                `json:"id,omitempty"`
	TraceID           string                `json:"trace_id,omitempty"`
	Offset            int                   `json:"offset"`
	Limit             int                   `json:"limit"`
	Range             string                `json:"range,omitempty"`
	ContinuationToken string                `json:"continuation_token,omitempty"`
}

type CtxRestoreResult struct {
	Schema            string               `json:"schema"`
	TraceID           string               `json:"trace_id"`
	ID                string               `json:"id"`
	Excerpt           string               `json:"excerpt,omitempty"`
	Bytes             string               `json:"bytes"` // the verbatim JSON of the dropped originating-task turn
	Provenance        string               `json:"provenance"`
	Offset            int                  `json:"offset"`
	Limit             int                  `json:"limit"`
	TotalBytes        int                  `json:"total_bytes"`
	HasMore           bool                 `json:"has_more"`
	NextOffset        int                  `json:"next_offset"`
	ContinuationToken string               `json:"continuation_token,omitempty"`
	Continuation      *RestoreContinuation `json:"continuation,omitempty"`
}

const ctxRestoreSchema = "fak-ctxrestore-result/1"

type ContextRestoreRequest struct {
	ID                string `json:"id"`
	TraceID           string `json:"trace_id"`
	ImageDir          string `json:"image_dir,omitempty"`
	Offset            int    `json:"offset,omitempty"`
	Limit             int    `json:"limit,omitempty"`
	Range             string `json:"range,omitempty"`
	MaxBytes          int    `json:"max_bytes,omitempty"`
	ContinuationToken string `json:"continuation_token,omitempty"`
}

// ResolveRestorableContext resolves a fak_context_restore call for caller and req.
func (s *Server) ResolveRestorableContext(caller string, req ContextRestoreRequest) (CtxRestoreResult, error) {
	return s.restoreContext(caller, req)
}

func (s *Server) restoreContext(caller string, req ContextRestoreRequest) (CtxRestoreResult, error) {
	id := strings.TrimSpace(req.ID)
	if id == "" {
		return CtxRestoreResult{}, errors.New("fak_context_restore id is required")
	}
	trace := s.traceFor(req.TraceID)

	if err := s.scopeReadSelf(caller, sessionread.OpContextRestore, trace); err != nil {
		return CtxRestoreResult{}, err
	}

	res, err := s.resolveRestoreRaw(caller, trace, id, req)
	if err != nil {
		return CtxRestoreResult{}, err
	}
	s.recordCompactionRestore(1)
	return applyRestoreBounds(res, req), nil
}

func (s *Server) resolveRestoreRaw(caller, trace, id string, req ContextRestoreRequest) (CtxRestoreResult, error) {
	cleanID := strings.TrimPrefix(id, "sha256:")
	if ctxmmu.IsQuarantined(id) || ctxmmu.IsQuarantined(cleanID) {
		return CtxRestoreResult{}, ErrRestoreRefused
	}

	res, err := s.restoreFromStash(trace, id)
	if (err != nil && errors.Is(err, ErrRestoreMiss)) && cleanID != id {
		res, err = s.restoreFromStash(trace, cleanID)
	}
	if err == nil || !errors.Is(err, ErrRestoreMiss) {
		return res, err
	}

	raw, ok := loadRestoreCAS(id)
	if !ok && cleanID != id {
		raw, ok = loadRestoreCAS(cleanID)
	}
	if ok {
		if body, serr := screen.ScreenOutbound(screen.Span{Bytes: raw}); serr == nil {
			return CtxRestoreResult{
				Schema:     ctxRestoreSchema,
				TraceID:    trace,
				ID:         id,
				Bytes:      string(body),
				Provenance: "WITNESSED",
			}, nil
		}
	}

	if refOwner, ok := s.pagedRefOwnerOf(cleanID); ok && refOwner != "" && caller != refOwner {
		return CtxRestoreResult{}, screen.Authorize(screen.ScopeRequest{
			Op:          sessionread.OpContextRestore,
			Caller:      caller,
			TargetOwner: refOwner,
		})
	}
	if raw, ok := s.resolvePagedContext(context.Background(), cleanID); ok && len(raw) > 0 {
		if body, serr := screen.ScreenOutbound(screen.Span{Bytes: raw}); serr == nil {
			return CtxRestoreResult{
				Schema:     ctxRestoreSchema,
				TraceID:    trace,
				ID:         id,
				Bytes:      string(body),
				Provenance: "WITNESSED",
			}, nil
		}
	}

	if planner := s.existingSessionPlanner(trace); planner != nil {
		sp, body, ierr := restoreFromStore(context.Background(), planner, id)
		if ierr == nil {
			return CtxRestoreResult{
				Schema:     ctxRestoreSchema,
				TraceID:    trace,
				ID:         id,
				Excerpt:    sp.Descriptor,
				Bytes:      string(body),
				Provenance: "WITNESSED",
			}, nil
		}
		if !errors.Is(ierr, ErrRestoreMiss) {
			return CtxRestoreResult{}, ierr // a sealed/tombstoned refusal is authoritative
		}
		// genuine miss — fall through to the caller-named recall-image source
	}

	if dir := strings.TrimSpace(req.ImageDir); dir != "" {
		sp, body, ierr := s.restoreFromImage(context.Background(), dir, id)
		if ierr != nil {
			return CtxRestoreResult{}, ierr
		}
		return CtxRestoreResult{
			Schema:     ctxRestoreSchema,
			TraceID:    trace,
			ID:         id,
			Excerpt:    sp.Descriptor,
			Bytes:      string(body),
			Provenance: "WITNESSED",
		}, nil
	}

	return CtxRestoreResult{}, ErrRestoreMiss
}

func (s *Server) resolvePagedContext(ctx context.Context, cleanID string) ([]byte, bool) {
	handle := abi.Ref{Kind: abi.RefBlob, Digest: cleanID}
	// 1) abi.PageOut("blob")
	if b, ok := abi.PageOut("blob"); ok {
		if ref, perr := b.PageIn(ctx, handle); perr == nil && len(ref.Inline) > 0 {
			return ref.Inline, true
		}
	}
	// 2) abi.PageOut(customCodec) if os.Getenv("FAK_PAGEOUT_BACKEND") is set and != "blob"
	if custom := os.Getenv("FAK_PAGEOUT_BACKEND"); custom != "" && custom != "blob" {
		if b, ok := abi.PageOut(custom); ok {
			if ref, perr := b.PageIn(ctx, handle); perr == nil && len(ref.Inline) > 0 {
				return ref.Inline, true
			}
		}
	}
	// 3) abi.ActiveResolver()
	if res := abi.ActiveResolver(); res != nil {
		if raw, rerr := res.Resolve(ctx, handle); rerr == nil && len(raw) > 0 {
			return raw, true
		}
	}
	// 4) blob.Default if not nil
	if blob.Default != nil {
		if raw, rerr := blob.Default.Resolve(ctx, handle); rerr == nil && len(raw) > 0 {
			return raw, true
		}
	}
	// 5) ctxmmu.ResolvePaged(ctx, cleanID)
	if body, ok := ctxmmu.ResolvePaged(ctx, cleanID); ok && len(body) > 0 {
		return body, true
	}
	// 6) abi.ResultAdmitters() for any *ctxmmu.MMU
	for _, ra := range abi.ResultAdmitters() {
		if m, ok := ra.(*ctxmmu.MMU); ok {
			if body, ok := m.ResolvePagedRef(ctx, cleanID); ok && len(body) > 0 {
				return body, true
			}
		}
	}
	return nil, false
}

func parseRange(r string) (offset int, limit int, ok bool) {
	r = strings.TrimSpace(r)
	if r == "" {
		return 0, 0, false
	}
	isHTTPBytes := strings.HasPrefix(strings.ToLower(r), "bytes=")
	r = strings.TrimPrefix(r, "bytes=")
	r = strings.TrimPrefix(r, "BYTES=")
	r = strings.TrimSpace(r)
	sep := "-"
	if strings.Contains(r, ":") {
		sep = ":"
	}
	parts := strings.Split(r, sep)
	if len(parts) == 2 {
		start, err1 := strconv.Atoi(strings.TrimSpace(parts[0]))
		end, err2 := strconv.Atoi(strings.TrimSpace(parts[1]))
		if err1 == nil && err2 == nil && start >= 0 && end >= start {
			if isHTTPBytes {
				return start, end - start + 1, true
			}
			return start, end - start, true
		}
	}
	return 0, 0, false
}

func applyRestoreBounds(res CtxRestoreResult, req ContextRestoreRequest) CtxRestoreResult {
	fullLen := len(res.Bytes)
	res.TotalBytes = fullLen

	offset := req.Offset
	limit := req.Limit
	if req.ContinuationToken != "" && offset == 0 {
		tok := strings.TrimSpace(req.ContinuationToken)
		tok = strings.TrimPrefix(tok, "offset:")
		if n, err := strconv.Atoi(tok); err == nil && n >= 0 {
			offset = n
		}
	}
	if req.MaxBytes > 0 && (limit <= 0 || req.MaxBytes < limit) {
		limit = req.MaxBytes
	}
	if req.Range != "" {
		if rOffset, rLimit, ok := parseRange(req.Range); ok {
			if req.Offset == 0 && req.ContinuationToken == "" {
				offset = rOffset
			}
			if req.Limit == 0 && req.MaxBytes <= 0 {
				limit = rLimit
			}
		}
	}

	if offset == 0 && limit <= 0 && req.Range == "" && req.ContinuationToken == "" && req.MaxBytes <= 0 {
		res.Offset = 0
		res.Limit = fullLen
		res.HasMore = false
		res.NextOffset = fullLen
		res.Continuation = nil
		res.ContinuationToken = ""
		return res
	}

	if offset < 0 {
		offset = 0
	}
	if offset > fullLen {
		offset = fullLen
	}
	if limit <= 0 {
		limit = fullLen - offset
	}

	end := fullLen
	if limit < fullLen-offset {
		end = offset + limit
	}

	res.Bytes = res.Bytes[offset:end]
	res.Offset = offset
	res.Limit = limit

	hasMore := end < fullLen
	res.HasMore = hasMore
	if hasMore {
		nextOffset := end
		res.NextOffset = nextOffset
		tok := strconv.Itoa(nextOffset)
		res.ContinuationToken = tok
		nextArgs := ContextRestoreRequest{
			ID:                res.ID,
			TraceID:           res.TraceID,
			ImageDir:          req.ImageDir,
			Offset:            nextOffset,
			Limit:             limit,
			MaxBytes:          req.MaxBytes,
			ContinuationToken: tok,
		}
		res.Continuation = &RestoreContinuation{
			Tool:              "fak_context_restore",
			Name:              "fak_context_restore",
			Arguments:         nextArgs,
			ID:                res.ID,
			TraceID:           res.TraceID,
			Offset:            nextOffset,
			Limit:             limit,
			Range:             fmt.Sprintf("%d-%d", nextOffset, nextOffset+limit),
			ContinuationToken: tok,
		}
	} else {
		res.NextOffset = fullLen
		res.Continuation = nil
		res.ContinuationToken = ""
	}
	return res
}

func (s *Server) restoreFromStash(trace, id string) (CtxRestoreResult, error) {
	s.ctxRestoreMu.Lock()
	defer s.ctxRestoreMu.Unlock()
	sess := s.ctxRestore[trace]
	if sess == nil {
		return CtxRestoreResult{}, ErrRestoreMiss
	}
	for _, e := range sess.entries {
		if e.id != id {
			continue
		}
		raw, perr := e.payload()
		if perr != nil {
			return CtxRestoreResult{}, fmt.Errorf("gateway: stashed restore payload unreadable: %w", perr)
		}
		body, serr := screen.ScreenOutbound(screen.Span{Bytes: raw, Sealed: e.sealed, Tombstoned: e.tombstoned})
		if serr != nil {
			return CtxRestoreResult{}, restoreTaintRefusal(serr, e.sealed)
		}
		return CtxRestoreResult{
			Schema:     ctxRestoreSchema,
			TraceID:    trace,
			ID:         id,
			Excerpt:    e.excerpt,
			Bytes:      string(body),
			Provenance: "WITNESSED",
		}, nil
	}
	return CtxRestoreResult{}, ErrRestoreMiss
}

func restoreTaintRefusal(screenErr error, sealed bool) error {
	sentinel := ctxplan.ErrTombstoned
	if sealed {
		sentinel = ctxplan.ErrSealed
	}
	return &restoreRefusal{parts: []error{ErrRestoreRefused, sentinel, screenErr}}
}

type restoreRefusal struct{ parts []error }

func (e *restoreRefusal) Error() string {
	msgs := make([]string, 0, len(e.parts))
	for _, p := range e.parts {
		msgs = append(msgs, p.Error())
	}
	return strings.Join(msgs, ": ")
}
func (e *restoreRefusal) Unwrap() []error { return e.parts }

func errWrap(surface, cause error) error {
	return &wrappedErr{surface: surface, cause: cause}
}

type wrappedErr struct {
	surface, cause error
}

func (w *wrappedErr) Error() string { return w.surface.Error() + ": " + w.cause.Error() }
func (w *wrappedErr) Is(target error) bool {
	return errors.Is(w.surface, target) || errors.Is(w.cause, target)
}
