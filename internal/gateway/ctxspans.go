package gateway

import (
	"github.com/anthony-chaudhary/fak/internal/ctxplan"
	"github.com/anthony-chaudhary/fak/internal/sessionread"
)

type CtxSpan struct {
	ID              string `json:"id"`                         // sha256-hex content-address — the handle to pass to fak_context_restore
	Descriptor      string `json:"descriptor,omitempty"`       // SAFE orientation excerpt; NEVER the full stashed bytes
	Bytes           int64  `json:"bytes"`                      // size of the stashed span (the cost proxy), not its content
	EvidenceCluster string `json:"evidence_cluster,omitempty"` // the cluster this span belongs to, when a source carries it
	EvidenceKind    string `json:"evidence_kind,omitempty"`    // decisive|support|current|optional, when a source carries it
	Sealed          bool   `json:"sealed,omitempty"`           // quarantined by the trust gate — listed, not restorable
	Tombstoned      bool   `json:"tombstoned,omitempty"`       // suppressed by context control — listed, not restorable
	Restorable      bool   `json:"restorable"`                 // = !Sealed && !Tombstoned: whether restore would page it in
}

type CtxSpansResult struct {
	Schema  string    `json:"schema"`
	TraceID string    `json:"trace_id"`
	Spans   []CtxSpan `json:"spans"`
	Count   int       `json:"count"`
}

const ctxSpansSchema = "fak-ctxspans-result/1"

type ContextSpansRequest struct {
	TraceID string `json:"trace_id"`
}

func (s *Server) contextSpans(caller string, req ContextSpansRequest) (CtxSpansResult, error) {
	trace := s.traceFor(req.TraceID)

	if err := s.scopeReadSelf(caller, sessionread.OpContextSpans, trace); err != nil {
		return CtxSpansResult{}, err
	}

	// Non-nil empty slice by default: an empty enumeration is an answer, not a null.
	spans := []CtxSpan{}

	s.ctxRestoreMu.Lock()
	if sess := s.ctxRestore[trace]; sess != nil {
		spans = make([]CtxSpan, 0, len(sess.entries))
		for i := range sess.entries {
			e := sess.entries[i]
			row := CtxSpan{
				ID:              e.id,
				Descriptor:      e.excerpt,
				Bytes:           int64(e.rawLen), // the TRUE span size, not the (possibly deflated) stored size (#5164)
				EvidenceCluster: e.cluster,
				Sealed:          e.sealed,
				Tombstoned:      e.tombstoned,
				Restorable:      !e.sealed && !e.tombstoned,
			}
			if e.kind != "" {
				row.EvidenceKind = ctxplan.NormEvidenceKind(e.kind)
			}
			spans = append(spans, row)
		}
	}
	s.ctxRestoreMu.Unlock()

	return CtxSpansResult{
		Schema:  ctxSpansSchema,
		TraceID: trace,
		Spans:   spans,
		Count:   len(spans),
	}, nil
}
