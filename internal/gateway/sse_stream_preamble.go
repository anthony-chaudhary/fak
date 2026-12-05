package gateway

import (
	"net/http"
	"time"
)

type sseStreamWriter struct {
	w       http.ResponseWriter
	flusher http.Flusher
	id      string
	created int64
	model   string
	opened  bool
}

func newSSEStreamWriter(w http.ResponseWriter, idPrefix, model string) sseStreamWriter {
	f, _ := w.(http.Flusher)
	now := time.Now()
	return sseStreamWriter{
		w:       w,
		flusher: f,
		id:      idPrefix + itoa(uint64(now.UnixNano())),
		created: now.Unix(),
		model:   model,
	}
}

func (p *sseStreamWriter) openWith(first any) error {
	if p.opened {
		return nil
	}
	p.opened = true
	h := p.w.Header()
	h.Set("Content-Type", "text/event-stream")
	h.Set("Cache-Control", "no-cache")
	h.Set("X-Accel-Buffering", "no")
	p.w.WriteHeader(http.StatusOK)
	return writeSSEData(p.w, first)
}

func (p *sseStreamWriter) fail(status int, code, msg string) {
	p.failFields(status, code, msg, nil)
}

// failFields is fail plus the typed extra error fields writeErrCodeFields carries.
func (p *sseStreamWriter) failFields(status int, code, msg string, fields map[string]any) {
	_ = writeSSEData(p.w, map[string]any{"error": errObject(status, code, msg, fields)})
	writeSSEDone(p.w, p.flusher)
}
