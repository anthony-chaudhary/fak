package gateway

import (
	"fmt"
	"net/http"
	"strings"
	"sync"
	"time"
)

const servedFailureWindow = 5 * time.Minute

type servedFailure struct {
	mu    sync.Mutex
	at    time.Time
	route string
	msg   string
}

func (f *servedFailure) note(route string, p any, now time.Time) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.at, f.route, f.msg = now, route, fmt.Sprint(p)
}

func (f *servedFailure) recent(now time.Time) (route, msg string, age time.Duration, ok bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.at.IsZero() || now.Sub(f.at) > servedFailureWindow {
		return "", "", 0, false
	}
	return f.route, f.msg, now.Sub(f.at), true
}

func servedTurnPath(path string) bool {
	switch path {
	case "/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages":
		return true
	}
	// Native Gemini generateContent surface (/v1beta/models/{model}:{method}).
	return strings.HasPrefix(path, "/v1beta/")
}

func (s *Server) noteServedPanic(path string, p any) {
	if servedTurnPath(path) {
		s.servedFailure.note(path, p, time.Now())
	}
}

func writeRecoveredPanicErr(w http.ResponseWriter, p any) {
	writeErrCode(w, http.StatusInternalServerError, "handler_panic",
		fmt.Sprintf("internal error: recovered handler panic: %v", p))
}
