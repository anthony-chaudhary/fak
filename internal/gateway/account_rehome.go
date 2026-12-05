package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
)

type AccountRehome struct {
	From      string `json:"from"`
	FromEmail string `json:"from_email,omitempty"`
	To        string `json:"to"`
	ToEmail   string `json:"to_email,omitempty"`
	Reason    string `json:"reason"`
}

type accountRehomeRequest struct {
	Reason string `json:"reason"`
}

func (s *Server) SetAccountRehomeFunc(fn func(reason string) (AccountRehome, error)) {
	if s == nil {
		return
	}
	s.accountRehomeMu.Lock()
	s.accountRehomeFn = fn
	s.accountRehomeMu.Unlock()
}

func (s *Server) accountRehomeFunc() func(reason string) (AccountRehome, error) {
	if s == nil {
		return nil
	}
	s.accountRehomeMu.Lock()
	defer s.accountRehomeMu.Unlock()
	return s.accountRehomeFn
}

func (s *Server) handleFakAccountRehome(w http.ResponseWriter, r *http.Request) {
	if !requireMethod(w, r, http.MethodPost) {
		return
	}
	fn := s.accountRehomeFunc()
	if fn == nil {
		writeErr(w, http.StatusNotFound, "no account roster is in force on this gateway (account rehome is wired by `fak guard` on a Claude subscription seat)")
		return
	}
	var req accountRehomeRequest
	if r.Body != nil {
		b, err := io.ReadAll(io.LimitReader(r.Body, maxBody))
		if err != nil {
			writeErr(w, http.StatusBadRequest, "unreadable request body")
			return
		}
		if len(bytes.TrimSpace(b)) > 0 {
			if json.Unmarshal(b, &req) != nil {
				writeErr(w, http.StatusBadRequest, "malformed request body: want {\"reason\": \"...\"} or an empty body")
				return
			}
		}
	}
	res, err := fn(strings.TrimSpace(req.Reason))
	if err != nil {
		writeErrCode(w, http.StatusConflict, "account_rehome_unavailable", err.Error())
		return
	}
	writeJSON(w, http.StatusOK, res)
}
