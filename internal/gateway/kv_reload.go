package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"sync"
)

var (
	kvReloaderMu sync.RWMutex
	kvReloaders  = map[*Server]KVReloader{}
)

type KVReloadEntry struct {
	ID                  string   `json:"id"`
	Tenant              string   `json:"tenant,omitempty"`
	Agent               string   `json:"agent,omitempty"`
	Instructions        string   `json:"instructions,omitempty"`
	InstructionsFile    string   `json:"instructions_file,omitempty"`
	SystemBlocks        []string `json:"system_blocks,omitempty"`
	IncludeDefaultTools bool     `json:"include_default_tools,omitempty"`
	Priority            int      `json:"priority,omitempty"`
	Fresh               bool     `json:"fresh,omitempty"`
}

type KVReloadRequest struct {
	Mode          string          `json:"mode,omitempty"`
	PromptSetPath string          `json:"prompt_set_path,omitempty"`
	Entries       []KVReloadEntry `json:"entries,omitempty"`
}

type KVReloadStatus struct {
	Configured    bool   `json:"configured"`
	Generation    int64  `json:"generation"`
	Reloads       int64  `json:"reloads"`
	Rejects       int64  `json:"rejects"`
	PromptSetPath string `json:"prompt_set_path,omitempty"`
	LastSignature string `json:"last_signature,omitempty"`
	LastReloadAt  string `json:"last_reload_at,omitempty"`
	LastError     string `json:"last_error,omitempty"`
	Sessions      any    `json:"sessions,omitempty"`
	PromptSet     any    `json:"prompt_set,omitempty"`
}

type KVReloader interface {
	Reload(ctx context.Context, req KVReloadRequest) (KVReloadStatus, error)
	Status() KVReloadStatus
}

// SetKVReloader installs or clears the KV hot-reload handler behind /v1/fak/kv/reload.
func (s *Server) SetKVReloader(r KVReloader) {
	if s == nil {
		return
	}
	kvReloaderMu.Lock()
	if r == nil {
		delete(kvReloaders, s)
	} else {
		kvReloaders[s] = r
	}
	kvReloaderMu.Unlock()
}

func (s *Server) kvReloaderState() KVReloader {
	if s == nil {
		return nil
	}
	kvReloaderMu.RLock()
	r := kvReloaders[s]
	kvReloaderMu.RUnlock()
	return r
}

func (s *Server) handleFakKVReload(w http.ResponseWriter, r *http.Request) {
	reloader := s.kvReloaderState()
	if reloader == nil {
		http.NotFound(w, r)
		return
	}
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, reloader.Status())
	case http.MethodPost:
		req := KVReloadRequest{Mode: "all"}
		if r.Body != nil {
			raw, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxBody))
			if err != nil {
				writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
				return
			}
			if len(bytes.TrimSpace(raw)) > 0 {
				var decoded KVReloadRequest
				if err := json.Unmarshal(raw, &decoded); err != nil {
					writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
					return
				}
				req = decoded
			}
		}
		status, err := reloader.Reload(r.Context(), req)
		if err != nil {
			s.logf("gateway: kv reload failed: %v", err)
			writeJSON(w, http.StatusUnprocessableEntity, status)
			return
		}
		writeJSON(w, http.StatusOK, status)
	default:
		w.Header().Set("Allow", "GET, POST")
		writeErr(w, http.StatusMethodNotAllowed, "method not allowed")
	}
}
