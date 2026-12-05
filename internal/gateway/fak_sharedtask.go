package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
)

type SharedTaskRequest struct {
	Method string
	Path   string
	Scope  string
	Body   []byte
}

var sharedTaskProvider func(SharedTaskRequest) (int, any)

func SetSharedTaskProvider(provider func(SharedTaskRequest) (int, any)) {
	sharedTaskProvider = provider
}

func SharedTaskProviderInstalled() bool { return sharedTaskProvider != nil }

func (s *Server) handleFakSharedTask(w http.ResponseWriter, r *http.Request) {
	provider := sharedTaskProvider
	if provider == nil {
		writeSharedTaskDisabled(w)
		return
	}
	var body []byte
	if r.Body != nil {
		b, err := io.ReadAll(io.LimitReader(r.Body, 1<<20))
		if err != nil {
			http.Error(w, "read request body", http.StatusBadRequest)
			return
		}
		body = b
	}
	status, resp := provider(SharedTaskRequest{
		Method: r.Method,
		Path:   strings.TrimPrefix(r.URL.Path, "/v1/fak/sharedtask/"),
		Scope:  r.URL.Query().Get("scope"),
		Body:   body,
	})
	if status <= 0 {
		writeSharedTaskDisabled(w)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(resp)
}

func writeSharedTaskDisabled(w http.ResponseWriter) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusNotFound)
	_, _ = w.Write([]byte(`{"error":"shared-task co-editing disabled; enable with FAK_SHAREDTASK=1"}` + "\n"))
}
