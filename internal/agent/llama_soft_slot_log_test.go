package agent

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func TestLlamaSoftSlotLogsPickDecision(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/props":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"total_slots":2}`))
		case "/slots":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":0,"is_processing":false},{"id":1,"is_processing":false}]`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	var mu sync.Mutex
	var logged []string
	origLogf := llamaSoftSlotLogf
	llamaSoftSlotLogf = func(format string, args ...any) {
		mu.Lock()
		logged = append(logged, fmt.Sprintf(format, args...))
		mu.Unlock()
	}
	defer func() { llamaSoftSlotLogf = origLogf }()

	p := NewHTTPPlanner(srv.URL+"/v1", "", "m")
	p.LlamaSoftSlot = true
	msgs := []Message{{Role: RoleSystem, Content: "sys"}, {Role: RoleUser, Content: "hello-13789"}}
	_, lease := p.withLlamaSoftSlot(nil, msgs)
	if lease != nil {
		lease.release()
	}

	mu.Lock()
	defer mu.Unlock()
	if len(logged) == 0 {
		t.Fatal("expected llama_soft_slot log line")
	}
	line := logged[len(logged)-1]
	for _, want := range []string{"llama_soft_slot", "conv_key=", "id_slot=", "outcome=assigned"} {
		if !strings.Contains(line, want) {
			t.Fatalf("log line missing %q: %s", want, line)
		}
	}
}
