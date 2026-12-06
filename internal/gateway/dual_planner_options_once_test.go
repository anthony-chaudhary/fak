package gateway

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestDualPlannerBuiltinResolvesSampleOptsOnce(t *testing.T) {
	var seenModel string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		seenModel = req.Model
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","model":"proxy-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer upstream.Close()

	proxy := agent.NewHTTPPlanner(upstream.URL, "k", "proxy-model")
	local := agent.NewInKernelPlanner(&model.Model{}, newByteLevelTokenizer(t), "local-model", false, nil, false)
	dual, err := NewDualPlanner(proxy, local, "local-model")
	if err != nil {
		t.Fatalf("NewDualPlanner: %v", err)
	}

	calls := 0
	statefulOpt := func(sp *agent.SampleParams) {
		calls++
		if calls == 1 {
			sp.Model = "proxy-custom"
		} else {
			sp.Model = "mutated-second-call"
		}
	}

	comp, err := dual.Complete(context.Background(), []agent.Message{{Role: "user", Content: "hi"}}, nil, statefulOpt)
	if err != nil {
		t.Fatalf("Complete: %v", err)
	}
	if comp == nil || comp.Message.Content != "ok" {
		t.Fatalf("unexpected completion: %+v", comp)
	}
	if calls != 1 {
		t.Fatalf("stateful SampleOpt invoked %d times, want 1", calls)
	}
	if seenModel != "proxy-custom" {
		t.Fatalf("upstream saw model %q, want %q", seenModel, "proxy-custom")
	}
}
