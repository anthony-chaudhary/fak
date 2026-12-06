package agent

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

func TestHTTPPlannerStreamRequiredRetryResolvesSampleOptsOnce(t *testing.T) {
	var mu sync.Mutex
	var bodies []map[string]any

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		var payload map[string]any
		_ = json.Unmarshal(raw, &payload)
		mu.Lock()
		bodies = append(bodies, payload)
		reqNum := len(bodies)
		mu.Unlock()

		if reqNum == 1 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"stream must be set to true"}}`))
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("data: {\"id\":\"cmpl-1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"))
	}))
	defer srv.Close()

	planner := &HTTPPlanner{
		BaseURL:  srv.URL,
		APIKey:   "test-key",
		ModelID:  "default-model",
		Provider: ProviderOpenAI,
		Client:   srv.Client(),
	}

	optCalls := 0
	statefulOpt := func(sp *SampleParams) {
		optCalls++
		if optCalls == 1 {
			sp.Model = "first-model"
			mt := 256
			sp.MaxTokens = &mt
			temp := 0.25
			sp.Temperature = &temp
		} else {
			sp.Model = "mutated-second-model"
			mt := 999
			sp.MaxTokens = &mt
			temp := 0.95
			sp.Temperature = &temp
		}
	}

	comp, err := planner.Complete(context.Background(), []Message{{Role: RoleUser, Content: "hello"}}, nil, statefulOpt)
	if err != nil {
		t.Fatalf("Complete error: %v", err)
	}
	if comp == nil || comp.Message.Content != "ok" {
		t.Fatalf("comp = %+v, want content=ok", comp)
	}
	if optCalls != 1 {
		t.Fatalf("stateful SampleOpt called %d times, want 1", optCalls)
	}
	if len(bodies) != 2 {
		t.Fatalf("upstream requests = %d, want 2", len(bodies))
	}
	if bodies[0]["model"] != "first-model" || bodies[1]["model"] != "first-model" {
		t.Fatalf("models = %v / %v, want first-model on both", bodies[0]["model"], bodies[1]["model"])
	}
	if bodies[0]["max_tokens"] != float64(256) || bodies[1]["max_tokens"] != float64(256) {
		t.Fatalf("max_tokens = %v / %v, want 256 on both", bodies[0]["max_tokens"], bodies[1]["max_tokens"])
	}
	if bodies[0]["temperature"] != float64(0.25) || bodies[1]["temperature"] != float64(0.25) {
		t.Fatalf("temperature = %v / %v, want 0.25 on both", bodies[0]["temperature"], bodies[1]["temperature"])
	}
	if bodies[1]["stream"] != true {
		t.Fatalf("retry stream = %v, want true", bodies[1]["stream"])
	}
}
