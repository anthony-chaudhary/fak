package gateway

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/cacheobs"
)

func propsKeys(t *testing.T, body []byte) map[string]json.RawMessage {
	t.Helper()
	var out map[string]json.RawMessage
	if err := json.Unmarshal(body, &out); err != nil {
		t.Fatalf("decode body: %v\n--- body ---\n%s", err, body)
	}
	return out
}

func servingPropsGet(t *testing.T, srv *Server) (int, []byte) {
	t.Helper()
	rec := httptest.NewRecorder()
	srv.handleProps(rec, httptest.NewRequest(http.MethodGet, "/props", nil))
	return rec.Code, rec.Body.Bytes()
}

func servingSlotsGet(t *testing.T, srv *Server) (int, []byte) {
	t.Helper()
	rec := httptest.NewRecorder()
	srv.handleSlots(rec, httptest.NewRequest(http.MethodGet, "/slots", nil))
	return rec.Code, rec.Body.Bytes()
}

func requireJSONNumber(t *testing.T, obj map[string]json.RawMessage, key string) float64 {
	t.Helper()
	raw, ok := obj[key]
	if !ok {
		t.Fatalf("key %q is absent; an unreported field must be omitted, not defaulted", key)
	}
	var n float64
	if err := json.Unmarshal(raw, &n); err != nil {
		t.Fatalf("key %q is not a JSON number (%s): %v", key, raw, err)
	}
	return n
}

func TestServingProps(t *testing.T) {
	t.Run("props", func(t *testing.T) {
		for _, tt := range []struct {
			name           string
			srv            *Server
			wantTotalSlots int
		}{
			{
				name:           "no_admission_controller_omits_total_slots",
				srv:            &Server{},
				wantTotalSlots: -1,
			},
			{
				name:           "reports_the_live_admission_running_set_cap",
				srv:            &Server{admissionCtl: NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 7})},
				wantTotalSlots: 7,
			},
			{
				name:           "uncapped_running_set_omits_total_slots",
				srv:            &Server{admissionCtl: NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 0})},
				wantTotalSlots: -1,
			},
			{
				name:           "shipping_default_cap",
				srv:            &Server{admissionCtl: NewAdmissionController(DefaultAdmissionPolicy())},
				wantTotalSlots: DefaultAdmissionPolicy().MaxNumSeqs,
			},
		} {
			t.Run(tt.name, func(t *testing.T) {
				code, body := servingPropsGet(t, tt.srv)
				if code != http.StatusOK {
					t.Fatalf("GET /props status = %d, want 200", code)
				}
				fields := propsKeys(t, body)

				if _, ok := fields["default_generation_settings"]; !ok {
					t.Error("default_generation_settings absent; the consumer requires the object")
				}
				if _, ok := fields["build_info"]; !ok {
					t.Error("build_info absent; the consumer requires the string")
				}
				for _, key := range []string{"endpoint_slots", "endpoint_metrics"} {
					var b bool
					raw, ok := fields[key]
					if !ok {
						t.Errorf("%s absent; the consumer requires the bool", key)
						continue
					}
					if err := json.Unmarshal(raw, &b); err != nil {
						t.Errorf("%s is not a JSON bool (%s): %v", key, raw, err)
						continue
					}
					if !b {
						t.Errorf("%s = false, want true: this build serves the route", key)
					}
				}

				if tt.wantTotalSlots < 0 {
					if raw, ok := fields["total_slots"]; ok {
						t.Errorf("total_slots = %s, want the key ABSENT: this server shape has no running-set cap to report", raw)
					}
				} else {
					if got := requireJSONNumber(t, fields, "total_slots"); int(got) != tt.wantTotalSlots {
						t.Errorf("total_slots = %v, want the live admission MaxNumSeqs %d", got, tt.wantTotalSlots)
					}
					if strings.TrimSpace(string(fields["fak_total_slots_source"])) == "" {
						t.Error("fak_total_slots_source is empty; a declared cap must name the field it was read from")
					}
				}

				var dgs map[string]json.RawMessage
				if raw, ok := fields["default_generation_settings"]; ok {
					if err := json.Unmarshal(raw, &dgs); err != nil {
						t.Fatalf("default_generation_settings is not an object (%s): %v", raw, err)
					}
					if raw, ok := dgs["n_ctx"]; ok {
						t.Errorf("n_ctx = %s, want ABSENT: no in-kernel model declared a context window", raw)
					}
				}
			})
		}
	})

	t.Run("slots", func(t *testing.T) {
		restore := swapCacheObserver(cacheobs.New())
		defer restore()

		srv := &Server{}
		code, body := servingSlotsGet(t, srv)
		if code != http.StatusOK {
			t.Fatalf("GET /slots status = %d, want 200", code)
		}
		var slots []map[string]json.RawMessage
		if err := json.Unmarshal(body, &slots); err != nil {
			t.Fatalf("GET /slots body is not a JSON array: %v\n--- body ---\n%s", err, body)
		}
		if len(slots) != 1 {
			t.Fatalf("GET /slots returned %d entries, want exactly 1: fak's in-kernel path has ONE shared resident KV prefix, so there is no per-session slot list to enumerate", len(slots))
		}
		slot := slots[0]
		for _, key := range []string{"n_prompt_tokens", "n_prompt_tokens_processed", "n_prompt_tokens_cache"} {
			if got := requireJSONNumber(t, slot, key); got != 0 {
				t.Errorf("%s = %v, want 0 on an idle tap", key, got)
			}
		}
		var scope string
		if err := json.Unmarshal(slot["fak_scope"], &scope); err != nil || strings.TrimSpace(scope) == "" {
			t.Errorf("fak_scope must state that these are process-lifetime totals, got %q", string(slot["fak_scope"]))
		}
		var model string
		if err := json.Unmarshal(slot["fak_slot_model"], &model); err != nil || strings.TrimSpace(model) == "" {
			t.Errorf("fak_slot_model must state fak's shared-prefix KV topology, got %q", string(slot["fak_slot_model"]))
		}
		var source map[string]string
		if err := json.Unmarshal(slot["fak_source"], &source); err != nil {
			t.Fatalf("fak_source is not an object: %v", err)
		}
		if got := source["n_prompt_tokens_cache"]; got != "fak_gateway_kv_prefix_reused_tokens_total" {
			t.Errorf("fak_source[n_prompt_tokens_cache] = %q, want the /metrics family the counter mirrors", got)
		}
	})

	t.Run("slots_mirrors_the_metrics_tap", func(t *testing.T) {
		restore := swapCacheObserver(cacheobs.New())
		defer restore()
		cacheobs.Default.Observe(900, 256)

		scrape := newTestServer(t).renderMetrics()
		for _, want := range []string{
			"fak_gateway_kv_prefix_prompt_tokens_total 900",
			"fak_gateway_kv_prefix_reused_tokens_total 256",
		} {
			if !strings.Contains(scrape, want) {
				t.Fatalf("scrape does not carry the fed total %q\n--- metrics ---\n%s", want, scrape)
			}
		}

		code, body := servingSlotsGet(t, &Server{})
		if code != http.StatusOK {
			t.Fatalf("GET /slots status = %d, want 200", code)
		}
		var slots []map[string]json.RawMessage
		if err := json.Unmarshal(body, &slots); err != nil {
			t.Fatalf("decode slots: %v", err)
		}
		if got := requireJSONNumber(t, slots[0], "n_prompt_tokens"); got != 900 {
			t.Errorf("n_prompt_tokens = %v, want the live 900", got)
		}
		if got := requireJSONNumber(t, slots[0], "n_prompt_tokens_cache"); got != 256 {
			t.Errorf("n_prompt_tokens_cache = %v, want the live 256", got)
		}
	})
}

func TestPropsRouteReachability(t *testing.T) {
	src, err := os.ReadFile("http.go")
	if err != nil {
		t.Fatalf("read http.go: %v", err)
	}
	text := string(src)

	for _, want := range []string{
		`{"/props", s.handleProps}`,
		`{"/slots", s.handleSlots}`,
	} {
		if !strings.Contains(text, want) {
			t.Errorf("http.go must register %s in routeTable(): without the registration the handler is unreachable and a llama-server-shaped consumer reads a 404", want)
		}
	}
	authSrc, err := os.ReadFile("http_auth.go")
	if err != nil {
		t.Fatalf("read http_auth.go: %v", err)
	}
	if !strings.Contains(string(authSrc), `"/props", "/slots"`) {
		t.Error("http_auth.go must admit /props and /slots in readScopedPath alongside /metrics")
	}

	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	for path, wantKey := range map[string]string{
		"/props": "default_generation_settings",
		"/slots": "n_prompt_tokens",
	} {
		resp, err := http.Get(ts.URL + path)
		if err != nil {
			t.Fatalf("GET %s: %v", path, err)
		}
		body := readAndCloseBody(t, resp)
		if resp.StatusCode != http.StatusOK {
			t.Errorf("GET %s status = %d, want 200 (the route is registered but not serving)", path, resp.StatusCode)
			continue
		}
		if !strings.Contains(string(body), wantKey) {
			t.Errorf("GET %s body does not carry %q:\n%s", path, wantKey, body)
		}
	}
}

func readAndCloseBody(t *testing.T, resp *http.Response) []byte {
	t.Helper()
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	return body
}

func TestServingPropsAdmissionTokenBudget(t *testing.T) {
	budgetKeys := []string{"admission_token_budget", "admission_token_budget_source", "admission_prealloc_tokens"}

	t.Run("no_admission_controller_omits_budget", func(t *testing.T) {
		_, body := servingPropsGet(t, &Server{})
		fields := propsKeys(t, body)
		for _, key := range budgetKeys {
			if raw, ok := fields[key]; ok {
				t.Errorf("%s = %s, want the key ABSENT without an admission controller", key, raw)
			}
		}
	})

	for _, tt := range []struct {
		name         string
		policy       AdmissionPolicy
		budget       int
		provenance   string
		wantPrealloc int
	}{
		{name: "measured_budget_custom_prealloc", policy: AdmissionPolicy{MaxNumSeqs: 256, PreallocCeiling: 512}, budget: 12345, provenance: "measured", wantPrealloc: 512},
		{name: "explicit_budget_default_prealloc", policy: AdmissionPolicy{MaxNumSeqs: 256}, budget: 8192, provenance: "explicit", wantPrealloc: DefaultPreallocCeiling},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ctl := NewAdmissionController(tt.policy)
			ctl.SetTokenBudgetWithProvenance(tt.budget, tt.provenance)
			_, body := servingPropsGet(t, &Server{admissionCtl: ctl})
			fields := propsKeys(t, body)

			if got := requireJSONNumber(t, fields, "admission_token_budget"); int(got) != tt.budget {
				t.Errorf("admission_token_budget = %v, want %d", got, tt.budget)
			}
			var src string
			if err := json.Unmarshal(fields["admission_token_budget_source"], &src); err != nil || src != tt.provenance {
				t.Errorf("admission_token_budget_source = %s, want %q", fields["admission_token_budget_source"], tt.provenance)
			}
			if got := requireJSONNumber(t, fields, "admission_prealloc_tokens"); int(got) != tt.wantPrealloc {
				t.Errorf("admission_prealloc_tokens = %v, want %d", got, tt.wantPrealloc)
			}
		})
	}
}
