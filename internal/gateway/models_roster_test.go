package gateway

import (
	"encoding/json"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/modelroute"
)

func TestModelsAdvertisesRosterCatalog(t *testing.T) {
	roster := &modelroute.Roster{Version: modelroute.RosterVersion, Accounts: []modelroute.Account{{ID: "local", Kind: modelroute.KindLocal}}, Bindings: []modelroute.Binding{{Model: "zeta", Account: "local"}, {Model: "boot-model", Account: "local"}, {Model: "alpha", Account: "local"}}}
	got, raw := modelsCatalog(t, &Server{model: "boot-model", roster: roster})
	want := []string{"alpha", "boot-model", "zeta"}
	if !reflect.DeepEqual(got.data, want) || !reflect.DeepEqual(got.codex, want) {
		t.Fatalf("catalog data=%v codex=%v, want %v", got.data, got.codex, want)
	}
	for _, field := range []string{"account", "base_url", "cred_env", "upstream_model"} {
		if strings.Contains(raw, `"`+field+`"`) {
			t.Fatalf("catalog leaks roster field %q: %s", field, raw)
		}
	}
	plain, _ := modelsCatalog(t, &Server{model: "boot-model"})
	if !reflect.DeepEqual(plain.data, []string{"boot-model"}) || !reflect.DeepEqual(plain.codex, []string{"boot-model"}) {
		t.Fatalf("no-roster catalog changed: data=%v codex=%v", plain.data, plain.codex)
	}
}

type modelCatalogIDs struct{ data, codex []string }

func modelsCatalog(t *testing.T, s *Server) (modelCatalogIDs, string) {
	t.Helper()
	rec := httptest.NewRecorder()
	s.handleModels(rec, httptest.NewRequest("GET", "/v1/models", nil))
	if rec.Code != 200 {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	var body struct {
		Data   []map[string]any `json:"data"`
		Models []map[string]any `json:"models"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode: %v", err)
	}
	var ids modelCatalogIDs
	for _, row := range body.Data {
		ids.data = append(ids.data, row["id"].(string))
	}
	for _, row := range body.Models {
		ids.codex = append(ids.codex, row["slug"].(string))
	}
	return ids, rec.Body.String()
}

// modelsContextLength returns the context_length /v1/models advertises for id (0 = absent).
func modelsContextLength(t *testing.T, s *Server, id string) int {
	t.Helper()
	rec := httptest.NewRecorder()
	s.handleModels(rec, httptest.NewRequest("GET", "/v1/models", nil))
	if rec.Code != 200 {
		t.Fatalf("status=%d body=%s", rec.Code, rec.Body.String())
	}
	var body struct {
		Data []map[string]any `json:"data"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode: %v", err)
	}
	for _, row := range body.Data {
		if row["id"] == id {
			v, _ := row["context_length"].(float64)
			return int(v)
		}
	}
	t.Fatalf("model %q not advertised: %s", id, rec.Body.String())
	return -1
}

// TestModelsRosterChainAdvertisesMinimumKnownWindow covers the fallback-chain min rule:
// the advertised window is the min of the probed primary window and every chain member's
// declared ContextTokens; unknown (0) members do not veto; a single-member chain is unchanged.
func TestModelsRosterChainAdvertisesMinimumKnownWindow(t *testing.T) {
	roster := &modelroute.Roster{
		Version: modelroute.RosterVersion,
		Accounts: []modelroute.Account{
			{ID: "small", Kind: modelroute.KindLocal, ContextTokens: 8192},
			{ID: "large", Kind: modelroute.KindLocal, ContextTokens: 131072},
			{ID: "undeclared", Kind: modelroute.KindLocal},
		},
		Bindings: []modelroute.Binding{
			{Model: "small-first", Account: "small", Fallbacks: []modelroute.FallbackTarget{{Account: "large"}}},
			{Model: "large-first", Account: "large", Fallbacks: []modelroute.FallbackTarget{{Account: "small"}}},
			{Model: "undeclared-first", Account: "undeclared", Fallbacks: []modelroute.FallbackTarget{{Account: "large"}}},
			{Model: "all-undeclared", Account: "undeclared", Fallbacks: []modelroute.FallbackTarget{{Account: "undeclared"}}},
			{Model: "override-hop", Account: "large", Fallbacks: []modelroute.FallbackTarget{{Account: "undeclared", ContextTokens: 16384}}},
			{Model: "solo-large", Account: "large"},
			{Model: "solo-undeclared", Account: "undeclared"},
		},
	}
	cases := []struct {
		id     string
		probed int
		want   int
	}{
		{"small-first", 65536, 8192},    // declared primary min beats a larger probe
		{"large-first", 0, 8192},        // unprobed primary: min of declared chain
		{"large-first", 4096, 4096},     // probed primary below every declared limit
		{"undeclared-first", 0, 131072}, // unknown primary does not veto the known fallback
		{"all-undeclared", 0, 0},        // nothing known anywhere -> unknown
		{"override-hop", 0, 16384},      // per-hop FallbackTarget.ContextTokens override is honoured
		{"solo-large", 65536, 65536},    // single member: probed only, declared 131072 ignored
		{"solo-undeclared", 0, 0},       // single member, nothing probed -> unknown
		{"solo-undeclared", 2048, 2048}, // single member, probed -> probed
	}
	for _, tc := range cases {
		s := &Server{model: "boot-model", roster: roster, upstreamWindows: newUpstreamWindowCache()}
		if tc.probed > 0 {
			s.upstreamWindows.record(tc.id, tc.probed)
		}
		if got := modelsContextLength(t, s, tc.id); got != tc.want {
			t.Fatalf("%s probed=%d: context_length=%d, want %d", tc.id, tc.probed, got, tc.want)
		}
	}
}
