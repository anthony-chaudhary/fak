package gateway

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func newTenantScopeServer(t *testing.T) *Server {
	t.Helper()
	srv, err := New(Config{EngineID: "mock", Model: "m", RequireKey: "op-key", KeyPrincipals: map[string]string{"tenant-key": "acme"}})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return srv
}

func tenantScopeRequest(t *testing.T, srv *Server, method, path, key string) (int, string) {
	t.Helper()
	r := httptest.NewRequest(method, path, nil)
	if key != "" {
		r.Header.Set("Authorization", "Bearer "+key)
	}
	w := httptest.NewRecorder()
	srv.Handler().ServeHTTP(w, r)
	return w.Code, w.Body.String()
}

func TestWithAuthEnforcesTenantKeyScope(t *testing.T) {
	srv := newTenantScopeServer(t)

	refusals := []struct {
		name   string
		method string
		path   string
	}{
		{"tenant key on the policy reload verb", http.MethodPost, "/v1/fak/policy/reload"},
		{"tenant key on the route reload verb", http.MethodPost, "/v1/fak/route/reload"},
		{"tenant key on the control apply route", http.MethodPost, "/v1/control/apply"},
		{"tenant key on the control directive collection", http.MethodGet, "/v1/fak/control/directives"},
		{"tenant key on the revoke verb", http.MethodPost, "/v1/fak/revoke"},
		{"tenant key on the admin drain route", http.MethodGet, "/v1/admin/drain"},
	}
	for _, c := range refusals {
		code, body := tenantScopeRequest(t, srv, c.method, c.path, "tenant-key")
		if code != http.StatusForbidden {
			t.Errorf("%s: status = %d, want 403 (body: %s)", c.name, code, body)
		}
		if !strings.Contains(body, "scope_forbidden") {
			t.Errorf("%s: refusal body must carry scope_forbidden, got: %s", c.name, body)
		}
	}

	admitted := []struct {
		name   string
		method string
		path   string
	}{
		{"tenant key on the chat completions inference route", http.MethodPost, "/v1/chat/completions"},
		{"tenant key on the anthropic inference route", http.MethodPost, "/v1/messages"},
		{"tenant key on the model listing", http.MethodGet, "/v1/models"},
		{"tenant key on its own session surface", http.MethodGet, "/v1/fak/sessions"},
		{"tenant key on its own task surface", http.MethodGet, "/a2a/v1/tasks"},
	}
	for _, c := range admitted {
		code, body := tenantScopeRequest(t, srv, c.method, c.path, "tenant-key")
		if code == http.StatusUnauthorized || code == http.StatusForbidden {
			t.Errorf("%s: status = %d, want past the auth/scope gate (body: %s)", c.name, code, body)
		}
	}

	code, body := tenantScopeRequest(t, srv, http.MethodPost, "/v1/fak/policy/reload", "op-key")
	if code == http.StatusUnauthorized || strings.Contains(body, "scope_forbidden") {
		t.Errorf("operator key on the admin route must pass the scope gate: status = %d, body: %s", code, body)
	}

	code, _ = tenantScopeRequest(t, srv, http.MethodPost, "/v1/fak/policy/reload", "")
	if code != http.StatusUnauthorized {
		t.Errorf("no key on the admin route: status = %d, want 401", code)
	}
}
