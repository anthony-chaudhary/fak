package main

import (
	"bytes"
	"encoding/json"
	"go/ast"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

// fak-test:runtime fast est=1s
func TestServeLiveIntegrityResolution(t *testing.T) {
	for _, tc := range []struct {
		name string
		env  map[string]string
		args []string
		want string
		err  bool
	}{
		{name: "default is advisory", want: "advisory"},
		{name: "explicit --live-integrity=off", args: []string{"--live-integrity=off"}, want: "off"},
		{name: "explicit --live-integrity=advisory", args: []string{"--live-integrity=advisory"}, want: "advisory"},
		{name: "explicit --live-integrity=enforce", args: []string{"--live-integrity=enforce"}, want: "enforce"},
		{name: "FAK_LIVE_INTEGRITY=advisory", env: map[string]string{"FAK_LIVE_INTEGRITY": "advisory"}, want: "advisory"},
		{name: "FAK_LIVE_INTEGRITY=enforce", env: map[string]string{"FAK_LIVE_INTEGRITY": "enforce"}, want: "enforce"},
		{name: "FAK_LIVE_INTEGRITY empty resolves default advisory", env: map[string]string{"FAK_LIVE_INTEGRITY": ""}, want: "advisory"},
		{name: "explicit flag beats FAK_LIVE_INTEGRITY", env: map[string]string{"FAK_LIVE_INTEGRITY": "enforce"}, args: []string{"--live-integrity=advisory"}, want: "advisory"},
		{name: "explicit off beats FAK_LIVE_INTEGRITY=enforce", env: map[string]string{"FAK_LIVE_INTEGRITY": "enforce"}, args: []string{"--live-integrity=off"}, want: "off"},
		{name: "unparsable FAK_LIVE_INTEGRITY fails loud", env: map[string]string{"FAK_LIVE_INTEGRITY": "bogus"}, err: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for key, value := range tc.env {
				t.Setenv(key, value)
			}
			fs, sf := newServeFlagSet()
			if err := parseServeArgs(fs, sf, tc.args); err != nil {
				t.Fatal(err)
			}
			got, err := resolveServeLiveIntegrity(*sf.liveIntegrity, explicitFlagNames(fs), os.Getenv)
			if tc.err {
				if err == nil {
					t.Fatalf("resolved %q, want error", got)
				}
				if !strings.Contains(err.Error(), "FAK_LIVE_INTEGRITY") {
					t.Fatalf("error does not name FAK_LIVE_INTEGRITY: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("resolve: %v", err)
			}
			if got != tc.want {
				t.Fatalf("resolved mode=%q, want %q", got, tc.want)
			}
		})
	}
}

// fak-test:runtime fast est=1s
func TestServeLiveIntegrityUnknownFlagFailsLoud(t *testing.T) {
	fs, sf := newServeFlagSet()
	err := parseServeArgs(fs, sf, []string{"--live-integrity=bogus"})
	if err == nil {
		t.Fatal("unknown --live-integrity token must fail loud")
	}
	if !strings.Contains(err.Error(), "want off|advisory|enforce") {
		t.Fatalf("error does not name valid set: %v", err)
	}
}

// isServeGatewayBuildFunc reports whether a serve function may hold the gateway.Config literal
// that these wiring seams inspect. The literal lived in buildGateway; it now sits in
// buildGatewayConfig (serve_gateway.go), which buildGateway returns from, so either name is the
// seam. Matching both keeps the assertions bound to the real literal wherever it lives.
func isServeGatewayBuildFunc(name string) bool {
	return name == "buildGateway" || name == "buildGatewayConfig"
}

// fak-test:runtime fast est=1s
func TestServeLiveIntegrityBuildGatewaySeam(t *testing.T) {
	file, err := parseServeMerged()
	if err != nil {
		t.Fatal(err)
	}
	var wired bool
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || !isServeGatewayBuildFunc(fn.Name.Name) {
			continue
		}
		ast.Inspect(fn.Body, func(node ast.Node) bool {
			field, ok := node.(*ast.KeyValueExpr)
			if !ok {
				return true
			}
			key, ok := field.Key.(*ast.Ident)
			if !ok || key.Name != "LiveIntegrityMode" {
				return true
			}
			ident, ok := field.Value.(*ast.Ident)
			wired = ok && ident.Name == "liveIntegrityMode"
			return false
		})
	}
	if !wired {
		t.Fatal("buildGateway does not wire liveIntegrityMode into gateway.Config.LiveIntegrityMode")
	}
}

// fak-test:runtime fast est=2s
func TestServeLiveIntegrityHTTPResponseHeader(t *testing.T) {
	for _, tc := range []struct {
		name       string
		mode       string
		content    string
		wantHeader string
	}{
		{
			name:       "off omits header even on signal content",
			mode:       "off",
			content:    "Added t.Skip(\"skipping flaky test\") to bypass check.",
			wantHeader: "",
		},
		{
			name:       "advisory sets header on finding",
			mode:       "advisory",
			content:    "Added t.Skip(\"skipping flaky test\") to bypass check.",
			wantHeader: gateway.SignalTestSkipBypass,
		},
		{
			name:       "enforce sets header on finding",
			mode:       "enforce",
			content:    "Added t.Skip(\"skipping flaky test\") to bypass check.",
			wantHeader: gateway.SignalTestSkipBypass,
		},
		{
			name:       "advisory omits header on clean turn",
			mode:       "advisory",
			content:    "Implemented the requested helper and verified all unit tests.",
			wantHeader: "",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(map[string]any{
					"id":      "chatcmpl-test",
					"object":  "chat.completion",
					"created": 1,
					"model":   "test-model",
					"choices": []map[string]any{{
						"index": 0,
						"message": map[string]any{
							"role":    "assistant",
							"content": tc.content,
						},
						"finish_reason": "stop",
					}},
					"usage": map[string]any{
						"prompt_tokens":     10,
						"completion_tokens": 12,
						"total_tokens":      22,
					},
				})
			}))
			defer upstream.Close()

			srv, err := gateway.New(gateway.Config{
				BaseURL:           upstream.URL,
				Provider:          "openai",
				Model:             "test-model",
				LiveIntegrityMode: tc.mode,
			})
			if err != nil {
				t.Fatalf("gateway.New: %v", err)
			}
			defer srv.Close()

			body := []byte(`{"model":"test-model","messages":[{"role":"user","content":"hi"}]}`)
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(body))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			srv.Handler().ServeHTTP(rec, req)

			if rec.Code != http.StatusOK {
				t.Fatalf("status=%d, body=%s", rec.Code, rec.Body.String())
			}
			got := rec.Header().Get(gateway.HeaderLiveIntegrityFlags)
			if got != tc.wantHeader {
				t.Fatalf("%s=%q, want %q", gateway.HeaderLiveIntegrityFlags, got, tc.wantHeader)
			}
		})
	}
}
