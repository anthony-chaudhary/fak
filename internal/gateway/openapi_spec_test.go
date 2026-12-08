package gateway

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/pkg/gatewayauth"
)

var specPathFor = map[string]string{
	"/":                             "/",
	"/a2a/v1/messages":              "/a2a/v1/messages",
	"/a2a/v1/tasks":                 "/a2a/v1/tasks",
	"/a2a/v1/agent-card":            "/a2a/v1/agent-card",
	"/a2a/v1/tasks/":                "/a2a/v1/tasks/{task_id}",
	"/v1/chat/completions":          "/v1/chat/completions",
	"/v1/completions":               "/v1/completions",
	"/v1/responses":                 "/v1/responses",
	"/v1/responses/":                "/v1/responses/{response_id}",
	"/v1/embeddings":                "/v1/embeddings",
	"/v1/moderations":               "/v1/moderations",
	"/v1/messages":                  "/v1/messages",
	"/v1/messages/count_tokens":     "/v1/messages/count_tokens",
	"/v1beta/":                      "/v1beta/models/{model}:generateContent",
	"/v1/fak/syscall":               "/v1/fak/syscall",
	"/v1/fak/tokenize":              "/v1/fak/tokenize",
	"/v1/fak/control/directives":    "/v1/fak/control/directives",
	"/v1/fak/control/directives/":   "/v1/fak/control/directives/{id}",
	"/v1/fak/features":              "/v1/fak/features",
	"/v1/fak/adjudicate":            "/v1/fak/adjudicate",
	"/v1/fak/admit":                 "/v1/fak/admit",
	"/v1/fak/cache/posture":         "/v1/fak/cache/posture",
	"/v1/fak/changes":               "/v1/fak/changes",
	"/v1/fak/events":                "/v1/fak/events",
	"/v1/fak/vcache/score":          "/v1/fak/vcache/score",
	"/v1/fak/vcache/actions":        "/v1/fak/vcache/actions",
	"/v1/fak/usage/cache-alignment": "/v1/fak/usage/cache-alignment",
	"/v1/fak/usage/ledger":          "/v1/fak/usage/ledger",
	"/v1/fak/session-audit/actions": "/v1/fak/session-audit/actions",
	"/v1/fak/ctxvalue":              "/v1/fak/ctxvalue",
	"/v1/fak/revoke":                "/v1/fak/revoke",
	"/v1/fak/context/change":        "/v1/fak/context/change",
	"/v1/fak/policy":                "/v1/fak/policy",
	"/v1/fak/policy/reload":         "/v1/fak/policy/reload",
	"/v1/fak/policy/rollback":       "/v1/fak/policy/rollback",
	"/v1/fak/mcp":                   "/v1/fak/mcp",
	"/v1/control/config":            "/v1/control/config",
	"/v1/fak/control/config":        "/v1/fak/control/config",
	"/v1/control/apply":             "/v1/control/apply",
	"/v1/fak/control/apply":         "/v1/fak/control/apply",
	"/v1/control/events":            "/v1/control/events",
	"/v1/fak/control/events":        "/v1/fak/control/events",
	"/v1/control/telemetry":         "/v1/control/telemetry",
	"/v1/fak/control/telemetry":     "/v1/fak/control/telemetry",
	"/v1/fak/route/reload":          "/v1/fak/route/reload",
	"/v1/fak/kv/reload":             "/v1/fak/kv/reload",
	"/v1/fak/components":            "/v1/fak/components",
	"/v1/fak/components/reload":     "/v1/fak/components/reload",
	"/v1/fak/components/rollback":   "/v1/fak/components/rollback",
	"/v1/fak/trace/reset":           "/v1/fak/trace/reset",
	"/v1/fak/trace/":                "/v1/fak/trace/{trace_id}",
	"/v1/fak/session/changes":       "/v1/fak/session/changes",
	"/v1/fak/session/":              "/v1/fak/session/{trace_id}",
	"/v1/fak/fleet":                 "/v1/fak/fleet",
	"/v1/fak/sessions":              "/v1/fak/sessions",
	"/v1/fak/observation":           "/v1/fak/observation",
	"/v1/fak/observation/requests":  "/v1/fak/observation/requests",
	"/v1/fak/observation/engine":    "/v1/fak/observation/engine",
	"/v1/fak/perf/recent":           "/v1/fak/perf/recent",
	"/v1/fak/perf/phases":           "/v1/fak/perf/phases",
	"/v1/fak/features/proof":        "/v1/fak/features/proof",
	"/v1/fak/loops":                 "/v1/fak/loops",
	"/v1/fak/tasks":                 "/v1/fak/tasks",
	"/v1/fak/sharedtask/":           "/v1/fak/sharedtask/{task_id}",
	"/v1/fak/agent/sessions":        "/v1/fak/agent/sessions",
	"/v1/fak/account/rehome":        "/v1/fak/account/rehome",
	"/v1/fak/discovery/":            "/v1/fak/discovery/{session_id}",
	"/v1/router/status":             "/v1/router/status",
	"/v1/models":                    "/v1/models",
	"/v1/leases":                    "/v1/leases",
	"/v1/leases/":                   "/v1/leases/{op}",
	"/v1/sessions":                  "/v1/sessions",
	"/mcp":                          "/mcp",
	gatewayauth.KeyProofPath:        gatewayauth.KeyProofPath,
	"/healthz":                      "/healthz",
	"/metrics":                      "/metrics",
	"/props":                        "/props",
	"/slots":                        "/slots",
	"/v1/serve/status":              "/v1/serve/status",
	"/debug/vars":                   "/debug/vars",
	"/debug/guard-audit":            "/debug/guard-audit",
}

const openAPISpecPath = "../../docs/fak/openapi.yaml"

func TestServedRouteMappingIsExhaustive(t *testing.T) {
	for _, rt := range (&Server{}).routeTable() {
		if _, ok := specPathFor[rt.pattern]; !ok {
			t.Errorf("route %q is served by routeTable() but unmapped in specPathFor — add the mapping AND document the path in %s",
				rt.pattern, openAPISpecPath)
		}
	}
}

func TestOpenAPISpecDocumentsEveryServedRoute(t *testing.T) {
	raw, err := os.ReadFile(filepath.FromSlash(openAPISpecPath))
	if err != nil {
		t.Fatalf("read %s: %v", openAPISpecPath, err)
	}
	spec := string(raw)

	for _, rt := range (&Server{}).routeTable() {
		want, ok := specPathFor[rt.pattern]
		if !ok {
			continue
		}
		if !specHasPathKey(spec, want) {
			t.Errorf("docs/fak/openapi.yaml does not document served route %q (expected an OpenAPI path key %q)", rt.pattern, want)
		}
	}
}

func TestNativeTokenizeOpenAPIContract(t *testing.T) {
	raw, err := os.ReadFile(filepath.FromSlash(openAPISpecPath))
	if err != nil {
		t.Fatalf("read %s: %v", openAPISpecPath, err)
	}
	spec := string(raw)

	if !specHasPathKey(spec, "/v1/fak/tokenize") {
		t.Fatalf("docs/fak/openapi.yaml does not declare the /v1/fak/tokenize path")
	}
	if !specDeclaresPostForPath(spec, "/v1/fak/tokenize") {
		t.Errorf("docs/fak/openapi.yaml declares /v1/fak/tokenize but not a POST operation")
	}

	for _, want := range []string{
		"NativeTokenizeRequest:",
		"1 MiB",
		"'#/components/schemas/NativeTokenizeRequest'",
	} {
		if !strings.Contains(spec, want) {
			t.Errorf("docs/fak/openapi.yaml is missing %q for the native tokenize request", want)
		}
	}

	if !strings.Contains(spec, "PromptEncoding:") {
		t.Errorf("docs/fak/openapi.yaml is missing the PromptEncoding schema")
	}
	if !strings.Contains(spec, "'#/components/schemas/PromptEncoding'") {
		t.Errorf("docs/fak/openapi.yaml does not reference PromptEncoding from the tokenize 200 response")
	}

	promptEncoding := specSchemaBlock(spec, "PromptEncoding")
	if promptEncoding == "" {
		t.Fatalf("PromptEncoding schema block not found")
	}
	for _, field := range []string{
		"model_id:", "renderer_id:", "tokenizer_id:",
		"token_ids:", "prompt_tokens:",
		"context_window_tokens:", "reserved_output_tokens:",
		"rendered_sha256:",
	} {
		if !strings.Contains(promptEncoding, field) {
			t.Errorf("PromptEncoding schema does not declare %q", field)
		}
	}
	if !strings.Contains(promptEncoding, "equals `len(token_ids)`") {
		t.Errorf("PromptEncoding must tie prompt_tokens to the exact len(token_ids)")
	}
	if !strings.Contains(promptEncoding, "NEVER echoed") {
		t.Errorf("PromptEncoding must declare that the source prompt text is never echoed")
	}

	req := specSchemaBlock(spec, "NativeTokenizeRequest")
	if !strings.Contains(req, "ordinary-serving adapter subset") {
		t.Errorf("NativeTokenizeRequest must declare the ordinary-serving adapter subset")
	}

	served := false
	for _, rt := range (&Server{}).routeTable() {
		served = served || rt.pattern == "/v1/fak/tokenize"
	}
	if !served {
		t.Error("routeTable() does not register the documented /v1/fak/tokenize route")
	}
}

func TestProvisionalControlIngressOpenAPIContract(t *testing.T) {
	raw, err := os.ReadFile(filepath.FromSlash(openAPISpecPath))
	if err != nil {
		t.Fatalf("read %s: %v", openAPISpecPath, err)
	}
	spec := string(raw)

	if !specDeclaresMethodForPath(spec, "/v1/fak/control/directives", "post") {
		t.Error("control directive collection must declare POST")
	}
	if !specDeclaresMethodForPath(spec, "/v1/fak/control/directives/{id}", "get") {
		t.Error("control directive item must declare GET")
	}
	if got := specPathFor["/v1/fak/control/directives"]; got != "/v1/fak/control/directives" {
		t.Errorf("collection route mapping = %q", got)
	}
	if got := specPathFor["/v1/fak/control/directives/"]; got != "/v1/fak/control/directives/{id}" {
		t.Errorf("item subtree route mapping = %q", got)
	}

	directive := specSchemaBlock(spec, "ControlDirective")
	for _, want := range []string{
		"additionalProperties: false",
		"required: [id, target, generation, action]",
		"1 MiB (1048576 bytes)",
		"maxLength: 1024",
		"pattern: '^(?!\\.{1,2}$)[A-Za-z0-9._~-]+$'",
		"format: uint64",
		"minimum: 1",
		"increments by exactly one",
		"enum: [cancel, pause, resume, steer, reprioritize, redirect, stop]",
		"x-max-body-bytes: 1048576",
	} {
		if !strings.Contains(directive, want) {
			t.Errorf("ControlDirective schema is missing %q", want)
		}
	}
	if got := strings.Count(directive, "maxLength: 1024"); got != 2 {
		t.Errorf("ControlDirective must bound both id and target at 1024 bytes; found %d bounds", got)
	}

	receipt := specSchemaBlock(spec, "ControlReceipt")
	for _, want := range []string{
		"required: [id, target, action, state, generation, sequence]",
		"enum: [accepted, delivered, unknown, unavailable, denied]",
		"provisioned single-writer journal",
		"durable commit could not be",
		"it is not an accepted or delivered receipt",
	} {
		if !strings.Contains(receipt, want) {
			t.Errorf("ControlReceipt schema is missing %q", want)
		}
	}

	collection := specPathBlock(spec, "/v1/fak/control/directives")
	for _, want := range []string{
		"'202':", "'409':", "'503':",
		"same canonical directive is idempotent",
		"including for LAN callers",
		"not human C0 proof",
		"bearerAuth: []", "apiKeyAuth: []",
		"text/plain:",
	} {
		if !strings.Contains(collection, want) {
			t.Errorf("control directive collection contract is missing %q", want)
		}
	}
	item := specPathBlock(spec, "/v1/fak/control/directives/{id}")
	if !strings.Contains(item, "'503':") {
		t.Error("control directive item contract must declare unavailable as 503")
	}
	for _, want := range []string{"The latest known receipt", "response body is empty", "text/plain:", "pattern: '^(?!\\.{1,2}$)[A-Za-z0-9._~-]+$'"} {
		if !strings.Contains(item, want) {
			t.Errorf("control directive item contract is missing %q", want)
		}
	}
	if strings.Contains(item, "#/components/responses/NotFound") {
		t.Error("control directive GET 404 must not claim the shared JSON NotFound envelope")
	}
}

func specDeclaresPostForPath(spec, path string) bool {
	return specDeclaresMethodForPath(spec, path, "post")
}

func specDeclaresMethodForPath(spec, path, method string) bool {
	lines := strings.Split(spec, "\n")
	inPath := false
	for _, line := range lines {
		key := strings.TrimSpace(line)
		trimmed := strings.Trim(strings.TrimSuffix(key, ":"), "'\"")
		switch {
		case trimmed == path && strings.HasSuffix(key, ":"):
			inPath = true
		case inPath && strings.HasPrefix(key, "/") && strings.HasSuffix(key, ":"):
			return false
		case inPath && key == method+":":
			return true
		}
	}
	return false
}

func specPathBlock(spec, path string) string {
	lines := strings.Split(spec, "\n")
	start := -1
	for i, line := range lines {
		key := strings.Trim(strings.TrimSuffix(strings.TrimSpace(line), ":"), "'\"")
		if key == path {
			start = i
			break
		}
	}
	if start < 0 {
		return ""
	}
	end := len(lines)
	for i := start + 1; i < len(lines); i++ {
		key := strings.TrimSpace(lines[i])
		if strings.HasPrefix(key, "/") && strings.HasSuffix(key, ":") {
			end = i
			break
		}
	}
	return strings.Join(lines[start:end], "\n")
}

func specSchemaBlock(spec, name string) string {
	lines := strings.Split(spec, "\n")
	start := -1
	for i, line := range lines {
		if strings.TrimSpace(line) == name+":" {
			start = i
			break
		}
	}
	if start < 0 {
		return ""
	}
	end := len(lines)
	for i := start + 1; i < len(lines); i++ {
		trimmed := strings.TrimSpace(lines[i])
		if trimmed == "" {
			continue
		}
		if len(lines[i])-len(strings.TrimLeft(lines[i], " ")) ==
			len(lines[start])-len(strings.TrimLeft(lines[start], " ")) &&
			strings.HasSuffix(trimmed, ":") {
			end = i
			break
		}
	}
	return strings.Join(lines[start:end], "\n")
}

func specHasPathKey(spec, path string) bool {
	for _, line := range strings.Split(spec, "\n") {
		key := strings.TrimSpace(line)
		key = strings.TrimSuffix(key, ":")
		key = strings.Trim(key, "'\"")
		if key == path {
			return true
		}
	}
	return false
}

// fak-test:runtime fast est=1ms lane=default
func TestKeyProofOpenAPIContract(t *testing.T) {
	raw, err := os.ReadFile(filepath.FromSlash(openAPISpecPath))
	if err != nil {
		t.Fatal(err)
	}
	spec := string(raw)
	marker := "\n  " + gatewayauth.KeyProofPath + ":\n"
	start := strings.Index(spec, marker)
	if start < 0 {
		t.Fatal("key-proof OpenAPI path missing")
	}
	section := spec[start+len(marker):]
	if end := strings.Index(section, "\n  /healthz:"); end >= 0 {
		section = section[:end]
	}
	for _, required := range []string{"get:", "security: []", "X-Fak-Auth-Challenge", "X-Fak-Auth-Proof", "32-byte", "fak-health-v1", "no-store", "'200':", "'400':", "'405':", "'503':", "Allow:", "GET", "relay", "Keyset-only"} {
		if !strings.Contains(section, required) {
			t.Errorf("key-proof OpenAPI contract missing %q", required)
		}
	}
}
