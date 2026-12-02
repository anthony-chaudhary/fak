package agent

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// strictLeadingTemplateServer mimics a leading-only jinja template served by llama.cpp:
// any system message after the first non-system message is a bare 500 with the template's
// own exception text. It records every request's roles for assertions.
func strictLeadingTemplateServer(t *testing.T, roles *[][]string) *httptest.Server {
	t.Helper()
	return httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req struct {
			Messages []struct {
				Role string `json:"role"`
			} `json:"messages"`
		}
		_ = json.Unmarshal(body, &req)
		var seen []string
		late := false
		seenNonSystem := false
		for _, m := range req.Messages {
			seen = append(seen, m.Role)
			if m.Role == "system" {
				if seenNonSystem {
					late = true
				}
			} else {
				seenNonSystem = true
			}
		}
		*roles = append(*roles, seen)
		if late {
			w.WriteHeader(http.StatusInternalServerError)
			_, _ = w.Write([]byte(`{"error":{"code":500,"message":"Jinja Exception: System message must be at the beginning."}}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"}}]}`))
	}))
}

// fak-test:runtime fast est=10ms lane=default
func TestSystemPlacementAnyLeavesTranscriptUntouched(t *testing.T) {
	t.Parallel()
	in := []Message{
		{Role: RoleSystem, Content: "base"},
		{Role: RoleUser, Content: "go"},
		{Role: RoleSystem, Content: "late directive"},
	}
	got := placeSystemMessages(in, SystemPlacementAny)
	if len(got) != len(in) || got[2].Role != RoleSystem {
		t.Fatalf("SystemPlacementAny rewrote the transcript: %+v", got)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestSystemPlacementLeadingOnlyFoldsLateSystemAndKeepsCallerSlice(t *testing.T) {
	t.Parallel()
	in := []Message{
		{Role: RoleSystem, Content: "base"},
		{Role: RoleUser, Content: "go"},
		{Role: RoleAssistant, Content: "looking"},
		{Role: RoleSystem, Content: "late directive"},
	}
	got := placeSystemMessages(in, SystemPlacementLeadingOnly)
	for i, m := range got[1:] {
		if m.Role == RoleSystem {
			t.Fatalf("message %d is still system after leading_only fold: %+v", i+1, got)
		}
	}
	if got[0].Role != RoleSystem || got[0].Content != "base" {
		t.Fatalf("leading system run changed: %+v", got[0])
	}
	if in[3].Role != RoleSystem {
		t.Fatalf("caller transcript mutated: %+v", in[3])
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestSystemPlacementDeclarationStrings(t *testing.T) {
	t.Parallel()
	if SystemPlacementAny.String() != "any" || SystemPlacementLeadingOnly.String() != "leading_only" {
		t.Fatalf("placement names: any=%q leading_only=%q", SystemPlacementAny, SystemPlacementLeadingOnly)
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestCompleteOpenAIChatPlacedPerBackendDeclaration(t *testing.T) {
	t.Parallel()
	conv := []Message{
		{Role: RoleSystem, Content: "base"},
		{Role: RoleUser, Content: "fix"},
		{Role: RoleSystem, Content: "objective changed"},
	}

	var anyRoles [][]string
	anySrv := strictLeadingTemplateServer(t, &anyRoles)
	defer anySrv.Close()
	if _, err := CompleteOpenAIChatPlaced(context.Background(), anySrv.Client(), anySrv.URL, "m", conv, SystemPlacementAny); err == nil {
		t.Fatalf("default placement must forward the late system message and hit the strict 500")
	}
	if len(anyRoles) != 1 || strings.Join(anyRoles[0], ",") != "system,user,system" {
		t.Fatalf("default placement altered the wire roles: %v", anyRoles)
	}

	var strictRoles [][]string
	strictSrv := strictLeadingTemplateServer(t, &strictRoles)
	defer strictSrv.Close()
	out, err := CompleteOpenAIChatPlaced(context.Background(), strictSrv.Client(), strictSrv.URL, "m", conv, SystemPlacementLeadingOnly)
	if err != nil {
		t.Fatalf("leading_only placement should fold the late system message: %v", err)
	}
	if out != "ok" {
		t.Fatalf("content = %q, want ok", out)
	}
	if len(strictRoles) != 1 || strings.Join(strictRoles[0], ",") != "system,user" {
		t.Fatalf("leading_only wire roles = %v, want system,user (late directive merged into trailing user turn)", strictRoles)
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestCompleteOpenAIChatDefaultUnchangedForLeadingOnlyTranscript(t *testing.T) {
	t.Parallel()
	conv := []Message{{Role: RoleSystem, Content: "base"}, {Role: RoleUser, Content: "hi"}}
	var roles [][]string
	srv := strictLeadingTemplateServer(t, &roles)
	defer srv.Close()
	if _, err := CompleteOpenAIChat(context.Background(), srv.Client(), srv.URL, "m", conv); err != nil {
		t.Fatalf("CompleteOpenAIChat on a leading-only transcript: %v", err)
	}
	if len(roles) != 1 || strings.Join(roles[0], ",") != "system,user" {
		t.Fatalf("wire roles = %v, want system,user", roles)
	}
}
