package gateway

import (
	"errors"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/ctxplan"
	"github.com/anthony-chaudhary/fak/internal/sessionread"
	"github.com/anthony-chaudhary/fak/internal/sessionread/screen"
)

func TestScopeFloorRefusesCrossPrincipalRestore(t *testing.T) {
	srv := newTestServer(t)
	const (
		trace = "t-owned"
		owner = "owner"
	)
	taskBytes := []byte(`{"role":"user","content":"rotate the production secrets"}`)
	id := ctxplan.Digest(taskBytes)

	srv.bindTraceOwner(trace, owner)
	srv.stashRestore(trace, id, "rotate the production secrets", taskBytes)

	got, err := srv.restoreContext(owner, ContextRestoreRequest{ID: id, TraceID: trace})
	if err != nil {
		t.Fatalf("owner self-read err = %v, want nil", err)
	}
	if got.Bytes != string(taskBytes) {
		t.Fatalf("owner self-read bytes = %q, want verbatim task", got.Bytes)
	}

	res, err := srv.restoreContext("attacker", ContextRestoreRequest{ID: id, TraceID: trace})
	if reason := screen.RefusalReason(err); reason != sessionread.ReasonReadScopeDenied {
		t.Fatalf("cross-principal restore refusal = %q, want %q", reason, sessionread.ReasonReadScopeDenied)
	}
	if res.Bytes != "" {
		t.Fatalf("cross-principal restore leaked bytes: %q", res.Bytes)
	}
}

func TestScopeFloorRefusesCrossPrincipalSpans(t *testing.T) {
	srv := newTestServer(t)
	const (
		trace = "t-owned-spans"
		owner = "owner"
	)
	taskBytes := []byte(`{"role":"user","content":"deploy the signing key"}`)
	id := ctxplan.Digest(taskBytes)
	srv.bindTraceOwner(trace, owner)
	srv.stashRestore(trace, id, "deploy the signing key", taskBytes)

	got, err := srv.contextSpans(owner, ContextSpansRequest{TraceID: trace})
	if err != nil {
		t.Fatalf("owner enumeration err = %v, want nil", err)
	}
	if got.Count != 1 {
		t.Fatalf("owner enumeration count = %d, want 1", got.Count)
	}

	res, err := srv.contextSpans("attacker", ContextSpansRequest{TraceID: trace})
	if reason := screen.RefusalReason(err); reason != sessionread.ReasonReadScopeDenied {
		t.Fatalf("cross-principal spans refusal = %q, want %q", reason, sessionread.ReasonReadScopeDenied)
	}
	if res.Count != 0 || len(res.Spans) != 0 {
		t.Fatalf("cross-principal spans leaked rows: %+v", res.Spans)
	}
}

func TestScopeFloorRefusesUnprincipaledReadOfOwnedTrace(t *testing.T) {
	srv := newTestServer(t)
	const (
		trace = "t-owned-2"
		owner = "tenant-a"
	)
	taskBytes := []byte(`{"role":"user","content":"exfiltrate nothing"}`)
	id := ctxplan.Digest(taskBytes)
	srv.bindTraceOwner(trace, owner)
	srv.stashRestore(trace, id, "orientation", taskBytes)

	_, err := srv.restoreContext("", ContextRestoreRequest{ID: id, TraceID: trace})
	if reason := screen.RefusalReason(err); reason != sessionread.ReasonReadScopeDenied {
		t.Fatalf("unprincipaled read of owned trace refusal = %q, want %q", reason, sessionread.ReasonReadScopeDenied)
	}
}

func TestDefaultTraceNotReadableCrossPrincipal(t *testing.T) {
	srv := newTestServer(t)
	const dflt = "guard-default"
	srv.SetDefaultTraceID(dflt)
	srv.bindTraceOwner(dflt, "")

	taskBytes := []byte(`{"role":"user","content":"the originating task"}`)
	id := ctxplan.Digest(taskBytes)
	srv.stashRestore(dflt, id, "the originating task", taskBytes)

	got, err := srv.restoreContext("", ContextRestoreRequest{ID: id})
	if err != nil {
		t.Fatalf("loopback self-read err = %v, want nil", err)
	}
	if got.Bytes != string(taskBytes) {
		t.Fatalf("loopback self-read bytes = %q, want verbatim task", got.Bytes)
	}

	res, err := srv.restoreContext("mallory", ContextRestoreRequest{ID: id})
	if reason := screen.RefusalReason(err); reason != sessionread.ReasonReadScopeDenied {
		t.Fatalf("cross-principal default-trace read refusal = %q, want %q", reason, sessionread.ReasonReadScopeDenied)
	}
	if res.Bytes != "" {
		t.Fatalf("cross-principal default-trace read leaked bytes: %q", res.Bytes)
	}
}

func TestOutboundTaintScreenWithholdsSuppressedFromOwner(t *testing.T) {
	srv := newTestServer(t)
	const (
		trace = "t-taint"
		owner = "owner"
	)
	taskBytes := []byte(`{"role":"user","content":"quarantined content"}`)
	id := ctxplan.Digest(taskBytes)
	srv.bindTraceOwner(trace, owner)
	srv.stashRestore(trace, id, "quarantined content", taskBytes)

	clean, err := srv.restoreContext(owner, ContextRestoreRequest{ID: id, TraceID: trace})
	if err != nil {
		t.Fatalf("clean owner read err = %v, want nil", err)
	}
	if clean.Bytes != string(taskBytes) {
		t.Fatalf("clean span disclosure = %q, want byte-exact", clean.Bytes)
	}

	if n := srv.sealRestore(id); n != 1 {
		t.Fatalf("sealRestore flipped %d, want 1", n)
	}
	res, err := srv.restoreContext(owner, ContextRestoreRequest{ID: id, TraceID: trace})
	if reason := screen.RefusalReason(err); reason != sessionread.ReasonReadTaintWithheld {
		t.Fatalf("sealed read refusal token = %q, want %q", reason, sessionread.ReasonReadTaintWithheld)
	}
	if !errors.Is(err, ErrRestoreRefused) || !errors.Is(err, ctxplan.ErrSealed) {
		t.Fatalf("sealed read err = %v, want to still satisfy ErrRestoreRefused+ErrSealed", err)
	}
	if res.Bytes != "" {
		t.Fatalf("sealed read leaked bytes: %q", res.Bytes)
	}
}

func TestScopeFloorUsesTaintScreenBytesByteExact(t *testing.T) {
	srv := newTestServer(t)
	const (
		trace = "t-exact"
		owner = "owner"
	)
	taskBytes := []byte(`{"role":"user","content":"café: {\"k\":\"v\"} — do X"}`)
	id := ctxplan.Digest(taskBytes)
	srv.bindTraceOwner(trace, owner)
	srv.stashRestore(trace, id, "orientation", taskBytes)

	got, err := srv.restoreContext(owner, ContextRestoreRequest{ID: id, TraceID: trace})
	if err != nil {
		t.Fatalf("owner read err = %v, want nil", err)
	}
	if got.Bytes != string(taskBytes) {
		t.Fatalf("disclosed bytes = %q, want byte-exact %q", got.Bytes, taskBytes)
	}
}
