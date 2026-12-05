package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestPolicyObserveRouteAttestsInstalledFloor(t *testing.T) {
	srv := newTestServer(t)
	observes, reloads := 0, 0
	srv.observePolicy = func(context.Context) (PolicyObservation, error) {
		observes++
		return PolicyObservation{
			Source:          "floor.json",
			EffectiveDigest: "policy-sha256:abc123",
			Summary:         "posture: fail_closed",
		}, nil
	}
	srv.reloadPolicy = func(context.Context) (PolicyReloadResponse, error) {
		reloads++
		return PolicyReloadResponse{Reloaded: true}, nil
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, err := http.Get(ts.URL + "/v1/fak/policy")
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusOK {
		t.Fatalf("policy observe status = %d, want 200", r.StatusCode)
	}
	var resp PolicyObservation
	if err := json.NewDecoder(r.Body).Decode(&resp); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if observes != 1 || resp.Source != "floor.json" || resp.EffectiveDigest != "policy-sha256:abc123" || resp.Summary != "posture: fail_closed" {
		t.Fatalf("observes=%d response=%+v, want one observation carrying source+digest", observes, resp)
	}
	if reloads != 0 {
		t.Fatalf("reloads=%d, want 0 — observing the floor must have no reload side effect", reloads)
	}
}

func TestPolicyObserveRouteDisabledWithoutCallback(t *testing.T) {
	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, err := http.Get(ts.URL + "/v1/fak/policy")
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusNotFound {
		t.Fatalf("disabled policy observe status = %d, want 404", r.StatusCode)
	}
}

func TestPolicyObserveRouteIsGetOnly(t *testing.T) {
	srv := newTestServer(t)
	srv.observePolicy = func(context.Context) (PolicyObservation, error) {
		return PolicyObservation{Source: "floor.json"}, nil
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, err := http.Post(ts.URL+"/v1/fak/policy", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusMethodNotAllowed {
		t.Fatalf("POST policy observe status = %d, want 405", r.StatusCode)
	}
}

func TestPolicyObserveRouteReportsObserverFailure(t *testing.T) {
	srv := newTestServer(t)
	srv.observePolicy = func(context.Context) (PolicyObservation, error) {
		return PolicyObservation{}, errors.New("policy not loaded")
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	r, err := http.Get(ts.URL + "/v1/fak/policy")
	if err != nil {
		t.Fatal(err)
	}
	defer r.Body.Close()
	if r.StatusCode != http.StatusBadRequest {
		t.Fatalf("failed policy observe status = %d, want 400", r.StatusCode)
	}
}

func TestPolicyObserveReloadCountIsGatewayOwned(t *testing.T) {
	srv := newTestServer(t)
	srv.observePolicy = func(context.Context) (PolicyObservation, error) {
		return PolicyObservation{Source: "floor.json", EffectiveDigest: "policy-sha256:abc123", ReloadCount: 99}, nil
	}
	srv.reloadPolicy = func(context.Context) (PolicyReloadResponse, error) {
		return PolicyReloadResponse{Reloaded: true, Source: "floor.json", EffectiveDigest: "policy-sha256:abc123"}, nil
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	observe := func() PolicyObservation {
		t.Helper()
		r, err := http.Get(ts.URL + "/v1/fak/policy")
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		var resp PolicyObservation
		if err := json.NewDecoder(r.Body).Decode(&resp); err != nil {
			t.Fatalf("decode response: %v", err)
		}
		return resp
	}

	if got := observe(); got.ReloadCount != 0 {
		t.Fatalf("initial reload_count = %d, want 0 (gateway-owned, host's 99 ignored)", got.ReloadCount)
	}

	for i := 0; i < 2; i++ {
		r, err := http.Post(ts.URL+"/v1/fak/policy/reload", "application/json", strings.NewReader(`{}`))
		if err != nil {
			t.Fatal(err)
		}
		r.Body.Close()
		if r.StatusCode != http.StatusOK {
			t.Fatalf("reload %d status = %d, want 200", i, r.StatusCode)
		}
	}

	got := observe()
	if got.ReloadCount != 2 {
		t.Fatalf("reload_count after 2 reloads = %d, want 2", got.ReloadCount)
	}
	if got.EffectiveDigest != "policy-sha256:abc123" {
		t.Fatalf("effective_digest = %q, want it stable across identical reloads", got.EffectiveDigest)
	}
}

func TestPolicyObserveTracksDigestChange(t *testing.T) {
	srv := newTestServer(t)
	digest := "policy-sha256:before"
	srv.observePolicy = func(context.Context) (PolicyObservation, error) {
		return PolicyObservation{Source: "floor.json", EffectiveDigest: digest}, nil
	}
	srv.reloadPolicy = func(context.Context) (PolicyReloadResponse, error) {
		digest = "policy-sha256:after" // the overlay is re-applied: the effective floor moved
		return PolicyReloadResponse{Reloaded: true, Source: "floor.json", EffectiveDigest: digest}, nil
	}
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	observeDigest := func() string {
		t.Helper()
		r, err := http.Get(ts.URL + "/v1/fak/policy")
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		var resp PolicyObservation
		if err := json.NewDecoder(r.Body).Decode(&resp); err != nil {
			t.Fatalf("decode response: %v", err)
		}
		return resp.EffectiveDigest
	}

	if got := observeDigest(); got != "policy-sha256:before" {
		t.Fatalf("pre-reload digest = %q, want policy-sha256:before", got)
	}

	r, err := http.Post(ts.URL+"/v1/fak/policy/reload", "application/json", strings.NewReader(`{}`))
	if err != nil {
		t.Fatal(err)
	}
	var reloadResp PolicyReloadResponse
	if err := json.NewDecoder(r.Body).Decode(&reloadResp); err != nil {
		t.Fatalf("decode reload response: %v", err)
	}
	r.Body.Close()

	got := observeDigest()
	if got != "policy-sha256:after" {
		t.Fatalf("post-reload digest = %q, want policy-sha256:after", got)
	}
	if reloadResp.EffectiveDigest != got {
		t.Fatalf("reload digest %q != observed digest %q — POST and GET must be comparable", reloadResp.EffectiveDigest, got)
	}
}
