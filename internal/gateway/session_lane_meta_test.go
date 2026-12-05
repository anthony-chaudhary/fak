package gateway

import (
	"context"
	"strings"
	"testing"
)

// fak-test:runtime fast est=10ms lane=default
func TestNewWiresSessionLaneIntoCallMeta(t *testing.T) {
	srv, err := New(Config{SessionLane: "  test  "})
	if err != nil {
		t.Fatalf("New(Config{SessionLane}): %v", err)
	}
	t.Cleanup(srv.Close)
	if srv.sessionLane != "test" {
		t.Fatalf("New must trim the configured session lane, got %q", srv.sessionLane)
	}
	tc, err := srv.buildCall(context.Background(), "get_doc", `{"id":"x"}`, true, "", "trace-lane")
	if err != nil {
		t.Fatalf("buildCall: %v", err)
	}
	if tc.Meta["lane"] != "test" {
		t.Fatalf("session lane not threaded into call meta: %q", tc.Meta["lane"])
	}
	w, err := srv.buildCall(context.Background(), "write_file", `{"path":"x_test.go","content":"package x"}`, false, "", "trace-lane")
	if err != nil {
		t.Fatalf("buildCall(write): %v", err)
	}
	if w.Meta["lane"] != "test" {
		t.Fatalf("session lane missing on write-shaped call meta: %q", w.Meta["lane"])
	}
}

// fak-test:runtime fast est=10ms lane=default
func TestBuildCallNoSessionLaneKeepsMetaUnset(t *testing.T) {
	srv, err := New(Config{})
	if err != nil {
		t.Fatalf("New(Config{}): %v", err)
	}
	t.Cleanup(srv.Close)
	if srv.sessionLane != "" {
		t.Fatalf("unset SessionLane must default to an unset session lane, got %q", srv.sessionLane)
	}
	tc, err := srv.buildCall(context.Background(), "get_doc", `{"id":"x"}`, true, "", "trace-nolane")
	if err != nil {
		t.Fatalf("buildCall: %v", err)
	}
	if _, ok := tc.Meta["lane"]; ok {
		t.Fatalf("empty SessionLane must not inject a lane meta key (historical behavior)")
	}
}

func TestSessionLaneConfigFieldShape(t *testing.T) {
	cfg := Config{SessionLane: "  test  "}
	if got := strings.TrimSpace(cfg.SessionLane); got != "test" {
		t.Fatalf("unexpected trim result: %q", got)
	}
}
