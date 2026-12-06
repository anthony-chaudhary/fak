package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

type fakeFakComponentReloader struct {
	gen       int
	lastOp    string
	lastSrc   string
	reloads   int64
	rollbacks int64
}

func (f *fakeFakComponentReloader) ID() string    { return "cuda-kernel" }
func (f *fakeFakComponentReloader) Plane() string { return "hardware" }
func (f *fakeFakComponentReloader) Status() gateway.ComponentReloadStatus {
	return gateway.ComponentReloadStatus{
		ComponentID: f.ID(),
		Plane:       f.Plane(),
		Configured:  true,
		Generation:  f.gen,
		Reloads:     f.reloads,
		Rollbacks:   f.rollbacks,
		Source:      "rmsnorm:gen=0",
	}
}

func (f *fakeFakComponentReloader) Reload(_ context.Context, payload json.RawMessage) (gateway.ComponentReloadResult, error) {
	var p struct {
		Op         string `json:"op"`
		SourcePath string `json:"source_path"`
	}
	if err := json.Unmarshal(payload, &p); err != nil {
		return gateway.ComponentReloadResult{}, err
	}
	f.gen++
	f.reloads++
	f.lastOp = p.Op
	f.lastSrc = p.SourcePath
	return gateway.ComponentReloadResult{
		ComponentID: f.ID(),
		Plane:       f.Plane(),
		Generation:  f.gen,
		Reloaded:    true,
		Source:      p.Op + ":k_" + p.Op,
		Digest:      "sha256:test",
	}, nil
}

func (f *fakeFakComponentReloader) Rollback(_ context.Context, generation int) (gateway.ComponentReloadResult, error) {
	f.rollbacks++
	f.gen = generation
	return gateway.ComponentReloadResult{
		ComponentID: f.ID(),
		Plane:       f.Plane(),
		Generation:  f.gen,
		RolledBack:  true,
		Source:      "rmsnorm:builtin",
	}, nil
}

func TestEngineCLIFallsBackToFakComponentsAPI(t *testing.T) {
	srv, err := gateway.New(gateway.Config{EngineID: "mock", ExposeProfile: "headless"})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	reloader := &fakeFakComponentReloader{}
	srv.RegisterComponentReloader(reloader)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var out, errBuf bytes.Buffer
	if code := runEngineComponents(&out, &errBuf, []string{"--url", ts.URL}); code != 0 {
		t.Fatalf("runEngineComponents code=%d stderr=%s", code, errBuf.String())
	}
	if !strings.Contains(out.String(), "cuda-kernel") {
		t.Fatalf("expected cuda-kernel in components output: %s", out.String())
	}

	out.Reset()
	errBuf.Reset()
	if code := runEngineReload(&out, &errBuf, []string{
		"--url", ts.URL,
		"--component", "cuda-kernel",
		"--config", "op=rmsnorm",
		"--source", "/tmp/k.cu",
	}); code != 0 {
		t.Fatalf("runEngineReload code=%d stderr=%s stdout=%s", code, errBuf.String(), out.String())
	}
	if reloader.lastOp != "rmsnorm" || reloader.lastSrc != "/tmp/k.cu" || reloader.gen != 1 {
		t.Fatalf("unexpected reloader state: %+v", reloader)
	}

	out.Reset()
	errBuf.Reset()
	if code := runEngineRollback(&out, &errBuf, []string{
		"--url", ts.URL,
		"--component", "cuda-kernel",
		"--generation", "0",
	}); code != 0 {
		t.Fatalf("runEngineRollback code=%d stderr=%s stdout=%s", code, errBuf.String(), out.String())
	}
	if reloader.rollbacks != 1 || reloader.gen != 0 {
		t.Fatalf("unexpected rollback state: %+v", reloader)
	}
}
