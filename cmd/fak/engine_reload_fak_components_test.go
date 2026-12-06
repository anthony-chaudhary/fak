package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

type fakeFakComponentReloader struct {
	gen            int
	lastOp         string
	lastSym        string
	lastSrc        string
	lastRollbackOp string
	reloads        int64
	rollbacks      int64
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
		Symbol     string `json:"symbol"`
		SourcePath string `json:"source_path"`
	}
	if err := json.Unmarshal(payload, &p); err != nil {
		return gateway.ComponentReloadResult{}, err
	}
	f.gen++
	f.reloads++
	f.lastOp = p.Op
	f.lastSym = p.Symbol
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
	return f.RollbackOp(context.Background(), "", generation)
}

func (f *fakeFakComponentReloader) RollbackOp(_ context.Context, op string, generation int) (gateway.ComponentReloadResult, error) {
	f.rollbacks++
	f.gen = generation
	f.lastRollbackOp = op
	if op == "" {
		op = "rmsnorm"
	}
	return gateway.ComponentReloadResult{
		ComponentID: f.ID(),
		Plane:       f.Plane(),
		Generation:  f.gen,
		RolledBack:  true,
		Source:      op + ":builtin",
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

func TestEngineWatchAndRollbackOpFakComponentsAPI(t *testing.T) {
	srv, err := gateway.New(gateway.Config{EngineID: "mock", ExposeProfile: "headless"})
	if err != nil {
		t.Fatalf("gateway.New: %v", err)
	}
	reloader := &fakeFakComponentReloader{}
	srv.RegisterComponentReloader(reloader)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	srcPath := filepath.Join(t.TempDir(), "k.cu")
	if err := os.WriteFile(srcPath, []byte("__global__ void k_v1() {}\n"), 0o600); err != nil {
		t.Fatalf("write initial kernel: %v", err)
	}

	var out, errBuf bytes.Buffer
	done := make(chan int, 1)
	go func() {
		done <- runEngineWatch(&out, &errBuf, []string{
			"--url", ts.URL,
			"--component", "cuda-kernel",
			"--source", srcPath,
			"--op", "swiglu",
			"--symbol", "k_swiglu_v2",
			"--config", "lane=fast",
			"--interval", "25ms",
			"--max-events", "1",
			"--json",
		})
	}()

	time.Sleep(80 * time.Millisecond)
	if err := os.WriteFile(srcPath, []byte("__global__ void k_v2() {}\n"), 0o600); err != nil {
		t.Fatalf("update kernel: %v", err)
	}

	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("runEngineWatch code=%d stderr=%s stdout=%s", code, errBuf.String(), out.String())
		}
	case <-time.After(15 * time.Second):
		t.Fatal("runEngineWatch timed out")
	}

	if reloader.lastOp != "swiglu" || reloader.lastSym != "k_swiglu_v2" || reloader.lastSrc != srcPath || reloader.gen != 1 {
		t.Fatalf("unexpected watch reloader state: %+v", reloader)
	}

	out.Reset()
	errBuf.Reset()
	if code := runEngineRollback(&out, &errBuf, []string{
		"--url", ts.URL,
		"--component", "cuda-kernel",
		"--op", "swiglu",
		"--generation", "0",
	}); code != 0 {
		t.Fatalf("runEngineRollback --op code=%d stderr=%s stdout=%s", code, errBuf.String(), out.String())
	}
	if reloader.rollbacks != 1 || reloader.lastRollbackOp != "swiglu" || reloader.gen != 0 {
		t.Fatalf("unexpected rollback --op state: %+v", reloader)
	}
}
