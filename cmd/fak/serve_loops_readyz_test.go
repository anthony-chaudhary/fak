package main

import (
	"context"
	"net"
	"net/http"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/gateway"
)

// fak-test:runtime fast est=2s lane=default
// fak-test:justify serveLoopsHTTP must run the gateway lifecycle so /readyz turns 200; a bare http.Server left startup_ready false forever
func TestServeLoopsHTTPReadyzTurnsReady(t *testing.T) {
	srv, err := gateway.New(gateway.Config{EngineID: "mock", ExposeProfile: "headless"})
	if err != nil {
		t.Fatal(err)
	}
	rt := &serveRuntime{srv: srv}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error, 1)
	go func() { done <- rt.serveLoopsHTTP(ctx, "", ln) }()
	defer func() {
		cancel()
		select {
		case <-done:
		case <-time.After(10 * time.Second):
			t.Error("serveLoopsHTTP did not return after context cancel")
		}
	}()

	client := &http.Client{Timeout: 2 * time.Second}
	deadline := time.Now().Add(5 * time.Second)
	var last int
	for time.Now().Before(deadline) {
		resp, err := client.Get("http://" + ln.Addr().String() + "/readyz")
		if err == nil {
			last = resp.StatusCode
			_ = resp.Body.Close()
			if last == http.StatusOK {
				return
			}
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("/readyz through serveLoopsHTTP = %d after 5s, want 200 (gateway MarkReady never ran)", last)
}
