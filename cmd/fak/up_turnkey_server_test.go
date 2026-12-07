package main

import (
	"context"
	"errors"
	"net"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/macfit"
)

type failingAcceptListener struct {
	addr net.Addr
	err  error
}

func (l *failingAcceptListener) Accept() (net.Conn, error) {
	return nil, l.err
}

func (l *failingAcceptListener) Close() error {
	return nil
}

func (l *failingAcceptListener) Addr() net.Addr {
	return l.addr
}

func TestTurnkeyServerShutdownTimeoutReleasesResidency(t *testing.T) {
	if defaultTurnkeyReadHeaderTimeout <= 0 {
		t.Fatalf("defaultTurnkeyReadHeaderTimeout = %v, want > 0", defaultTurnkeyReadHeaderTimeout)
	}
	if defaultTurnkeyShutdownTimeout <= 0 {
		t.Fatalf("defaultTurnkeyShutdownTimeout = %v, want > 0", defaultTurnkeyShutdownTimeout)
	}

	t.Run("shutdown_timeout_releases_residency", func(t *testing.T) {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("listen: %v", err)
		}
		entered := make(chan struct{})
		unblock := make(chan struct{})
		exited := make(chan struct{})
		var released atomic.Int32

		srv := &http.Server{
			ReadHeaderTimeout: defaultTurnkeyReadHeaderTimeout,
			Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				defer close(exited)
				close(entered)
				<-unblock
				w.WriteHeader(http.StatusOK)
			}),
		}
		ts := &turnkeyServer{
			listener:         ln,
			boundAddr:        ln.Addr().String(),
			httpServer:       srv,
			residencyRelease: func() { released.Add(1) },
			done:             make(chan struct{}),
		}

		serveDone := make(chan struct{})
		go func() {
			defer close(serveDone)
			_ = srv.Serve(ln)
		}()

		client := &http.Client{Transport: &http.Transport{}}
		defer client.CloseIdleConnections()
		reqDone := make(chan struct{})
		go func() {
			defer close(reqDone)
			resp, reqErr := client.Get("http://" + ln.Addr().String() + "/blocked")
			if reqErr == nil && resp != nil {
				_ = resp.Body.Close()
			}
		}()

		select {
		case <-entered:
		case <-time.After(2 * time.Second):
			close(unblock)
			t.Fatal("timed out waiting for blocked handler entry")
		}

		shutdownCtx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
		defer cancel()
		shutdownErr := ts.Shutdown(shutdownCtx)
		close(unblock)

		if !errors.Is(shutdownErr, context.DeadlineExceeded) {
			t.Fatalf("Shutdown error = %v, want context.DeadlineExceeded", shutdownErr)
		}
		if got := released.Load(); got != 1 {
			t.Fatalf("residencyRelease calls = %d, want 1", got)
		}

		select {
		case <-exited:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for handler exit")
		}
		select {
		case <-reqDone:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for client request exit")
		}
		select {
		case <-serveDone:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for Serve exit")
		}
	})

	t.Run("serve_error_closes_done_and_sets_read_header_timeout", func(t *testing.T) {
		origListen := upTurnkeyListen
		t.Cleanup(func() {
			upTurnkeyListen = origListen
		})
		upTurnkeyListen = func(network, address string) (net.Listener, error) {
			return &failingAcceptListener{
				addr: &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 0},
				err:  errors.New("synthetic accept failure"),
			}, nil
		}

		ts, err := startTurnkeyServerWithTopology(context.Background(), macfit.TurnkeyProfile{}, upGPUTopology{}, "127.0.0.1:0", true)
		if err != nil {
			t.Fatalf("startTurnkeyServerWithTopology: %v", err)
		}
		if ts.httpServer.ReadHeaderTimeout != defaultTurnkeyReadHeaderTimeout {
			t.Fatalf("ReadHeaderTimeout = %v, want %v", ts.httpServer.ReadHeaderTimeout, defaultTurnkeyReadHeaderTimeout)
		}

		select {
		case <-ts.done:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for ts.done to close after Serve error")
		}

		ts.mu.Lock()
		stopping := ts.stopping
		ts.mu.Unlock()
		if !stopping {
			t.Fatal("expected ts.stopping == true after Serve error triggered stop")
		}
	})
}
