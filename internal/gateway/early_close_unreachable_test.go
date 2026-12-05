package gateway

import (
	"bytes"
	"context"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func startAcceptThenClose(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			c.Close()
		}
	}()
	return ln.Addr().String()
}

func startAcceptThenSilent(t *testing.T, ctx context.Context) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ln.Close() })
	go func() {
		<-ctx.Done()
		ln.Close()
	}()
	go func() {
		for {
			c, err := ln.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) {
				<-ctx.Done()
				c.Close()
			}(c)
		}
	}()
	return ln.Addr().String()
}

func newAcceptThenCloseGateway(t *testing.T, addr string) *httptest.Server {
	t.Helper()
	abi.ResetForTest()
	abi.RegisterRegionBackend(inlineBackend{})
	abi.RegisterEngine("test", echoEngine{})
	registerTestAdjudicator(t, 0, toolAdj{})
	srv, err := New(Config{EngineID: "test", Model: "x:model", BaseURL: "http://" + addr + "/compat", Provider: "openai-compatible", VDSO: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(srv.Close)
	ts := httptest.NewServer(NewAnthropicMessagesAdapter(srv).Handler())
	t.Cleanup(ts.Close)
	return ts
}

func TestMessagesAcceptThenCloseFailsFastAsUpstreamUnreachable(t *testing.T) {
	ts := newAcceptThenCloseGateway(t, startAcceptThenClose(t))
	for _, stream := range []string{"true", "false"} {
		t.Run("stream="+stream, func(t *testing.T) {
			body := []byte(`{"model":"claude-client","max_tokens":64,"stream":` + stream + `,"messages":[{"role":"user","content":"hi"}]}`)
			start := time.Now()
			resp, err := http.Post(ts.URL+"/v1/messages", "application/json", bytes.NewReader(body))
			if err != nil {
				t.Fatal(err)
			}
			defer resp.Body.Close()
			raw, _ := io.ReadAll(resp.Body)
			if elapsed := time.Since(start); elapsed > 3*time.Second {
				t.Fatalf("accept-then-close upstream took %s, want under 3s: %s", elapsed, raw)
			}
			if stream == "false" {
				if resp.StatusCode != http.StatusBadGateway {
					t.Fatalf("status = %d, want 502: %s", resp.StatusCode, raw)
				}
				if !bytes.Contains(raw, []byte("upstream_unreachable")) {
					t.Fatalf("body lacks upstream_unreachable code: %s", raw)
				}
				return
			}
			if !bytes.Contains(raw, []byte("event: error")) {
				t.Fatalf("streaming accept-then-close lacked an in-band error frame: %s", raw)
			}
		})
	}
}

func TestMessagesAcceptThenSilentStaysPending(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	ts := newAcceptThenCloseGateway(t, startAcceptThenSilent(t, ctx))

	done := make(chan struct{})
	go func() {
		defer close(done)
		body := []byte(`{"model":"claude-client","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}`)
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, ts.URL+"/v1/messages", bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		if resp, err := http.DefaultClient.Do(req); err == nil {
			resp.Body.Close()
		}
	}()
	select {
	case <-done:
		t.Fatal("accepted-but-silent upstream answered before 10s; it must stay pending")
	case <-time.After(10 * time.Second):
	}
}
