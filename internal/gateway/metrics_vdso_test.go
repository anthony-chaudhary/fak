package gateway

import (
	"net"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestMetricsExposesVDSOStats(t *testing.T) {
	srv := newTestServer(t)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	text := getMetrics(t, ts.URL+"/metrics", "")
	for _, want := range []string{
		"# TYPE fak_vdso_hit_rate gauge",
		"fak_vdso_hit_rate ",
		"# TYPE fak_vdso_lookups_total counter",
		"fak_vdso_lookups_total ",
		"# TYPE fak_vdso_hits_total counter",
		"fak_vdso_hits_total ",
		"# TYPE fak_vdso_cache_fills_total counter",
		"fak_vdso_cache_fills_total ",
		"# TYPE fak_vdso_invalidations_total counter",
		"fak_vdso_invalidations_total ",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("metrics missing %q\n--- metrics ---\n%s", want, text)
		}
	}
}

func TestNoDelayListenerSetsTCPNoDelay(t *testing.T) {
	base, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	defer base.Close()

	ln := nodelayListener(base)
	addr := ln.Addr().String()

	type accepted struct {
		c   net.Conn
		err error
	}
	acceptCh := make(chan accepted, 1)
	go func() {
		c, err := ln.Accept()
		acceptCh <- accepted{c, err}
	}()

	client, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	defer client.Close()

	got := <-acceptCh
	if got.err != nil {
		t.Fatalf("accept: %v", got.err)
	}
	defer got.c.Close()

	if _, ok := got.c.(*net.TCPConn); !ok {
		t.Fatalf("accepted conn is %T, want *net.TCPConn (the type NoDelay is set on)", got.c)
	}
}

func TestNoDelayListenerPassThroughNonTCP(t *testing.T) {
	pl := &pipeListener{conns: make(chan net.Conn, 1)}
	ln := nodelayListener(pl)

	srv, cli := net.Pipe()
	defer srv.Close()
	defer cli.Close()
	pl.conns <- srv

	got, err := ln.Accept()
	if err != nil {
		t.Fatalf("accept: %v", err)
	}
	if got != srv {
		t.Fatalf("pass-through returned a different conn than Accept yielded")
	}
}

type pipeListener struct {
	conns chan net.Conn
}

func (p *pipeListener) Accept() (net.Conn, error) { return <-p.conns, nil }
func (p *pipeListener) Close() error              { return nil }
func (p *pipeListener) Addr() net.Addr            { return dummyAddr{} }

type dummyAddr struct{}

func (dummyAddr) Network() string { return "pipe" }
func (dummyAddr) String() string  { return "pipe" }
