// serve_pprof.go — opt-in Go pprof endpoint for `fak serve`, enabled by
// FAK_SERVE_PPROF=<host:port>. It runs on its own http.Server so profiling never
// shares the gateway mux, and it refuses any non-loopback address.
package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/pprof"
	"runtime"
	"strings"
	"time"
)

// servePprofRefusal returns the refusal text when addr is not a loopback host:port,
// or "" when it is admissible. A DNS name other than "localhost" is refused because
// its resolved interface is not knowable here.
func servePprofRefusal(addr string) string {
	host, _, err := net.SplitHostPort(strings.TrimSpace(addr))
	if err != nil {
		return fmt.Sprintf("fak serve: FAK_SERVE_PPROF=%q is not host:port; pprof not started", addr)
	}
	host = strings.Trim(host, "[]")
	if strings.EqualFold(host, "localhost") {
		return ""
	}
	if ip := net.ParseIP(host); ip != nil && ip.IsLoopback() {
		return ""
	}
	return fmt.Sprintf("fak serve: FAK_SERVE_PPROF=%q is not a loopback address (127.0.0.1, ::1, localhost); pprof not started", addr)
}

// startServePprof reads FAK_SERVE_PPROF through getenv and, when set to a loopback
// address, starts the pprof server. It returns a shutdown func that is always non-nil.
// FAK_SERVE_PPROF_BLOCK=1 also enables block and mutex profiling.
func startServePprof(getenv func(string) string, stderr io.Writer) func() {
	noop := func() {}
	addr := strings.TrimSpace(getenv("FAK_SERVE_PPROF"))
	if addr == "" {
		return noop
	}
	if refusal := servePprofRefusal(addr); refusal != "" {
		fmt.Fprintln(stderr, refusal)
		return noop
	}
	if getenv("FAK_SERVE_PPROF_BLOCK") == "1" {
		runtime.SetBlockProfileRate(1)
		runtime.SetMutexProfileFraction(5)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/debug/pprof/", pprof.Index)
	mux.HandleFunc("/debug/pprof/cmdline", pprof.Cmdline)
	mux.HandleFunc("/debug/pprof/profile", pprof.Profile)
	mux.HandleFunc("/debug/pprof/symbol", pprof.Symbol)
	mux.HandleFunc("/debug/pprof/trace", pprof.Trace)
	srv := &http.Server{Addr: addr, Handler: mux, ReadHeaderTimeout: 30 * time.Second}
	go func() {
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			log.Printf("fak serve: pprof server error: %v", err)
		}
	}()
	fmt.Fprintf(stderr, "fak serve: pprof listening on %s (loopback only)\n", addr)
	return func() {
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(ctx)
	}
}
