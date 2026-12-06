package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"

	"github.com/anthony-chaudhary/fak/examples/engines/native-cuda-16gb/engine"
	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func main() {
	selfcheck := flag.Bool("selfcheck", false, "run one deterministic offline turn and emit semantic events")
	serve := flag.Bool("serve", false, "start an OpenAI-compatible HTTP server")
	addr := flag.String("addr", "127.0.0.1:8080", "HTTP listen address for --serve")
	watch := flag.Bool("watch", false, "watch engine/kernel.go and hot-reload on change in --serve mode")
	watchInterval := flag.Duration("watch-interval", 500*time.Millisecond, "poll interval for --watch")
	jsonOut := flag.Bool("json", false, "emit JSON output")
	flag.Parse()

	ctx := context.Background()
	spec, err := engine.BuildSpec()
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	hooks, closeFn, err := engine.NewHooks(ctx)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	defer func() {
		if closeFn != nil {
			_ = closeFn()
		}
	}()

	runner := enginekit.NewRunner(spec, hooks)
	reloader := enginekit.NewSourceKernelReloader(enginekit.SourceKernelOptions{})
	runner.RegisterLoader(enginekit.PlaneHardware, reloader)
	runner.RegisterLoader(enginekit.PlaneDecoding, reloader)

	switch {
	case *selfcheck:
		if *jsonOut {
			report, err := runner.Selfcheck(ctx, io.Discard)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			if err := json.NewEncoder(os.Stdout).Encode(report); err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			return
		}
		if _, err := runner.Selfcheck(ctx, os.Stdout); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	case *serve:
		srv := &http.Server{
			Addr:              *addr,
			Handler:           enginekit.NewHTTPHandler(runner),
			ReadHeaderTimeout: 10 * time.Second,
		}
		serveCtx, stop := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
		defer stop()
		if *watch {
			go func() {
				err := runner.WatchComponent(serveCtx, enginekit.WatchConfig{
					ComponentID:          "cuda-decode-kernel",
					Plane:                enginekit.PlaneDecoding,
					SourcePath:           filepath.Join("engine", "kernel.go"),
					PollInterval:         *watchInterval,
					RequireParity:        true,
					RollbackOnRegression: true,
					OnEvent: func(rec enginekit.HotReloadReceipt, reloadErr error) {
						if reloadErr != nil {
							fmt.Fprintf(os.Stderr, "watch reload error: %v\n", reloadErr)
							return
						}
						fmt.Fprintf(os.Stderr, "watch reload %s gen=%d speedup=%.2fx\n", rec.Status, rec.Generation, rec.Delta.SpeedupX)
					},
				})
				if err != nil {
					fmt.Fprintf(os.Stderr, "watch stopped: %v\n", err)
				}
			}()
		}
		go func() {
			<-serveCtx.Done()
			shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			defer cancel()
			_ = srv.Shutdown(shutdownCtx)
		}()
		fmt.Fprintf(os.Stderr, "listening on http://%s\n", *addr)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	default:
		fmt.Fprintln(os.Stderr, "use --selfcheck [--json] or --serve [--addr 127.0.0.1:8080]")
		os.Exit(2)
	}
}
