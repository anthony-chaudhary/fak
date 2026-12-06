package enginekit

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestRunnerWatchComponentAutoReloadsAndHandlesParity(t *testing.T) {
	dir := t.TempDir()
	kernelPath := filepath.Join(dir, "kernel.go")

	writeWatchKernel := func(tau float64, prefix string) {
		t.Helper()
		src := fmt.Sprintf(`package main

import (
	"encoding/json"
	"os"
)

type req struct {
	Prompt    string `+"`json:\"prompt\"`"+`
	MaxTokens int    `+"`json:\"max_tokens\"`"+`
}

type resp struct {
	Text        string  `+"`json:\"text\"`"+`
	Tokens      int     `+"`json:\"tokens\"`"+`
	TauMsPerTok float64 `+"`json:\"tau_ms_per_tok\"`"+`
	TTFTMs      float64 `+"`json:\"ttft_ms\"`"+`
	KVPressure  float64 `+"`json:\"kv_pressure\"`"+`
}

func main() {
	var r req
	_ = json.NewDecoder(os.Stdin).Decode(&r)
	_ = json.NewEncoder(os.Stdout).Encode(resp{
		Text:        %q + r.Prompt,
		Tokens:      r.MaxTokens,
		TauMsPerTok: %v,
		TTFTMs:      15.0,
		KVPressure:  0.1,
	})
}
`, prefix, tau)
		if err := os.WriteFile(kernelPath, []byte(src), 0o644); err != nil {
			t.Fatalf("write kernel: %v", err)
		}
	}

	writeWatchKernel(10.0, "ok:")

	eng, err := New("watch-engine", "0.1.0").
		WithHardware(HardwareTarget{Backend: "cpu", Device: "host"}).
		WithModel(ModelTarget{ID: "tiny-test"}).
		WithComponent(Component{
			ID:         "decode-kernel",
			Plane:      PlaneHardware,
			Provenance: Provenance{Source: "test", Version: "v1"},
		}).
		Build()
	if err != nil {
		t.Fatalf("build engine: %v", err)
	}

	r := NewRunner(eng, Hooks{})
	r.RegisterLoader(PlaneHardware, NewSourceKernelReloader(SourceKernelOptions{CacheDir: filepath.Join(dir, "cache")}))

	if _, err := r.HotReload(context.Background(), HotReloadRequest{
		ComponentID: "decode-kernel",
		Plane:       PlaneHardware,
		SourcePath:  kernelPath,
	}); err != nil {
		t.Fatalf("seed reload: %v", err)
	}

	type event struct {
		receipt HotReloadReceipt
		err     error
	}
	events := make(chan event, 8)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	done := make(chan error, 1)
	go func() {
		done <- r.WatchComponent(ctx, WatchConfig{
			ComponentID:          "decode-kernel",
			Plane:                PlaneHardware,
			SourcePath:           kernelPath,
			PollInterval:         25 * time.Millisecond,
			RequireParity:        true,
			RollbackOnRegression: true,
			OnEvent: func(rec HotReloadReceipt, err error) {
				events <- event{receipt: rec, err: err}
			},
		})
	}()

	time.Sleep(80 * time.Millisecond)
	writeWatchKernel(4.0, "ok:")

	var ev1 event
	select {
	case ev1 = <-events:
	case <-time.After(15 * time.Second):
		t.Fatal("timed out waiting for watch reload event")
	}
	if ev1.err != nil || ev1.receipt.Status != HotReloadApplied || ev1.receipt.Delta.SpeedupX <= 1.5 {
		t.Fatalf("unexpected watch reload event 1: %+v err=%v", ev1.receipt, ev1.err)
	}

	writeWatchKernel(3.0, "bad:")
	var ev2 event
	select {
	case ev2 = <-events:
	case <-time.After(15 * time.Second):
		t.Fatal("timed out waiting for watch parity rejection event")
	}
	if ev2.err != nil || ev2.receipt.Status != HotReloadRejected || ev2.receipt.Parity.Passed {
		t.Fatalf("expected parity rejection on event 2, got %+v err=%v", ev2.receipt, ev2.err)
	}

	select {
	case extra := <-events:
		t.Fatalf("unexpected spin-loop reload event: %+v", extra.receipt)
	case <-time.After(120 * time.Millisecond):
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("watch returned error on cancel: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("watch did not stop on context cancel")
	}
}

func TestWatchStatCacheSkipsUnchangedFile(t *testing.T) {
	dir := t.TempDir()
	filePath := filepath.Join(dir, "kernel.go")
	if err := os.WriteFile(filePath, []byte("package main\n"), 0o644); err != nil {
		t.Fatalf("write: %v", err)
	}

	h1, stat1, has1, err := hashSourcePathStat(filePath, fileStatSignature{}, false)
	if err != nil || h1 == "" || !has1 {
		t.Fatalf("initial stat hash failed: h=%q has=%v err=%v", h1, has1, err)
	}

	h2, stat2, has2, err := hashSourcePathStat(filePath, stat1, has1)
	if err != nil || h2 != "" || !has2 {
		t.Fatalf("expected stat cache hit (empty hash), got h=%q has=%v err=%v", h2, has2, err)
	}

	if err := os.WriteFile(filePath, []byte("package main\nfunc x() {}\n"), 0o644); err != nil {
		t.Fatalf("rewrite: %v", err)
	}
	h3, _, has3, err := hashSourcePathStat(filePath, stat2, has2)
	if err != nil || h3 == "" || h3 == h1 || !has3 {
		t.Fatalf("expected new hash after modification, got h3=%q h1=%q has=%v err=%v", h3, h1, has3, err)
	}
}
