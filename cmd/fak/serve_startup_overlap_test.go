package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

func TestServeStartupOverlapRunsConcurrentlyAndSavesWallTime(t *testing.T) {
	prof := fakmodel.NewStartupProfile()
	computeStarted := make(chan struct{})
	prescanStarted := make(chan struct{})

	res := runServeStartupOverlap(context.Background(), serveStartupOverlapSpec{
		ModelPath: "synthetic-model",
		Profile:   prof,
		ComputeFn: func(context.Context) error {
			close(computeStarted)
			<-prescanStarted
			time.Sleep(25 * time.Millisecond)
			return nil
		},
		PreScanFn: func(context.Context, string) (serveModelPreScanResult, error) {
			close(prescanStarted)
			<-computeStarted
			time.Sleep(25 * time.Millisecond)
			return serveModelPreScanResult{
				Path:          "synthetic-model",
				Format:        "safetensors_dir",
				FileCount:     2,
				WarmReadBytes: 8192,
			}, nil
		},
	})
	if res.Err() != nil {
		t.Fatalf("unexpected error: %v", res.Err())
	}
	if !res.PreScanRan {
		t.Fatalf("expected PreScanRan=true")
	}
	if res.OverlapSaved <= 0 {
		t.Fatalf("expected positive OverlapSaved, got %v (compute=%v prescan=%v wall=%v)", res.OverlapSaved, res.ComputeDur, res.PreScanDur, res.WallDur)
	}
	prof.Finish()
	snap := prof.Snapshot()
	if snap.OverlapSavedMS <= 0 {
		t.Fatalf("expected OverlapSavedMS > 0 in profile snapshot, got %+v", snap)
	}
	foundPreScan := false
	for _, ph := range snap.Phases {
		if ph.Name == fakmodel.StartupPhaseManifestPreScan && ph.Bytes == 8192 && ph.Calls == 1 {
			foundPreScan = true
		}
	}
	if !foundPreScan {
		t.Fatalf("expected manifest_prescan phase with 8192 bytes, got %+v", snap.Phases)
	}
}

func TestServeStartupOverlapEmptyModelPathCleanFallback(t *testing.T) {
	prof := fakmodel.NewStartupProfile()
	called := false
	res := runServeStartupOverlap(context.Background(), serveStartupOverlapSpec{
		ModelPath: "",
		Profile:   prof,
		ComputeFn: func(context.Context) error {
			called = true
			return nil
		},
		PreScanFn: func(context.Context, string) (serveModelPreScanResult, error) {
			t.Fatalf("PreScanFn must not run when ModelPath is empty")
			return serveModelPreScanResult{}, nil
		},
	})
	if !called {
		t.Fatalf("expected ComputeFn to run")
	}
	if res.PreScanRan {
		t.Fatalf("expected PreScanRan=false")
	}
	if res.Err() != nil {
		t.Fatalf("unexpected err: %v", res.Err())
	}
}

func TestServeStartupOverlapDeterministicErrorPropagation(t *testing.T) {
	errCompute := errors.New("cuda init failed")
	errPreScan := errors.New("corrupt header")
	var prescanDone atomic.Bool

	res := runServeStartupOverlap(context.Background(), serveStartupOverlapSpec{
		ModelPath: "bad-model",
		ComputeFn: func(context.Context) error {
			return errCompute
		},
		PreScanFn: func(context.Context, string) (serveModelPreScanResult, error) {
			time.Sleep(10 * time.Millisecond)
			prescanDone.Store(true)
			return serveModelPreScanResult{}, errPreScan
		},
	})
	if !prescanDone.Load() {
		t.Fatalf("barrier returned before prescan goroutine completed")
	}
	if !errors.Is(res.Err(), errCompute) {
		t.Fatalf("Err() = %v, want %v", res.Err(), errCompute)
	}
	if !errors.Is(res.PreScanErr, errPreScan) {
		t.Fatalf("PreScanErr = %v, want %v", res.PreScanErr, errPreScan)
	}

	res2 := runServeStartupOverlap(context.Background(), serveStartupOverlapSpec{
		ModelPath: "bad-model",
		ComputeFn: func(context.Context) error { return nil },
		PreScanFn: func(context.Context, string) (serveModelPreScanResult, error) {
			return serveModelPreScanResult{}, errPreScan
		},
	})
	if !errors.Is(res2.Err(), errPreScan) {
		t.Fatalf("Err() = %v, want %v", res2.Err(), errPreScan)
	}
}

func TestServeStartupOverlapPreScanRealFiles(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(`{"model_type":"llama"}`), 0o600); err != nil {
		t.Fatal(err)
	}
	makeShard := func(name string) {
		hdr := []byte(`{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}`)
		var buf bytes.Buffer
		var lenBuf [8]byte
		binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdr)))
		buf.Write(lenBuf[:])
		buf.Write(hdr)
		buf.Write(make([]byte, 16))
		if err := os.WriteFile(filepath.Join(dir, name), buf.Bytes(), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	makeShard("model-00001-of-00002.safetensors")
	makeShard("model-00002-of-00002.safetensors")

	res, err := prescanServeModelPath(context.Background(), dir, 2)
	if err != nil {
		t.Fatalf("prescan dir: %v", err)
	}
	if res.Format != "safetensors_dir" || res.FileCount != 3 || res.WarmReadBytes == 0 {
		t.Fatalf("unexpected dir prescan result: %+v", res)
	}

	ggufPath := filepath.Join(t.TempDir(), "tiny.gguf")
	if err := os.WriteFile(ggufPath, append([]byte("GGUF"), make([]byte, 128)...), 0o600); err != nil {
		t.Fatal(err)
	}
	ggufRes, err := prescanServeModelPath(context.Background(), ggufPath, 2)
	if err != nil {
		t.Fatalf("prescan gguf: %v", err)
	}
	if ggufRes.Format != "gguf" || ggufRes.FileCount != 1 || ggufRes.WarmReadBytes != 132 {
		t.Fatalf("unexpected gguf prescan result: %+v", ggufRes)
	}

	missingRes, err := prescanServeModelPath(context.Background(), filepath.Join(dir, "nonexistent.gguf"), 2)
	if err != nil || missingRes.FileCount != 0 {
		t.Fatalf("expected clean fallback for missing path, got res=%+v err=%v", missingRes, err)
	}
}

func TestServeStartupOverlapBackgroundWarmupBoundedConcurrency(t *testing.T) {
	prof := fakmodel.NewStartupProfile()
	coord := newServeBackgroundWarmup(context.Background(), 2, prof)
	defer coord.Close()

	var inflight atomic.Int64
	var maxInflight atomic.Int64
	for i := 0; i < 6; i++ {
		ok := coord.Submit(fakmodel.StartupPhaseRepackDeferred, 4096, func(context.Context) error {
			cur := inflight.Add(1)
			for {
				prev := maxInflight.Load()
				if cur <= prev || maxInflight.CompareAndSwap(prev, cur) {
					break
				}
			}
			time.Sleep(10 * time.Millisecond)
			inflight.Add(-1)
			return nil
		})
		if !ok {
			t.Fatalf("Submit(%d) returned false", i)
		}
	}
	if err := coord.Wait(context.Background()); err != nil {
		t.Fatalf("Wait: %v", err)
	}
	if maxInflight.Load() > 2 {
		t.Fatalf("max concurrent workers = %d, want <= 2", maxInflight.Load())
	}
	if coord.Completed() != 6 || coord.Failed() != 0 || coord.Pending() != 0 {
		t.Fatalf("unexpected counters: completed=%d failed=%d pending=%d", coord.Completed(), coord.Failed(), coord.Pending())
	}
	prof.Finish()
	snap := prof.Snapshot()
	if snap.DeferredMS <= 0 {
		t.Fatalf("expected positive DeferredMS, got %+v", snap)
	}
}

func TestServeCUDAGraphAsyncWarmupAndRaceFreeDecodeGate(t *testing.T) {
	prof := fakmodel.NewStartupProfile()
	w := newServeCUDAGraphWarmup(true, prof)
	defer w.Close()

	releaseCapture := make(chan struct{})
	captureStarted := make(chan struct{})
	var captureFinished atomic.Bool

	started := w.StartAsync(context.Background(), func(context.Context) error {
		close(captureStarted)
		<-releaseCapture
		captureFinished.Store(true)
		return nil
	})
	if !started {
		t.Fatalf("expected StartAsync to return true")
	}
	<-captureStarted
	if w.State() != cudaGraphStateWarming {
		t.Fatalf("state = %v, want warming", w.State())
	}

	useGraph, _ := w.WaitOrRunUncaptured(context.Background(), 0)
	if useGraph {
		t.Fatalf("expected non-blocking WaitOrRunUncaptured(0) to return false while warming")
	}

	var wg sync.WaitGroup
	var raced atomic.Bool
	var readyCount atomic.Int32
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			release, captured := w.AcquireDecodeGate(context.Background())
			defer release()
			if !captureFinished.Load() {
				raced.Store(true)
			}
			if captured {
				readyCount.Add(1)
			}
		}()
	}

	time.Sleep(10 * time.Millisecond)
	close(releaseCapture)
	wg.Wait()

	if raced.Load() {
		t.Fatalf("decode gate admitted a request before capture finished")
	}
	if readyCount.Load() != 4 {
		t.Fatalf("readyCount = %d, want 4", readyCount.Load())
	}
	if w.State() != cudaGraphStateReady {
		t.Fatalf("state = %v, want ready", w.State())
	}

	prof.Finish()
	snap := prof.Snapshot()
	foundDeferred := false
	for _, ph := range snap.Phases {
		if ph.Name == fakmodel.StartupPhaseGraphCaptureDeferred && ph.Deferred && ph.Calls == 1 {
			foundDeferred = true
		}
	}
	if !foundDeferred {
		t.Fatalf("expected graph_capture_deferred phase in profile, got %+v", snap.Phases)
	}

	wf := newServeCUDAGraphWarmup(true, nil)
	defer wf.Close()
	wf.StartAsync(context.Background(), func(context.Context) error {
		return errors.New("capture failed")
	})
	if err := wf.Wait(context.Background()); err == nil {
		t.Fatalf("expected capture error")
	}
	if wf.State() != cudaGraphStateFailed {
		t.Fatalf("state = %v, want failed", wf.State())
	}
	rel, captured := wf.AcquireDecodeGate(context.Background())
	rel()
	if captured {
		t.Fatalf("expected captured=false after failure")
	}
}

func TestServeStartupWaterfallJSONIncludesOverlapAndDeferred(t *testing.T) {
	prof := fakmodel.NewStartupProfile()
	prof.RecordPhase(fakmodel.StartupPhaseCUDACtxInit, 40*time.Millisecond, 0)
	prof.RecordPhase(fakmodel.StartupPhaseManifestPreScan, 35*time.Millisecond, 4096)
	prof.RecordOverlap(45*time.Millisecond, 75*time.Millisecond)
	prof.RecordDeferredPhase(fakmodel.StartupPhaseGraphCaptureDeferred, 90*time.Millisecond, 0)

	var buf bytes.Buffer
	emitServeStartupWaterfall(prof, &buf)

	var decoded fakmodel.StartupSummary
	if err := json.Unmarshal(buf.Bytes(), &decoded); err != nil {
		t.Fatalf("unmarshal waterfall JSON: %v", err)
	}
	if decoded.OverlapSavedMS <= 0 || decoded.DeferredMS <= 0 || decoded.CriticalPathMS <= 0 {
		t.Fatalf("expected overlap/deferred/critical_path fields in JSON, got %+v", decoded)
	}
}
