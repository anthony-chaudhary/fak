package main

import (
	"context"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

const (
	defaultPreScanMaxWorkers     = 4
	defaultPreScanHeaderCapBytes = 16 << 20
	defaultPreScanWindowBytes    = 64 << 10
	defaultBackgroundWarmWorkers = 2
)

type serveModelPreScanResult struct {
	Path           string
	Format         string
	FileCount      int
	HeaderBytes    int64
	TotalSizeBytes int64
	WarmReadBytes  int64
}

type serveStartupOverlapSpec struct {
	ModelPath         string
	MaxPreScanWorkers int
	Profile           *fakmodel.StartupProfile
	ComputeFn         func(context.Context) error
	PreScanFn         func(context.Context, string) (serveModelPreScanResult, error)
}

type serveStartupOverlapResult struct {
	PreScan      serveModelPreScanResult
	ComputeDur   time.Duration
	PreScanDur   time.Duration
	WallDur      time.Duration
	OverlapSaved time.Duration
	PreScanRan   bool
	ComputeErr   error
	PreScanErr   error
}

func (r serveStartupOverlapResult) Err() error {
	if r.ComputeErr != nil {
		return r.ComputeErr
	}
	return r.PreScanErr
}

func runServeStartupOverlap(ctx context.Context, spec serveStartupOverlapSpec) serveStartupOverlapResult {
	if ctx == nil {
		ctx = context.Background()
	}
	var out serveStartupOverlapResult
	wallStart := time.Now()
	modelPath := strings.TrimSpace(spec.ModelPath)

	if modelPath == "" {
		span := spec.Profile.StartPhase(fakmodel.StartupPhaseCUDACtxInit)
		tCompute := time.Now()
		if spec.ComputeFn != nil {
			out.ComputeErr = spec.ComputeFn(ctx)
		}
		out.ComputeDur = time.Since(tCompute)
		span.End(0)
		out.WallDur = time.Since(wallStart)
		return out
	}

	preScanFn := spec.PreScanFn
	if preScanFn == nil {
		workers := spec.MaxPreScanWorkers
		if workers <= 0 {
			workers = defaultPreScanMaxWorkers
		}
		preScanFn = func(scanCtx context.Context, p string) (serveModelPreScanResult, error) {
			return prescanServeModelPath(scanCtx, p, workers)
		}
	}

	out.PreScanRan = true
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		span := spec.Profile.StartPhase(fakmodel.StartupPhaseManifestPreScan)
		tScan := time.Now()
		res, err := preScanFn(ctx, modelPath)
		out.PreScanDur = time.Since(tScan)
		out.PreScan = res
		out.PreScanErr = err
		span.End(res.WarmReadBytes)
	}()

	ctxSpan := spec.Profile.StartPhase(fakmodel.StartupPhaseCUDACtxInit)
	tCompute := time.Now()
	if spec.ComputeFn != nil {
		out.ComputeErr = spec.ComputeFn(ctx)
	}
	out.ComputeDur = time.Since(tCompute)
	ctxSpan.End(0)

	wg.Wait()
	out.WallDur = time.Since(wallStart)
	phaseSum := out.ComputeDur + out.PreScanDur
	if phaseSum > out.WallDur {
		out.OverlapSaved = phaseSum - out.WallDur
	}
	spec.Profile.RecordOverlap(out.WallDur, phaseSum)
	return out
}

func prescanServeModelPath(ctx context.Context, modelPath string, maxWorkers int) (serveModelPreScanResult, error) {
	path := strings.TrimSpace(modelPath)
	if path == "" {
		return serveModelPreScanResult{}, nil
	}
	if err := ctx.Err(); err != nil {
		return serveModelPreScanResult{}, err
	}
	st, err := os.Stat(path)
	if err != nil {
		if os.IsNotExist(err) {
			return serveModelPreScanResult{}, nil
		}
		return serveModelPreScanResult{}, err
	}
	if !st.IsDir() {
		return prescanServeModelFile(ctx, path, st.Size())
	}
	return prescanServeModelDir(ctx, path, maxWorkers)
}

func prescanServeModelFile(ctx context.Context, path string, size int64) (serveModelPreScanResult, error) {
	if err := ctx.Err(); err != nil {
		return serveModelPreScanResult{}, err
	}
	f, err := os.Open(path)
	if err != nil {
		return serveModelPreScanResult{}, err
	}
	defer f.Close()

	res := serveModelPreScanResult{
		Path:           path,
		FileCount:      1,
		TotalSizeBytes: size,
	}
	lower := strings.ToLower(path)
	switch {
	case strings.HasSuffix(lower, ".safetensors"):
		res.Format = "safetensors"
		hdrBytes, readBytes, err := readSafetensorsHeaderPrefix(f, size)
		if err != nil {
			return res, err
		}
		res.HeaderBytes = hdrBytes
		res.WarmReadBytes = readBytes
		return res, nil
	case strings.HasSuffix(lower, ".gguf"):
		res.Format = "gguf"
		readBytes, err := readWarmPrefix(f, size, defaultPreScanWindowBytes)
		if err != nil {
			return res, err
		}
		res.HeaderBytes = readBytes
		res.WarmReadBytes = readBytes
		return res, nil
	default:
		res.Format = "file"
		readBytes, err := readWarmPrefix(f, size, defaultPreScanWindowBytes)
		if err != nil {
			return res, err
		}
		res.HeaderBytes = readBytes
		res.WarmReadBytes = readBytes
		return res, nil
	}
}

func prescanServeModelDir(ctx context.Context, dir string, maxWorkers int) (serveModelPreScanResult, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return serveModelPreScanResult{}, err
	}
	var targets []string
	hasSafetensors := false
	hasManifest := false
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		lower := strings.ToLower(name)
		switch {
		case strings.HasSuffix(lower, ".safetensors"):
			hasSafetensors = true
			targets = append(targets, filepath.Join(dir, name))
		case lower == "config.json" || lower == "manifest.json" || lower == "model.safetensors.index.json":
			if lower == "manifest.json" {
				hasManifest = true
			}
			targets = append(targets, filepath.Join(dir, name))
		case strings.HasSuffix(lower, ".gguf"):
			targets = append(targets, filepath.Join(dir, name))
		}
	}
	sort.Strings(targets)

	res := serveModelPreScanResult{
		Path:   dir,
		Format: "dir",
	}
	if hasSafetensors {
		res.Format = "safetensors_dir"
	} else if hasManifest {
		res.Format = "native_dir"
	}
	if len(targets) == 0 {
		return res, nil
	}

	if maxWorkers <= 0 {
		maxWorkers = defaultPreScanMaxWorkers
	}
	if n := runtime.NumCPU(); n > 0 && n < maxWorkers {
		maxWorkers = n
	}
	if len(targets) < maxWorkers {
		maxWorkers = len(targets)
	}
	if maxWorkers < 1 {
		maxWorkers = 1
	}

	type itemResult struct {
		sub serveModelPreScanResult
		err error
	}
	results := make([]itemResult, len(targets))
	jobs := make(chan int, len(targets))
	for i := range targets {
		jobs <- i
	}
	close(jobs)

	var wg sync.WaitGroup
	wg.Add(maxWorkers)
	for w := 0; w < maxWorkers; w++ {
		go func() {
			defer wg.Done()
			for idx := range jobs {
				if err := ctx.Err(); err != nil {
					results[idx].err = err
					continue
				}
				p := targets[idx]
				info, statErr := os.Stat(p)
				if statErr != nil {
					results[idx].err = statErr
					continue
				}
				sub, fileErr := prescanServeModelFile(ctx, p, info.Size())
				results[idx] = itemResult{sub: sub, err: fileErr}
			}
		}()
	}
	wg.Wait()

	var firstErr error
	for _, r := range results {
		res.FileCount += r.sub.FileCount
		res.HeaderBytes += r.sub.HeaderBytes
		res.TotalSizeBytes += r.sub.TotalSizeBytes
		res.WarmReadBytes += r.sub.WarmReadBytes
		if firstErr == nil && r.err != nil {
			firstErr = r.err
		}
	}
	return res, firstErr
}

func readSafetensorsHeaderPrefix(f *os.File, size int64) (int64, int64, error) {
	if size < 8 {
		return 0, 0, nil
	}
	var lenBuf [8]byte
	if _, err := f.ReadAt(lenBuf[:], 0); err != nil {
		return 0, 0, err
	}
	hdrLen := binary.LittleEndian.Uint64(lenBuf[:])
	if hdrLen == 0 || int64(hdrLen) > size-8 {
		return 0, 8, nil
	}
	toRead := int64(hdrLen)
	if toRead > defaultPreScanHeaderCapBytes {
		toRead = defaultPreScanHeaderCapBytes
	}
	buf := make([]byte, toRead)
	n, err := f.ReadAt(buf, 8)
	if err != nil && !errors.Is(err, io.EOF) {
		return int64(hdrLen), int64(8 + n), err
	}
	return int64(hdrLen), int64(8 + n), nil
}

func readWarmPrefix(f *os.File, size, maxBytes int64) (int64, error) {
	if size <= 0 || maxBytes <= 0 {
		return 0, nil
	}
	toRead := size
	if toRead > maxBytes {
		toRead = maxBytes
	}
	buf := make([]byte, toRead)
	n, err := f.ReadAt(buf, 0)
	if err != nil && !errors.Is(err, io.EOF) {
		return int64(n), err
	}
	return int64(n), nil
}

type serveBackgroundWarmup struct {
	ctx       context.Context
	cancel    context.CancelFunc
	sem       chan struct{}
	wg        sync.WaitGroup
	profile   *fakmodel.StartupProfile
	mu        sync.Mutex
	errs      []error
	pending   atomic.Int64
	completed atomic.Int64
	failed    atomic.Int64
	closed    atomic.Bool
}

func newServeBackgroundWarmup(parent context.Context, maxWorkers int, prof *fakmodel.StartupProfile) *serveBackgroundWarmup {
	if parent == nil {
		parent = context.Background()
	}
	if maxWorkers <= 0 {
		maxWorkers = defaultBackgroundWarmWorkers
	}
	ctx, cancel := context.WithCancel(parent)
	return &serveBackgroundWarmup{
		ctx:     ctx,
		cancel:  cancel,
		sem:     make(chan struct{}, maxWorkers),
		profile: prof,
	}
}

func (b *serveBackgroundWarmup) Submit(phaseName string, bytes int64, fn func(context.Context) error) bool {
	if b == nil || fn == nil || b.closed.Load() {
		return false
	}
	if phaseName == "" {
		phaseName = fakmodel.StartupPhaseRepackDeferred
	}
	b.pending.Add(1)
	b.wg.Add(1)
	go func() {
		defer b.wg.Done()
		defer b.pending.Add(-1)
		select {
		case b.sem <- struct{}{}:
		case <-b.ctx.Done():
			b.failed.Add(1)
			b.mu.Lock()
			b.errs = append(b.errs, b.ctx.Err())
			b.mu.Unlock()
			return
		}
		defer func() { <-b.sem }()

		span := b.profile.StartDeferredPhase(phaseName)
		err := fn(b.ctx)
		span.End(bytes)
		if err != nil {
			b.failed.Add(1)
			b.mu.Lock()
			b.errs = append(b.errs, err)
			b.mu.Unlock()
			return
		}
		b.completed.Add(1)
	}()
	return true
}

func (b *serveBackgroundWarmup) Wait(ctx context.Context) error {
	if b == nil {
		return nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	done := make(chan struct{})
	go func() {
		b.wg.Wait()
		close(done)
	}()
	select {
	case <-done:
		b.mu.Lock()
		defer b.mu.Unlock()
		return errors.Join(b.errs...)
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (b *serveBackgroundWarmup) Close() {
	if b == nil {
		return
	}
	b.closed.Store(true)
	b.cancel()
	b.wg.Wait()
}

func (b *serveBackgroundWarmup) Pending() int64 {
	if b == nil {
		return 0
	}
	return b.pending.Load()
}

func (b *serveBackgroundWarmup) Completed() int64 {
	if b == nil {
		return 0
	}
	return b.completed.Load()
}

func (b *serveBackgroundWarmup) Failed() int64 {
	if b == nil {
		return 0
	}
	return b.failed.Load()
}
