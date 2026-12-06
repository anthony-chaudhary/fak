package ggufload

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

const (
	defaultGGUFParallelChunkSize int64 = 32 << 20
	minGGUFParallelChunkSize     int64 = 4096
)

type ParallelGGUFConfig struct {
	Concurrency int
	ChunkSize   int64
	UseDirectIO bool
	Fadvise     bool
}

func DefaultParallelGGUFConfig() ParallelGGUFConfig {
	conc := runtime.GOMAXPROCS(0)
	if conc < 4 {
		conc = 4
	}
	if conc > 16 {
		conc = 16
	}
	return ParallelGGUFConfig{
		Concurrency: conc,
		ChunkSize:   defaultGGUFParallelChunkSize,
		UseDirectIO: false,
		Fadvise:     true,
	}
}

func EnvParallelGGUFConfig() ParallelGGUFConfig {
	cfg := DefaultParallelGGUFConfig()
	if v := strings.ToLower(strings.TrimSpace(os.Getenv("FAK_GGUF_DIRECT_IO"))); v != "" {
		switch v {
		case "1", "true", "yes", "on":
			cfg.UseDirectIO = true
		case "0", "false", "no", "off":
			cfg.UseDirectIO = false
		}
	}
	if v := strings.TrimSpace(os.Getenv("FAK_GGUF_LOAD_WORKERS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 1 {
			cfg.Concurrency = n
		}
	}
	if v := strings.TrimSpace(os.Getenv("FAK_GGUF_CHUNK_MB")); v != "" {
		if mb, err := strconv.ParseInt(v, 10, 64); err == nil && mb > 0 {
			cfg.ChunkSize = mb << 20
		}
	}
	return cfg.normalized()
}

func (c ParallelGGUFConfig) normalized() ParallelGGUFConfig {
	def := DefaultParallelGGUFConfig()
	if c.Concurrency <= 0 {
		c.Concurrency = def.Concurrency
	}
	if c.ChunkSize <= 0 {
		c.ChunkSize = def.ChunkSize
	}
	if c.ChunkSize < minGGUFParallelChunkSize {
		c.ChunkSize = minGGUFParallelChunkSize
	}
	c.ChunkSize = (c.ChunkSize + directIOBlockAlign - 1) &^ (directIOBlockAlign - 1)
	return c
}

func AllocAlignedBuffer(size, align int) []byte {
	if size <= 0 {
		return nil
	}
	if align <= 1 {
		return make([]byte, size)
	}
	buf := make([]byte, size+align-1)
	addr := uintptr(unsafe.Pointer(&buf[0]))
	rem := int(addr % uintptr(align))
	off := 0
	if rem != 0 {
		off = align - rem
	}
	return buf[off : off+size : off+size]
}

type GGUFRange struct {
	Offset int64
	Dst    []byte
}

type GGUFTensorSpan struct {
	Index      int
	Info       TensorInfo
	FileOffset int64
	ByteLen    int64
}

type GGUFStreamChunk struct {
	Tensor     TensorInfo
	TensorIdx  int
	Offset     int64
	TotalBytes int64
	Data       []byte
}

type GGUFChunkCallback func(chunk GGUFStreamChunk) error

type PinnedChunkAllocator interface {
	Acquire(n int) (buf []byte, release func(), err error)
}

type pinnedRingChunkAllocator struct {
	ring *compute.PinnedSlotRing
}

func NewPinnedRingChunkAllocator(ring *compute.PinnedSlotRing) PinnedChunkAllocator {
	if ring == nil {
		return nil
	}
	return &pinnedRingChunkAllocator{ring: ring}
}

func (a *pinnedRingChunkAllocator) Acquire(n int) ([]byte, func(), error) {
	slot, gen, buf, err := a.ring.Acquire(n)
	if err != nil {
		return nil, nil, err
	}
	var once sync.Once
	release := func() {
		once.Do(func() {
			if _, serr := a.ring.Submit(slot, gen); serr == nil {
				_ = a.ring.Complete(slot, gen)
				return
			}
			_ = a.ring.Release(slot, gen)
		})
	}
	return buf, release, nil
}

type ParallelGGUFReader struct {
	path        string
	f           *os.File
	fallback    *os.File
	fbMu        sync.Mutex
	direct      bool
	size        int64
	file        *File
	spans       []GGUFTensorSpan
	byName      map[string]int
	offsetOrder []int
	cfg         ParallelGGUFConfig
	bouncePool  sync.Pool
}

type directStreamReader struct {
	r      *ParallelGGUFReader
	off    int64
	bounce []byte
}

func (d *directStreamReader) Read(p []byte) (int, error) {
	if d.off >= d.r.size {
		return 0, io.EOF
	}
	rem := d.r.size - d.off
	n := int64(len(p))
	if n > rem {
		n = rem
	}
	if n == 0 {
		return 0, nil
	}
	if err := d.r.readChunk(d.off, p[:n], &d.bounce); err != nil {
		return 0, err
	}
	d.off += n
	return int(n), nil
}

func OpenParallelGGUFReader(path string, cfg ParallelGGUFConfig) (*ParallelGGUFReader, error) {
	cfg = cfg.normalized()
	var (
		f      *os.File
		size   int64
		direct bool
		err    error
	)
	if cfg.UseDirectIO {
		f, size, direct, err = openDirectIO(path)
	} else {
		f, err = os.Open(path)
		if err == nil {
			var st os.FileInfo
			st, err = f.Stat()
			if err == nil {
				size = st.Size()
			} else {
				_ = f.Close()
			}
		}
	}
	if err != nil {
		return nil, err
	}

	r := &ParallelGGUFReader{
		path:   path,
		f:      f,
		direct: direct,
		size:   size,
		cfg:    cfg,
	}
	if err := r.parseHeaderAndIndex(); err != nil {
		_ = r.Close()
		return nil, err
	}
	if cfg.Fadvise && !r.direct && r.size > r.file.TensorDataOffset {
		_ = fadviseWillNeed(r.f, r.file.TensorDataOffset, r.size-r.file.TensorDataOffset)
	}
	return r, nil
}

func (r *ParallelGGUFReader) parseHeaderAndIndex() error {
	sr := &directStreamReader{r: r}
	gg, err := ReadSize(sr, r.size)
	if err != nil {
		return err
	}
	r.file = gg
	r.spans = make([]GGUFTensorSpan, len(gg.Tensors))
	r.byName = make(map[string]int, len(gg.Tensors))
	r.offsetOrder = make([]int, len(gg.Tensors))
	for i, t := range gg.Tensors {
		var blen int64
		if n, perr := tensorPayloadBytes(t); perr == nil && n <= uint64(^uint64(0)>>1) {
			blen = int64(n)
		}
		r.spans[i] = GGUFTensorSpan{
			Index:      i,
			Info:       t,
			FileOffset: t.FileOffset,
			ByteLen:    blen,
		}
		r.byName[t.Name] = i
		r.offsetOrder[i] = i
	}
	sort.Slice(r.offsetOrder, func(i, j int) bool {
		a := r.spans[r.offsetOrder[i]]
		b := r.spans[r.offsetOrder[j]]
		if a.FileOffset != b.FileOffset {
			return a.FileOffset < b.FileOffset
		}
		return a.Index < b.Index
	})
	return nil
}

func (r *ParallelGGUFReader) Close() error {
	var err1, err2 error
	if r.f != nil {
		err1 = r.f.Close()
		r.f = nil
	}
	r.fbMu.Lock()
	if r.fallback != nil {
		err2 = r.fallback.Close()
		r.fallback = nil
	}
	r.fbMu.Unlock()
	if err1 != nil {
		return err1
	}
	return err2
}

func (r *ParallelGGUFReader) Path() string            { return r.path }
func (r *ParallelGGUFReader) File() *File             { return r.file }
func (r *ParallelGGUFReader) FileSize() int64         { return r.size }
func (r *ParallelGGUFReader) TensorDataOffset() int64 { return r.file.TensorDataOffset }
func (r *ParallelGGUFReader) DirectIO() bool          { return r.direct }
func (r *ParallelGGUFReader) Config() ParallelGGUFConfig {
	return r.cfg
}

func (r *ParallelGGUFReader) TensorSpan(name string) (GGUFTensorSpan, bool) {
	idx, ok := r.byName[name]
	if !ok {
		return GGUFTensorSpan{}, false
	}
	return r.spans[idx], true
}

func (r *ParallelGGUFReader) OffsetSortedSpans() []GGUFTensorSpan {
	out := make([]GGUFTensorSpan, len(r.offsetOrder))
	for i, idx := range r.offsetOrder {
		out[i] = r.spans[idx]
	}
	return out
}

func (r *ParallelGGUFReader) bufferedFile() (*os.File, error) {
	if !r.direct {
		return r.f, nil
	}
	r.fbMu.Lock()
	defer r.fbMu.Unlock()
	if r.fallback != nil {
		return r.fallback, nil
	}
	fb, err := os.Open(r.path)
	if err != nil {
		return nil, err
	}
	r.fallback = fb
	return fb, nil
}

func (r *ParallelGGUFReader) ReadAt(p []byte, off int64) (int, error) {
	if off < 0 {
		return 0, fmt.Errorf("gguf: ReadAt negative offset %d", off)
	}
	if len(p) == 0 {
		return 0, nil
	}
	if off >= r.size {
		return 0, io.EOF
	}
	want := len(p)
	eof := false
	if int64(want) > r.size-off {
		want = int(r.size - off)
		eof = true
	}
	if int64(want) > r.cfg.ChunkSize && r.cfg.Concurrency > 1 {
		if err := r.ReadRangeInto(off, int64(want), p[:want]); err != nil {
			return 0, err
		}
	} else {
		var bounce []byte
		if pooled, ok := r.bouncePool.Get().(*[]byte); ok && pooled != nil {
			bounce = *pooled
		}
		err := r.readChunk(off, p[:want], &bounce)
		if cap(bounce) > 0 {
			b := bounce
			r.bouncePool.Put(&b)
		}
		if err != nil {
			return 0, err
		}
	}
	if eof {
		return want, io.EOF
	}
	return want, nil
}

func (r *ParallelGGUFReader) ReadTensorInto(name string, dst []byte) (TensorInfo, error) {
	sp, ok := r.TensorSpan(name)
	if !ok {
		return TensorInfo{}, fmt.Errorf("gguf: missing tensor %s", name)
	}
	if sp.ByteLen <= 0 {
		n, err := tensorPayloadBytes(sp.Info)
		if err != nil {
			return sp.Info, err
		}
		sp.ByteLen = int64(n)
	}
	if err := r.ReadRangeInto(sp.FileOffset, sp.ByteLen, dst); err != nil {
		return sp.Info, err
	}
	return sp.Info, nil
}

func (r *ParallelGGUFReader) ReadTensorsInto(names []string, dsts [][]byte) error {
	if len(names) != len(dsts) {
		return fmt.Errorf("gguf: ReadTensorsInto names (%d) != dsts (%d)", len(names), len(dsts))
	}
	ranges := make([]GGUFRange, 0, len(names))
	for i, name := range names {
		sp, ok := r.TensorSpan(name)
		if !ok {
			return fmt.Errorf("gguf: missing tensor %s", name)
		}
		if sp.ByteLen <= 0 {
			n, err := tensorPayloadBytes(sp.Info)
			if err != nil {
				return err
			}
			sp.ByteLen = int64(n)
		}
		if int64(len(dsts[i])) < sp.ByteLen {
			return fmt.Errorf("gguf: destination buffer for %s too small: got %d, need %d", name, len(dsts[i]), sp.ByteLen)
		}
		ranges = append(ranges, GGUFRange{
			Offset: sp.FileOffset,
			Dst:    dsts[i][:sp.ByteLen],
		})
	}
	return r.ReadRangesInto(ranges)
}

func (r *ParallelGGUFReader) ReadRangeInto(offset, length int64, dst []byte) error {
	if offset < 0 || length < 0 || offset+length > r.size {
		return fmt.Errorf("gguf: range [%d, %d) out of bounds (size %d)", offset, offset+length, r.size)
	}
	if int64(len(dst)) < length {
		return fmt.Errorf("gguf: destination buffer too small: got %d, need %d", len(dst), length)
	}
	if length == 0 {
		return nil
	}
	chunkSize := r.cfg.ChunkSize
	numChunks := (length + chunkSize - 1) / chunkSize
	if numChunks == 1 || r.cfg.Concurrency <= 1 {
		var bounce []byte
		for off := int64(0); off < length; off += chunkSize {
			n := chunkSize
			if off+n > length {
				n = length - off
			}
			if err := r.readChunk(offset+off, dst[off:off+n], &bounce); err != nil {
				return err
			}
		}
		return nil
	}

	workers := r.cfg.Concurrency
	if int64(workers) > numChunks {
		workers = int(numChunks)
	}
	var (
		cursor   atomic.Int64
		firstErr error
		errOnce  sync.Once
		abort    = make(chan struct{})
		wg       sync.WaitGroup
	)
	fail := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			close(abort)
		})
	}

	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			var bounce []byte
			for {
				select {
				case <-abort:
					return
				default:
				}
				idx := cursor.Add(1) - 1
				if idx >= numChunks {
					return
				}
				relStart := idx * chunkSize
				relEnd := relStart + chunkSize
				if relEnd > length {
					relEnd = length
				}
				if err := r.readChunk(offset+relStart, dst[relStart:relEnd], &bounce); err != nil {
					fail(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	return firstErr
}

func (r *ParallelGGUFReader) ReadRangesInto(ranges []GGUFRange) error {
	if len(ranges) == 0 {
		return nil
	}
	sorted := append([]GGUFRange(nil), ranges...)
	sort.SliceStable(sorted, func(i, j int) bool {
		return sorted[i].Offset < sorted[j].Offset
	})
	chunkSize := r.cfg.ChunkSize
	var chunks []GGUFRange
	for _, rg := range sorted {
		if len(rg.Dst) == 0 {
			continue
		}
		if rg.Offset < 0 || rg.Offset+int64(len(rg.Dst)) > r.size {
			return fmt.Errorf("gguf: range [%d, %d) out of bounds (size %d)", rg.Offset, rg.Offset+int64(len(rg.Dst)), r.size)
		}
		if int64(len(rg.Dst)) <= chunkSize {
			chunks = append(chunks, rg)
			continue
		}
		for off := int64(0); off < int64(len(rg.Dst)); off += chunkSize {
			end := off + chunkSize
			if end > int64(len(rg.Dst)) {
				end = int64(len(rg.Dst))
			}
			chunks = append(chunks, GGUFRange{
				Offset: rg.Offset + off,
				Dst:    rg.Dst[off:end],
			})
		}
	}
	n := len(chunks)
	if n == 0 {
		return nil
	}
	workers := r.cfg.Concurrency
	if workers > n {
		workers = n
	}
	if workers <= 1 {
		var bounce []byte
		for _, ch := range chunks {
			if err := r.readChunk(ch.Offset, ch.Dst, &bounce); err != nil {
				return err
			}
		}
		return nil
	}

	var (
		cursor   atomic.Int64
		firstErr error
		errOnce  sync.Once
		abort    = make(chan struct{})
		wg       sync.WaitGroup
	)
	fail := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			close(abort)
		})
	}

	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			var bounce []byte
			for {
				select {
				case <-abort:
					return
				default:
				}
				idx := int(cursor.Add(1) - 1)
				if idx >= n {
					return
				}
				ch := chunks[idx]
				if err := r.readChunk(ch.Offset, ch.Dst, &bounce); err != nil {
					fail(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	return firstErr
}

type streamChunkJob struct {
	span       GGUFTensorSpan
	relOffset  int64
	chunkBytes int64
}

func (r *ParallelGGUFReader) StreamTensors(ctx context.Context, names []string, alloc PinnedChunkAllocator, onChunk GGUFChunkCallback) error {
	if onChunk == nil {
		return fmt.Errorf("gguf: StreamTensors requires non-nil callback")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	var spans []GGUFTensorSpan
	if len(names) == 0 {
		spans = r.OffsetSortedSpans()
	} else {
		spans = make([]GGUFTensorSpan, 0, len(names))
		for _, name := range names {
			sp, ok := r.TensorSpan(name)
			if !ok {
				return fmt.Errorf("gguf: missing tensor %s", name)
			}
			spans = append(spans, sp)
		}
		sort.SliceStable(spans, func(i, j int) bool {
			if spans[i].FileOffset != spans[j].FileOffset {
				return spans[i].FileOffset < spans[j].FileOffset
			}
			return spans[i].Index < spans[j].Index
		})
	}
	chunkSize := r.cfg.ChunkSize
	var jobs []streamChunkJob
	for _, sp := range spans {
		if sp.ByteLen <= 0 {
			n, err := tensorPayloadBytes(sp.Info)
			if err != nil {
				return err
			}
			sp.ByteLen = int64(n)
		}
		if sp.FileOffset < 0 || sp.FileOffset+sp.ByteLen > r.size {
			return fmt.Errorf("gguf: tensor %s range [%d, %d) out of bounds (size %d)", sp.Info.Name, sp.FileOffset, sp.FileOffset+sp.ByteLen, r.size)
		}
		for off := int64(0); off < sp.ByteLen; off += chunkSize {
			n := chunkSize
			if off+n > sp.ByteLen {
				n = sp.ByteLen - off
			}
			jobs = append(jobs, streamChunkJob{
				span:       sp,
				relOffset:  off,
				chunkBytes: n,
			})
		}
	}
	if len(jobs) == 0 {
		return ctx.Err()
	}
	runJob := func(job streamChunkJob, bounce *[]byte) error {
		var (
			buf     []byte
			release func()
		)
		if alloc != nil {
			var err error
			buf, release, err = alloc.Acquire(int(job.chunkBytes))
			if err != nil {
				if !errors.Is(err, compute.ErrPinnedRingBusy) {
					return err
				}
				buf = AllocAlignedBuffer(int(job.chunkBytes), directIOBlockAlign)
			}
		} else {
			buf = AllocAlignedBuffer(int(job.chunkBytes), directIOBlockAlign)
		}
		if release != nil {
			defer release()
		}
		if err := r.readChunk(job.span.FileOffset+job.relOffset, buf[:job.chunkBytes], bounce); err != nil {
			return err
		}
		return onChunk(GGUFStreamChunk{
			Tensor:     job.span.Info,
			TensorIdx:  job.span.Index,
			Offset:     job.relOffset,
			TotalBytes: job.span.ByteLen,
			Data:       buf[:job.chunkBytes],
		})
	}

	workers := r.cfg.Concurrency
	if workers > len(jobs) {
		workers = len(jobs)
	}
	if workers <= 1 {
		var bounce []byte
		for _, job := range jobs {
			if err := ctx.Err(); err != nil {
				return err
			}
			if err := runJob(job, &bounce); err != nil {
				return err
			}
		}
		return nil
	}

	var (
		cursor   atomic.Int64
		firstErr error
		errOnce  sync.Once
		abort    = make(chan struct{})
		wg       sync.WaitGroup
	)
	fail := func(err error) {
		errOnce.Do(func() {
			firstErr = err
			close(abort)
		})
	}

	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			var bounce []byte
			for {
				select {
				case <-abort:
					return
				case <-ctx.Done():
					fail(ctx.Err())
					return
				default:
				}
				idx := int(cursor.Add(1) - 1)
				if idx >= len(jobs) {
					return
				}
				if err := runJob(jobs[idx], &bounce); err != nil {
					fail(err)
					return
				}
			}
		}()
	}
	wg.Wait()
	return firstErr
}

func (r *ParallelGGUFReader) readChunk(offset int64, dst []byte, bounce *[]byte) error {
	if len(dst) == 0 {
		return nil
	}
	if !r.direct {
		return readAtFullGGUF(r.f, dst, offset)
	}
	if offset&(directIOBlockAlign-1) == 0 && len(dst)&(directIOBlockAlign-1) == 0 && isPtrAligned(dst, directIOBlockAlign) {
		if err := readAtFullGGUF(r.f, dst, offset); err == nil {
			return nil
		}
	}
	alignedStart := offset &^ (directIOBlockAlign - 1)
	alignedEnd := (offset + int64(len(dst)) + directIOBlockAlign - 1) &^ (directIOBlockAlign - 1)
	alignedLen := int(alignedEnd - alignedStart)
	if alignedEnd <= r.size {
		if cap(*bounce) < alignedLen {
			*bounce = AllocAlignedBuffer(alignedLen, directIOBlockAlign)
		}
		buf := (*bounce)[:alignedLen]
		if err := readAtFullGGUF(r.f, buf, alignedStart); err == nil {
			head := int(offset - alignedStart)
			copy(dst, buf[head:head+len(dst)])
			return nil
		}
	}
	fb, err := r.bufferedFile()
	if err != nil {
		return err
	}
	return readAtFullGGUF(fb, dst, offset)
}

func readAtFullGGUF(r io.ReaderAt, dst []byte, offset int64) error {
	done := 0
	for done < len(dst) {
		n, err := r.ReadAt(dst[done:], offset+int64(done))
		done += n
		if err != nil {
			if err == io.EOF && done == len(dst) {
				return nil
			}
			return fmt.Errorf("gguf: pread %d bytes at %d: %w", len(dst), offset, err)
		}
		if n == 0 {
			return fmt.Errorf("gguf: short pread at %d: got %d of %d bytes", offset, done, len(dst))
		}
	}
	return nil
}

func ggufTensorTypeToComputeDtype(t TensorType) compute.Dtype {
	switch t {
	case TensorF32:
		return compute.F32
	case TensorF16:
		return compute.F16
	case TensorBF16:
		return compute.BF16
	case TensorQ8_0:
		return compute.Q8_0
	case TensorQ2_K:
		return compute.Q2_K
	case TensorQ3_K:
		return compute.Q3_K
	case TensorQ4_K:
		return compute.Q4_K
	case TensorQ5_K:
		return compute.Q5_K
	case TensorQ6_K:
		return compute.Q6_K
	case TensorIQ2_XXS:
		return compute.IQ2_XXS
	case TensorIQ2_XS:
		return compute.IQ2_XS
	case TensorIQ3_XXS:
		return compute.IQ3_XXS
	case TensorIQ1_S:
		return compute.IQ1_S
	case TensorIQ4_NL:
		return compute.IQ4_NL
	case TensorIQ3_S:
		return compute.IQ3_S
	case TensorIQ2_S:
		return compute.IQ2_S
	case TensorIQ4_XS:
		return compute.IQ4_XS
	case TensorIQ1_M:
		return compute.IQ1_M
	default:
		return compute.F32
	}
}

func PlanGGUFBulkArena(spans []GGUFTensorSpan, align, maxSlabBytes int64) []model.BulkArenaSlabPlan {
	specs := make([]model.BulkWeightSpec, len(spans))
	for i, sp := range spans {
		shape, _ := modelShapeFromGGUFDims(sp.Info.Name, sp.Info.Dims)
		specs[i] = model.BulkWeightSpec{
			Key:     sp.Info.Name,
			ByteLen: sp.ByteLen,
			Shape:   shape,
			Dtype:   ggufTensorTypeToComputeDtype(sp.Info.Type),
			Layout:  compute.RowMajor,
		}
	}
	return model.PlanBulkWeightArena(specs, align, maxSlabBytes)
}

func StageGGUFBulkWeights(
	m *model.Model,
	be compute.Backend,
	reader *ParallelGGUFReader,
	names []string,
	stageFn func(info TensorInfo, raw []byte) compute.Tensor,
) ([]compute.Tensor, error) {
	if m == nil || be == nil || reader == nil {
		return nil, fmt.Errorf("gguf: StageGGUFBulkWeights requires non-nil model, backend, and reader")
	}
	if len(names) == 0 {
		return nil, nil
	}
	dsts := make([][]byte, len(names))
	spans := make([]GGUFTensorSpan, len(names))
	for i, name := range names {
		sp, ok := reader.TensorSpan(name)
		if !ok {
			return nil, fmt.Errorf("gguf: missing tensor %s", name)
		}
		if sp.ByteLen <= 0 {
			n, err := tensorPayloadBytes(sp.Info)
			if err != nil {
				return nil, err
			}
			sp.ByteLen = int64(n)
		}
		spans[i] = sp
		dsts[i] = AllocAlignedBuffer(int(sp.ByteLen), directIOBlockAlign)
	}
	if err := reader.ReadTensorsInto(names, dsts); err != nil {
		return nil, err
	}
	specs := make([]model.BulkWeightSpec, len(names))
	for i, sp := range spans {
		shape, err := modelShapeFromGGUFDims(sp.Info.Name, sp.Info.Dims)
		if err != nil {
			return nil, err
		}
		raw := dsts[i]
		info := sp.Info
		var stage func() compute.Tensor
		if stageFn != nil {
			stage = func() compute.Tensor { return stageFn(info, raw) }
		}
		specs[i] = model.BulkWeightSpec{
			Key:     info.Name,
			ByteLen: sp.ByteLen,
			Shape:   shape,
			Dtype:   ggufTensorTypeToComputeDtype(info.Type),
			Layout:  compute.RowMajor,
			Stage:   stage,
		}
	}
	return m.StageBulkWeights(be, specs)
}

func OpenWeightsParallel(path string, cfg ParallelGGUFConfig) (*WeightSource, error) {
	ws, err := openBackboneWeightsParallel(path, cfg)
	if err != nil {
		return nil, err
	}
	if err := attachDeepSeek41EngramCompanion(ws, path, false); err != nil {
		return nil, errors.Join(err, ws.Close())
	}
	return ws, nil
}

func openBackboneWeightsParallel(path string, cfg ParallelGGUFConfig) (*WeightSource, error) {
	pr, err := OpenParallelGGUFReader(path, cfg)
	if err != nil {
		return nil, err
	}
	gg := pr.File()
	splitCount, hasSplit := gg.Uint64("split.count")
	if !hasSplit || splitCount <= 1 {
		ws, err := NewWeightSource(gg, pr, pr.FileSize())
		if err != nil {
			_ = pr.Close()
			return nil, err
		}
		ws.closers = []io.Closer{pr}
		return ws, nil
	}
	if _, hasArch := gg.String("general.architecture"); !hasArch {
		_ = pr.Close()
		shard1, err := firstShardPath(path)
		if err != nil {
			return nil, fmt.Errorf("gguf: %s is a split shard but its name is not a shard path: %w", filepath.Base(path), err)
		}
		return openWeightsSplitParallel(shard1, int(splitCount), cfg)
	}
	return openWeightsSplitParallelFromFirst(path, int(splitCount), pr, cfg)
}

func openWeightsSplitParallel(shard1Path string, count int, cfg ParallelGGUFConfig) (*WeightSource, error) {
	pr, err := OpenParallelGGUFReader(shard1Path, cfg)
	if err != nil {
		return nil, err
	}
	if _, ok := pr.File().String("general.architecture"); !ok {
		_ = pr.Close()
		return nil, fmt.Errorf("gguf: %s expected to be the config-carrying shard 1, but general.architecture is absent", shard1Path)
	}
	return openWeightsSplitParallelFromFirst(shard1Path, count, pr, cfg)
}

func openWeightsSplitParallelFromFirst(shard1Path string, count int, shard1PR *ParallelGGUFReader, cfg ParallelGGUFConfig) (*WeightSource, error) {
	shard1GG := shard1PR.File()
	if declared, ok := shard1GG.Uint64("split.count"); !ok {
		_ = shard1PR.Close()
		return nil, fmt.Errorf("gguf: %s is a split shard but declares no split.count", shard1Path)
	} else if int(declared) != count {
		_ = shard1PR.Close()
		return nil, fmt.Errorf("gguf: %s declares split.count=%d, but its filename names a %d-shard set", shard1Path, declared, count)
	}
	if named, ok := shardPathCount(shard1Path); !ok || named != count {
		_ = shard1PR.Close()
		return nil, fmt.Errorf("gguf: %s names a %d-shard set in its filename, but the config shard declares split.count=%d", shard1Path, named, count)
	}
	paths, err := shardPaths(shard1Path, count)
	if err != nil {
		_ = shard1PR.Close()
		return nil, err
	}
	if len(paths) == 0 || paths[0] != shard1Path {
		_ = shard1PR.Close()
		return nil, fmt.Errorf("gguf: shard path derivation mismatch (%s vs %s)", paths[0], shard1Path)
	}

	tensors := make([]TensorInfo, 0, len(shard1GG.Tensors))
	readerFor := make([]io.ReaderAt, 0, len(shard1GG.Tensors))
	sizeFor := make([]int64, 0, len(shard1GG.Tensors))
	dataFor := make([][]byte, 0, len(shard1GG.Tensors))
	seen := make(map[string]bool, len(shard1GG.Tensors))
	for _, t := range shard1GG.Tensors {
		if seen[t.Name] {
			_ = shard1PR.Close()
			return nil, fmt.Errorf("gguf: duplicate tensor %s within shard 1", t.Name)
		}
		seen[t.Name] = true
		tensors = append(tensors, t)
		readerFor = append(readerFor, shard1PR)
		sizeFor = append(sizeFor, shard1PR.FileSize())
		dataFor = append(dataFor, nil)
	}
	closers := []io.Closer{shard1PR}

	for i := 2; i <= count; i++ {
		p := paths[i-1]
		pr, err := OpenParallelGGUFReader(p, cfg)
		if err != nil {
			closeAll(closers)
			return nil, fmt.Errorf("gguf: open shard %d (%s): %w", i, p, err)
		}
		closers = append(closers, pr)
		gg := pr.File()
		if no, ok := gg.Uint64("split.no"); !validShardNo(no, ok, i) {
			closeAll(closers)
			return nil, fmt.Errorf("gguf: shard %s declares split.no=%d, want %d or %d", p, no, i-1, i)
		}
		if sc, ok := gg.Uint64("split.count"); !ok || int(sc) != count {
			closeAll(closers)
			return nil, fmt.Errorf("gguf: shard %s declares split.count=%d, want %d (the config shard's total)", p, sc, count)
		}
		for _, t := range gg.Tensors {
			if seen[t.Name] {
				closeAll(closers)
				return nil, fmt.Errorf("gguf: duplicate tensor %s across shards", t.Name)
			}
			seen[t.Name] = true
			tensors = append(tensors, t)
			readerFor = append(readerFor, pr)
			sizeFor = append(sizeFor, pr.FileSize())
			dataFor = append(dataFor, nil)
		}
	}

	merged := *shard1GG
	merged.Tensors = tensors
	ws, err := NewWeightSource(&merged, shard1PR, shard1PR.FileSize())
	if err != nil {
		closeAll(closers)
		return nil, err
	}
	ws.readerFor = readerFor
	ws.sizeFor = sizeFor
	ws.dataFor = dataFor
	ws.closers = closers
	return ws, nil
}
