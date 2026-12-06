package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"
)

const (
	defaultParallelChunkSize int64 = 32 << 20
	minParallelChunkSize     int64 = 4096
)

type ParallelLoadConfig struct {
	Concurrency int
	ChunkSize   int64
	UseDirectIO bool
	Fadvise     bool
}

func DefaultParallelLoadConfig() ParallelLoadConfig {
	conc := runtime.GOMAXPROCS(0)
	if conc < 4 {
		conc = 4
	}
	if conc > 16 {
		conc = 16
	}
	return ParallelLoadConfig{
		Concurrency: conc,
		ChunkSize:   defaultParallelChunkSize,
		UseDirectIO: directIOAvailable(),
		Fadvise:     true,
	}
}

func parallelEnvDisabled(getenv func(string) string, key string) bool {
	if getenv == nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(getenv(key))) {
	case "0", "false", "off", "no":
		return true
	default:
		return false
	}
}

func parallelEnvEnabled(getenv func(string) string, key string) bool {
	if getenv == nil {
		return false
	}
	switch strings.ToLower(strings.TrimSpace(getenv(key))) {
	case "1", "true", "on", "yes":
		return true
	default:
		return false
	}
}

func ResolveParallelLoadConfig(getenv func(string) string) ParallelLoadConfig {
	cfg := DefaultParallelLoadConfig()
	if getenv == nil {
		return cfg.normalized()
	}
	if parallelEnvDisabled(getenv, "FAK_SAFETENSORS_DIRECT_IO") {
		cfg.UseDirectIO = false
	} else if parallelEnvEnabled(getenv, "FAK_SAFETENSORS_DIRECT_IO") {
		cfg.UseDirectIO = directIOAvailable()
	}
	if v, err := strconv.Atoi(strings.TrimSpace(getenv("FAK_SAFETENSORS_CONCURRENCY"))); err == nil && v >= 1 {
		cfg.Concurrency = v
	}
	if v, err := strconv.Atoi(strings.TrimSpace(getenv("FAK_SAFETENSORS_CHUNK_MB"))); err == nil && v >= 1 {
		cfg.ChunkSize = int64(v) << 20
	}
	return cfg.normalized()
}

var (
	parallelSafetensorsDefaultMu      sync.RWMutex
	parallelSafetensorsDefaultEnabled bool
	parallelSafetensorsDefaultCfg     ParallelLoadConfig
)

func SetDefaultParallelSafetensorsLoad(enabled bool, pcfg ParallelLoadConfig) {
	parallelSafetensorsDefaultMu.Lock()
	parallelSafetensorsDefaultEnabled = enabled
	if enabled {
		parallelSafetensorsDefaultCfg = pcfg.normalized()
	} else {
		parallelSafetensorsDefaultCfg = ParallelLoadConfig{}
	}
	parallelSafetensorsDefaultMu.Unlock()
}

func DefaultParallelSafetensorsEnabled(getenv func(string) string) bool {
	if parallelEnvDisabled(getenv, "FAK_CUDA_FAST_BOOT") || parallelEnvDisabled(getenv, "FAK_SAFETENSORS_PARALLEL") {
		return false
	}
	if parallelEnvEnabled(getenv, "FAK_SAFETENSORS_PARALLEL") {
		return true
	}
	parallelSafetensorsDefaultMu.RLock()
	enabled := parallelSafetensorsDefaultEnabled
	parallelSafetensorsDefaultMu.RUnlock()
	return enabled
}

func ActiveParallelLoadConfig(getenv func(string) string) ParallelLoadConfig {
	parallelSafetensorsDefaultMu.RLock()
	cfg := parallelSafetensorsDefaultCfg
	enabled := parallelSafetensorsDefaultEnabled
	parallelSafetensorsDefaultMu.RUnlock()
	if !enabled || (cfg.Concurrency == 0 && cfg.ChunkSize == 0) {
		return ResolveParallelLoadConfig(getenv)
	}
	if getenv != nil {
		if parallelEnvDisabled(getenv, "FAK_SAFETENSORS_DIRECT_IO") {
			cfg.UseDirectIO = false
		} else if parallelEnvEnabled(getenv, "FAK_SAFETENSORS_DIRECT_IO") {
			cfg.UseDirectIO = directIOAvailable()
		}
		if v, err := strconv.Atoi(strings.TrimSpace(getenv("FAK_SAFETENSORS_CONCURRENCY"))); err == nil && v >= 1 {
			cfg.Concurrency = v
		}
		if v, err := strconv.Atoi(strings.TrimSpace(getenv("FAK_SAFETENSORS_CHUNK_MB"))); err == nil && v >= 1 {
			cfg.ChunkSize = int64(v) << 20
		}
	}
	return cfg.normalized()
}

func (c ParallelLoadConfig) normalized() ParallelLoadConfig {
	def := DefaultParallelLoadConfig()
	if c.Concurrency <= 0 {
		c.Concurrency = def.Concurrency
	}
	if c.ChunkSize <= 0 {
		c.ChunkSize = def.ChunkSize
	}
	if c.ChunkSize < minParallelChunkSize {
		c.ChunkSize = minParallelChunkSize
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

type ParallelSafetensorsReader struct {
	path     string
	f        *os.File
	fallback *os.File
	fbMu     sync.Mutex
	direct   bool
	size     int64
	hdr      map[string]json.RawMessage
	dataBase int64
	cfg      ParallelLoadConfig
}

func OpenParallelSafetensorsReader(path string, cfg ParallelLoadConfig) (*ParallelSafetensorsReader, error) {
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

	r := &ParallelSafetensorsReader{
		path:   path,
		f:      f,
		direct: direct,
		size:   size,
		cfg:    cfg,
	}
	if err := r.parseHeader(); err != nil {
		_ = r.Close()
		return nil, err
	}
	if cfg.Fadvise && !r.direct && r.size > r.dataBase {
		_ = fadviseWillNeed(r.f, r.dataBase, r.size-r.dataBase)
	}
	return r, nil
}

func (r *ParallelSafetensorsReader) Close() error {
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

func (r *ParallelSafetensorsReader) FileSize() int64                    { return r.size }
func (r *ParallelSafetensorsReader) DataBase() int64                    { return r.dataBase }
func (r *ParallelSafetensorsReader) DirectIO() bool                     { return r.direct }
func (r *ParallelSafetensorsReader) Header() map[string]json.RawMessage { return r.hdr }

func (r *ParallelSafetensorsReader) TensorNames() []string {
	return safetensorsTensorNames(r.hdr)
}

func (r *ParallelSafetensorsReader) TensorEntry(name string) (stEntry, bool) {
	raw, ok := r.hdr[name]
	if !ok || name == "__metadata__" {
		return stEntry{}, false
	}
	var e stEntry
	if err := json.Unmarshal(raw, &e); err != nil {
		return stEntry{}, false
	}
	return e, true
}

func (r *ParallelSafetensorsReader) bufferedFile() (*os.File, error) {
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

func (r *ParallelSafetensorsReader) parseHeader() error {
	if r.size < 8 {
		return fmt.Errorf("safetensors: short file")
	}
	var lenBuf [8]byte
	var bounce []byte
	if err := r.readChunk(0, lenBuf[:], &bounce); err != nil {
		return fmt.Errorf("safetensors: header length: %w", err)
	}
	hlen := binary.LittleEndian.Uint64(lenBuf[:])
	if hlen > uint64(r.size-8) {
		return fmt.Errorf("safetensors: header overruns file")
	}
	maxInt := int64(^uint(0) >> 1)
	if int64(hlen) > maxInt {
		return fmt.Errorf("safetensors: header too large")
	}
	header := make([]byte, int(hlen))
	if err := r.readChunk(8, header, &bounce); err != nil {
		return fmt.Errorf("safetensors: header read: %w", err)
	}
	var hdr map[string]json.RawMessage
	if err := unmarshalUniqueJSON(header, &hdr); err != nil {
		return fmt.Errorf("safetensors: header json: %w", err)
	}
	r.hdr = hdr
	r.dataBase = 8 + int64(hlen)
	return nil
}

func (r *ParallelSafetensorsReader) ReadDataInto(dst []byte) error {
	if r.size <= r.dataBase {
		return nil
	}
	return r.ReadRangeInto(r.dataBase, r.size-r.dataBase, dst)
}

func (r *ParallelSafetensorsReader) ReadTensorInto(name string, dst []byte) (stEntry, error) {
	raw, ok := r.hdr[name]
	if !ok || name == "__metadata__" {
		return stEntry{}, fmt.Errorf("safetensors: tensor %q not found", name)
	}
	var e stEntry
	if err := json.Unmarshal(raw, &e); err != nil {
		return stEntry{}, fmt.Errorf("safetensors: entry %s: %w", name, err)
	}
	start, end, err := safetensorsDataBounds(r.dataBase, r.size, e)
	if err != nil {
		return stEntry{}, err
	}
	if err := r.ReadRangeInto(start, end-start, dst); err != nil {
		return stEntry{}, err
	}
	return e, nil
}

func (r *ParallelSafetensorsReader) ReadRangeInto(offset, length int64, dst []byte) error {
	if offset < 0 || length < 0 || offset+length > r.size {
		return fmt.Errorf("safetensors: range [%d, %d) out of bounds (size %d)", offset, offset+length, r.size)
	}
	if int64(len(dst)) < length {
		return fmt.Errorf("safetensors: destination buffer too small: got %d, need %d", len(dst), length)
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

func (r *ParallelSafetensorsReader) ReadRangesInto(ranges []Range) error {
	if len(ranges) == 0 {
		return nil
	}
	chunkSize := r.cfg.ChunkSize
	var chunks []Range
	for _, rg := range ranges {
		if len(rg.Dst) == 0 {
			continue
		}
		if rg.Offset < 0 || rg.Offset+int64(len(rg.Dst)) > r.size {
			return fmt.Errorf("safetensors: range [%d, %d) out of bounds (size %d)", rg.Offset, rg.Offset+int64(len(rg.Dst)), r.size)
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
			chunks = append(chunks, Range{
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

func (r *ParallelSafetensorsReader) readChunk(offset int64, dst []byte, bounce *[]byte) error {
	if len(dst) == 0 {
		return nil
	}
	if !r.direct {
		return readAtFull(r.f, dst, offset)
	}
	if offset&(directIOBlockAlign-1) == 0 && len(dst)&(directIOBlockAlign-1) == 0 && isPtrAligned(dst, directIOBlockAlign) {
		if err := readAtFull(r.f, dst, offset); err == nil {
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
		if err := readAtFull(r.f, buf, alignedStart); err == nil {
			head := int(offset - alignedStart)
			copy(dst, buf[head:head+len(dst)])
			return nil
		}
	}
	fb, err := r.bufferedFile()
	if err != nil {
		return err
	}
	return readAtFull(fb, dst, offset)
}

func readAtFull(r io.ReaderAt, dst []byte, offset int64) error {
	done := 0
	for done < len(dst) {
		n, err := r.ReadAt(dst[done:], offset+int64(done))
		done += n
		if err != nil {
			if err == io.EOF && done == len(dst) {
				return nil
			}
			return fmt.Errorf("safetensors: pread %d bytes at %d: %w", len(dst), offset, err)
		}
		if n == 0 {
			return fmt.Errorf("safetensors: short pread at %d: got %d of %d bytes", offset, done, len(dst))
		}
	}
	return nil
}

func (r *ParallelSafetensorsReader) StreamRangeIntoSlots(
	offset, length, maxChunkBytes int64,
	acquire func(n int) (dst []byte, commit func(n int) error, release func(), err error),
) error {
	if offset < 0 || length < 0 || offset+length > r.size {
		return fmt.Errorf("safetensors: stream range [%d, %d) out of bounds (size %d)", offset, offset+length, r.size)
	}
	if length == 0 {
		return nil
	}
	if acquire == nil {
		return fmt.Errorf("safetensors: nil slot acquirer")
	}
	chunkSize := r.cfg.ChunkSize
	if maxChunkBytes > 0 && maxChunkBytes < chunkSize {
		chunkSize = maxChunkBytes
	}
	if chunkSize <= 0 {
		chunkSize = defaultParallelChunkSize
	}
	var bounce []byte
	for rel := int64(0); rel < length; rel += chunkSize {
		n := chunkSize
		if rel+n > length {
			n = length - rel
		}
		dst, commit, release, err := acquire(int(n))
		if err != nil {
			return err
		}
		if len(dst) < int(n) {
			if release != nil {
				release()
			}
			return fmt.Errorf("safetensors: acquired slot too small: got %d, need %d", len(dst), n)
		}
		if err := r.readChunk(offset+rel, dst[:n], &bounce); err != nil {
			if release != nil {
				release()
			}
			return err
		}
		if err := commit(int(n)); err != nil {
			return err
		}
	}
	return nil
}

func openSafetensorsFileParallel(path string, pcfg ParallelLoadConfig) (*safetensorsFile, error) {
	r, err := OpenParallelSafetensorsReader(path, pcfg)
	if err != nil {
		return nil, err
	}
	defer r.Close()

	dataLen := r.size - r.dataBase
	if dataLen < 0 {
		return nil, fmt.Errorf("safetensors: negative data length")
	}
	var buf []byte
	if dataLen == 0 {
		buf = []byte{}
	} else {
		buf = AllocAlignedBuffer(int(dataLen), directIOBlockAlign)
		if err := r.ReadDataInto(buf); err != nil {
			return nil, err
		}
	}
	return &safetensorsFile{
		hdr:      r.hdr,
		dataBase: 0,
		size:     dataLen,
		data:     buf,
	}, nil
}

func LoadSafetensorsParallel(path string, cfg Config, pcfg ParallelLoadConfig) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	sf, err := openSafetensorsFileParallel(path, pcfg)
	if err != nil {
		return nil, err
	}
	defer sf.Close()
	return loadSafetensorsFile(sf, cfg)
}

func LoadSafetensorsDirParallel(dir string, cfg Config, pcfg ParallelLoadConfig) (*Model, error) {
	if err := refuseDeepSeekV41Native(cfg); err != nil {
		return nil, err
	}
	var wanted []string
	if raw := strings.TrimSpace(os.Getenv("FAK_MODEL_DRAFT_SHARD_FILTER")); raw != "" {
		for _, part := range strings.Split(raw, ",") {
			if p := strings.TrimSpace(part); p != "" {
				wanted = append(wanted, p)
			}
		}
	}
	return loadSafetensorsDirFiltered(dir, cfg, func(p string) (*safetensorsFile, error) {
		return openSafetensorsFileParallel(p, pcfg)
	}, wanted)
}
