package v41offload

import (
	"context"
	"fmt"
	"io"
	"os"
	"sync"
	"sync/atomic"
	"unsafe"
)

const (
	DefaultL3QueueDepth = 12
)

type ShardLocation struct {
	ShardIdx   uint16
	FileOffset int64
	ByteLen    int64
	Valid      bool
}

type ShardOffsetTable struct {
	numLayers  int
	numExperts int
	entries    []ShardLocation
}

func NewShardOffsetTable(numLayers, numExperts int) (*ShardOffsetTable, error) {
	if numLayers <= 0 || numExperts <= 0 {
		return nil, fmt.Errorf("%w: numLayers=%d numExperts=%d", ErrInvalidConfig, numLayers, numExperts)
	}
	return &ShardOffsetTable{
		numLayers:  numLayers,
		numExperts: numExperts,
		entries:    make([]ShardLocation, numLayers*numExperts),
	}, nil
}

func (t *ShardOffsetTable) Set(key ExpertKey, loc ShardLocation) error {
	if key.Layer < 0 || int(key.Layer) >= t.numLayers || key.ExpertID < 0 || int(key.ExpertID) >= t.numExperts {
		return fmt.Errorf("%w: key=%+v", ErrInvalidConfig, key)
	}
	if loc.FileOffset < 0 || loc.ByteLen <= 0 {
		return fmt.Errorf("%w: offset=%d len=%d", ErrInvalidConfig, loc.FileOffset, loc.ByteLen)
	}
	loc.Valid = true
	t.entries[int(key.Layer)*t.numExperts+int(key.ExpertID)] = loc
	return nil
}

func (t *ShardOffsetTable) Lookup(key ExpertKey) (ShardLocation, bool) {
	if key.Layer < 0 || int(key.Layer) >= t.numLayers || key.ExpertID < 0 || int(key.ExpertID) >= t.numExperts {
		return ShardLocation{}, false
	}
	loc := t.entries[int(key.Layer)*t.numExperts+int(key.ExpertID)]
	return loc, loc.Valid
}

func (t *ShardOffsetTable) ValidateAlignment(align int64) error {
	if align <= 1 {
		return nil
	}
	for i := range t.entries {
		e := t.entries[i]
		if !e.Valid {
			continue
		}
		if e.FileOffset%align != 0 || e.ByteLen%align != 0 {
			return fmt.Errorf("%w: entry %d offset=%d len=%d align=%d", ErrUnalignedDirectIO, i, e.FileOffset, e.ByteLen, align)
		}
	}
	return nil
}

func ValidateDirectIO(buf []byte, fileOffset int64, readLen int64) error {
	if fileOffset < 0 || fileOffset%DirectIOAlign != 0 {
		return ErrUnalignedDirectIO
	}
	if readLen <= 0 || readLen%DirectIOAlign != 0 {
		return ErrUnalignedDirectIO
	}
	if int64(len(buf)) < readLen {
		return ErrUnalignedDirectIO
	}
	if uintptr(unsafe.Pointer(&buf[0]))%uintptr(DirectIOAlign) != 0 {
		return ErrUnalignedDirectIO
	}
	return nil
}

type L3StreamerConfig struct {
	ShardPaths      []string
	Offsets         *ShardOffsetTable
	QueueDepth      int
	RequireDirectIO bool
	AllowFallback   bool
}

type L3ReadRequest struct {
	Key ExpertKey
	Dst []byte
}

type L3ReadResult struct {
	Key   ExpertKey
	Bytes int
	Err   error
}

type L3Stats struct {
	Reads        uint64
	BytesRead    uint64
	Errors       uint64
	DirectActive bool
	QueueDepth   int
	InFlight     int64
	ShardCount   int
}

type l3ReadJob struct {
	ctx  context.Context
	req  L3ReadRequest
	res  *L3ReadResult
	done *sync.WaitGroup
}

type L3NVMeStreamer struct {
	files        []*os.File
	offsets      *ShardOffsetTable
	requireAlign bool
	directActive bool
	queueDepth   int

	jobs     chan l3ReadJob
	wg       sync.WaitGroup
	closeMu  sync.RWMutex
	closed   bool
	reads    atomic.Uint64
	bytes    atomic.Uint64
	errs     atomic.Uint64
	inFlight atomic.Int64
}

func NewL3NVMeStreamer(cfg L3StreamerConfig) (*L3NVMeStreamer, error) {
	if len(cfg.ShardPaths) == 0 || cfg.Offsets == nil {
		return nil, fmt.Errorf("%w: shardPaths=%d offsets=%v", ErrInvalidConfig, len(cfg.ShardPaths), cfg.Offsets != nil)
	}
	qd := cfg.QueueDepth
	if qd <= 0 {
		qd = DefaultL3QueueDepth
	}
	files := make([]*os.File, len(cfg.ShardPaths))
	allDirect := true
	for i, path := range cfg.ShardPaths {
		f, direct, err := openShardFile(path, cfg.RequireDirectIO, cfg.AllowFallback)
		if err != nil {
			for j := 0; j < i; j++ {
				_ = files[j].Close()
			}
			return nil, err
		}
		files[i] = f
		if !direct {
			allDirect = false
		}
	}

	s := &L3NVMeStreamer{
		files:        files,
		offsets:      cfg.Offsets,
		requireAlign: cfg.RequireDirectIO,
		directActive: allDirect,
		queueDepth:   qd,
		jobs:         make(chan l3ReadJob, qd*2),
	}
	s.wg.Add(qd)
	for i := 0; i < qd; i++ {
		go s.worker()
	}
	return s, nil
}

func (s *L3NVMeStreamer) worker() {
	defer s.wg.Done()
	for job := range s.jobs {
		n, err := s.executeRead(job.ctx, job.req.Key, job.req.Dst)
		job.res.Key = job.req.Key
		job.res.Bytes = n
		job.res.Err = err
		job.done.Done()
	}
}

func (s *L3NVMeStreamer) executeRead(ctx context.Context, key ExpertKey, dst []byte) (int, error) {
	if err := ctx.Err(); err != nil {
		s.errs.Add(1)
		return 0, err
	}
	loc, ok := s.offsets.Lookup(key)
	if !ok {
		s.errs.Add(1)
		return 0, ErrExpertNotMapped
	}
	if int(loc.ShardIdx) >= len(s.files) {
		s.errs.Add(1)
		return 0, ErrShardOutOfRange
	}
	if s.requireAlign {
		if err := ValidateDirectIO(dst, loc.FileOffset, loc.ByteLen); err != nil {
			s.errs.Add(1)
			return 0, err
		}
	} else if int64(len(dst)) < loc.ByteLen {
		s.errs.Add(1)
		return 0, ErrPayloadTooLarge
	}

	s.inFlight.Add(1)
	defer s.inFlight.Add(-1)

	f := s.files[loc.ShardIdx]
	target := dst[:loc.ByteLen]
	total := 0
	for total < len(target) {
		n, err := f.ReadAt(target[total:], loc.FileOffset+int64(total))
		total += n
		if err != nil {
			if err == io.EOF && total == len(target) {
				break
			}
			s.errs.Add(1)
			return total, err
		}
		if n == 0 {
			s.errs.Add(1)
			return total, io.ErrUnexpectedEOF
		}
	}
	s.reads.Add(1)
	s.bytes.Add(uint64(total))
	return total, nil
}

func (s *L3NVMeStreamer) ReadExpert(ctx context.Context, key ExpertKey, dst []byte) (int, error) {
	var res L3ReadResult
	reqs := [1]L3ReadRequest{{Key: key, Dst: dst}}
	results := [1]L3ReadResult{}
	if err := s.ReadBatch(ctx, reqs[:], results[:]); err != nil {
		return 0, err
	}
	res = results[0]
	return res.Bytes, res.Err
}

func (s *L3NVMeStreamer) ReadBatch(ctx context.Context, reqs []L3ReadRequest, results []L3ReadResult) error {
	if len(reqs) == 0 {
		return nil
	}
	if len(results) < len(reqs) {
		return fmt.Errorf("%w: results len %d < reqs len %d", ErrInvalidConfig, len(results), len(reqs))
	}
	s.closeMu.RLock()
	if s.closed {
		s.closeMu.RUnlock()
		return ErrStreamerClosed
	}
	var wg sync.WaitGroup
	wg.Add(len(reqs))
	for i := range reqs {
		job := l3ReadJob{
			ctx:  ctx,
			req:  reqs[i],
			res:  &results[i],
			done: &wg,
		}
		select {
		case s.jobs <- job:
		case <-ctx.Done():
			wg.Done()
			results[i] = L3ReadResult{Key: reqs[i].Key, Err: ctx.Err()}
		}
	}
	wg.Wait()
	s.closeMu.RUnlock()
	return nil
}

func (s *L3NVMeStreamer) ReadExpertIntoL2(ctx context.Context, l2 *L2Cache, key ExpertKey) (slotID int32, hit bool, err error) {
	id, buf, _, _, alreadyHit, aerr := l2.AcquireWriteSlab(key)
	if aerr != nil {
		return -1, false, aerr
	}
	if alreadyHit {
		return id, true, nil
	}
	_, rerr := s.ReadExpert(ctx, key, buf)
	l2.CommitWriteSlab(id, rerr == nil)
	if rerr != nil {
		return -1, false, rerr
	}
	return id, false, nil
}

func (s *L3NVMeStreamer) Stats() L3Stats {
	return L3Stats{
		Reads:        s.reads.Load(),
		BytesRead:    s.bytes.Load(),
		Errors:       s.errs.Load(),
		DirectActive: s.directActive,
		QueueDepth:   s.queueDepth,
		InFlight:     s.inFlight.Load(),
		ShardCount:   len(s.files),
	}
}

func (s *L3NVMeStreamer) Close() error {
	s.closeMu.Lock()
	if s.closed {
		s.closeMu.Unlock()
		return nil
	}
	s.closed = true
	close(s.jobs)
	s.closeMu.Unlock()

	s.wg.Wait()

	var firstErr error
	for _, f := range s.files {
		if f != nil {
			if err := f.Close(); err != nil && firstErr == nil {
				firstErr = err
			}
		}
	}
	return firstErr
}
