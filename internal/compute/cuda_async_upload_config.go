package compute

import (
	"errors"
	"strconv"
	"sync"
)

const (
	DefaultPinnedRingSlots       = 8
	DefaultPinnedRingSlotCap     = 64 << 20
	MaxPinnedRingSlots           = 16
	MaxPinnedRingBytes           = 512 << 20
	DefaultPinnedRingCopyStreams = 2
	MaxPinnedRingCopyStreams     = 4
)

type CUDAPinnedRingConfig struct {
	Slots        int
	SlotCapBytes int
	Streams      int
	MaxTotal     int
}

func ResolveCUDAPinnedRingConfig(sm int, getenv func(string) string) CUDAPinnedRingConfig {
	cfg := CUDAPinnedRingConfig{
		Slots:        DefaultPinnedRingSlots,
		SlotCapBytes: DefaultPinnedRingSlotCap,
		Streams:      DefaultPinnedRingCopyStreams,
		MaxTotal:     MaxPinnedRingBytes,
	}
	if sm == 103 || sm == 100 {
		cfg.Slots = DefaultPinnedRingSlots
		cfg.SlotCapBytes = DefaultPinnedRingSlotCap
		cfg.Streams = DefaultPinnedRingCopyStreams
	}
	if getenv == nil {
		return cfg
	}
	if v, err := strconv.Atoi(getenv("FAK_CUDA_PINNED_SLOTS")); err == nil && v >= 1 {
		if v > MaxPinnedRingSlots {
			v = MaxPinnedRingSlots
		}
		cfg.Slots = v
	}
	if v, err := strconv.Atoi(getenv("FAK_CUDA_PINNED_SLOT_CAP_MB")); err == nil && v >= 1 {
		capBytes := v << 20
		if capBytes > MaxPinnedRingBytes {
			capBytes = MaxPinnedRingBytes
		}
		cfg.SlotCapBytes = capBytes
	}
	if v, err := strconv.Atoi(getenv("FAK_CUDA_COPY_STREAMS")); err == nil && v >= 1 {
		if v > MaxPinnedRingCopyStreams {
			v = MaxPinnedRingCopyStreams
		}
		cfg.Streams = v
	}
	for cfg.Slots > 1 && int64(cfg.Slots)*int64(cfg.SlotCapBytes) > int64(cfg.MaxTotal) {
		cfg.Slots--
	}
	if int64(cfg.Slots)*int64(cfg.SlotCapBytes) > int64(cfg.MaxTotal) {
		cfg.SlotCapBytes = cfg.MaxTotal / cfg.Slots
	}
	return cfg
}

var ErrPinnedRingBusy = errors.New("cuda pinned ring: all slots busy")

type pinnedSlotEntry struct {
	buf       []byte
	gen       uint64
	acquired  bool
	inflight  bool
	streamIdx int
}

type PinnedSlotRing struct {
	mu         sync.Mutex
	cfg        CUDAPinnedRingConfig
	slots      []pinnedSlotEntry
	nextStream int
	pinned     int64
	issued     uint64
	recycled   uint64
}

func NewPinnedSlotRing(cfg CUDAPinnedRingConfig) *PinnedSlotRing {
	if cfg.Slots < 1 {
		cfg.Slots = 1
	}
	if cfg.Slots > MaxPinnedRingSlots {
		cfg.Slots = MaxPinnedRingSlots
	}
	if cfg.SlotCapBytes < 1 {
		cfg.SlotCapBytes = DefaultPinnedRingSlotCap
	}
	if cfg.Streams < 1 {
		cfg.Streams = 1
	}
	if cfg.MaxTotal < 1 {
		cfg.MaxTotal = MaxPinnedRingBytes
	}
	return &PinnedSlotRing{
		cfg:   cfg,
		slots: make([]pinnedSlotEntry, cfg.Slots),
	}
}

func (r *PinnedSlotRing) Acquire(n int) (slot int, gen uint64, buf []byte, err error) {
	if n <= 0 || n > r.cfg.SlotCapBytes {
		return -1, 0, nil, errors.New("cuda pinned ring: invalid request size")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := range r.slots {
		s := &r.slots[i]
		if s.acquired || s.inflight {
			continue
		}
		if len(s.buf) < n {
			want := (n + (1<<20 - 1)) &^ (1<<20 - 1)
			if want < n {
				want = n
			}
			if want > r.cfg.SlotCapBytes {
				want = r.cfg.SlotCapBytes
			}
			delta := int64(want) - int64(len(s.buf))
			if r.pinned+delta > int64(r.cfg.MaxTotal) {
				continue
			}
			s.buf = make([]byte, want)
			r.pinned += delta
		}
		s.acquired = true
		s.gen++
		return i, s.gen, s.buf[:n], nil
	}
	return -1, 0, nil, ErrPinnedRingBusy
}

func (r *PinnedSlotRing) Submit(slot int, gen uint64) (streamIdx int, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if slot < 0 || slot >= len(r.slots) {
		return -1, errors.New("cuda pinned ring: slot out of range")
	}
	s := &r.slots[slot]
	if !s.acquired || s.gen != gen {
		return -1, errors.New("cuda pinned ring: stale or unacquired slot")
	}
	streamIdx = r.nextStream % r.cfg.Streams
	r.nextStream = (streamIdx + 1) % r.cfg.Streams
	s.acquired = false
	s.inflight = true
	s.streamIdx = streamIdx
	r.issued++
	return streamIdx, nil
}

func (r *PinnedSlotRing) Complete(slot int, gen uint64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if slot < 0 || slot >= len(r.slots) {
		return errors.New("cuda pinned ring: slot out of range")
	}
	s := &r.slots[slot]
	if s.gen != gen || !s.inflight {
		return nil
	}
	s.inflight = false
	r.recycled++
	return nil
}

func (r *PinnedSlotRing) Release(slot int, gen uint64) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if slot < 0 || slot >= len(r.slots) {
		return errors.New("cuda pinned ring: slot out of range")
	}
	s := &r.slots[slot]
	if !s.acquired || s.gen != gen {
		return errors.New("cuda pinned ring: stale or unacquired slot")
	}
	s.acquired = false
	return nil
}

func (r *PinnedSlotRing) Stats() (pinned int64, issued, recycled uint64) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.pinned, r.issued, r.recycled
}
