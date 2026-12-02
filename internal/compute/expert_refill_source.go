package compute

import (
	"errors"
	"fmt"
	"sync"
)

// ExpertRefillTier identifies the physical transport tier used to refill a
// resident VRAM expert slot from off-GPU or peer-GPU storage.
type ExpertRefillTier string

const (
	// ExpertRefillTierUVAH2D refills via UVA/pinned Host-to-Device cudaMemcpyDefault.
	ExpertRefillTierUVAH2D ExpertRefillTier = "uva-h2d"
	// ExpertRefillTierPeerP2P refills via PCIe Peer-to-Peer cudaMemcpyDefault across GPUs.
	ExpertRefillTierPeerP2P ExpertRefillTier = "pcie-p2p"
	// ExpertRefillTierGPUDirectRDMA refills directly from a 400GbE/IB NIC via GPUDirect RDMA.
	ExpertRefillTierGPUDirectRDMA ExpertRefillTier = "gpudirect-rdma"
	// ExpertRefillTierGPUDirectStorage refills directly from NVMe via GPUDirect Storage (cuFile).
	ExpertRefillTierGPUDirectStorage ExpertRefillTier = "gpudirect-storage"
)

// Valid reports whether t is a recognized ExpertRefillTier.
func (t ExpertRefillTier) Valid() bool {
	switch t {
	case ExpertRefillTierUVAH2D,
		ExpertRefillTierPeerP2P,
		ExpertRefillTierGPUDirectRDMA,
		ExpertRefillTierGPUDirectStorage:
		return true
	default:
		return false
	}
}

// String returns the canonical tier name.
func (t ExpertRefillTier) String() string {
	return string(t)
}

// ExpertRefillTierSpec describes the transport characteristics of an ExpertRefillTier.
type ExpertRefillTierSpec struct {
	Tier                ExpertRefillTier
	Transport           string
	SupportsAsyncStream bool
	RequiresPinnedHost  bool
	Notes               string
}

// SupportedExpertRefillTiers returns all supported refill tiers in priority order.
func SupportedExpertRefillTiers() []ExpertRefillTier {
	return []ExpertRefillTier{
		ExpertRefillTierUVAH2D,
		ExpertRefillTierPeerP2P,
		ExpertRefillTierGPUDirectRDMA,
		ExpertRefillTierGPUDirectStorage,
	}
}

// DescribeExpertRefillTier returns the static transport specification for tier.
func DescribeExpertRefillTier(tier ExpertRefillTier) (ExpertRefillTierSpec, error) {
	switch tier {
	case ExpertRefillTierUVAH2D:
		return ExpertRefillTierSpec{
			Tier:                tier,
			Transport:           "cudaMemcpyDefault",
			SupportsAsyncStream: true,
			RequiresPinnedHost:  false,
			Notes:               "UVA mapped-host or pinned host RAM to VRAM via cudaMemcpyDefault",
		}, nil
	case ExpertRefillTierPeerP2P:
		return ExpertRefillTierSpec{
			Tier:                tier,
			Transport:           "cudaMemcpyDefault/P2P",
			SupportsAsyncStream: true,
			RequiresPinnedHost:  false,
			Notes:               "Peer GPU VRAM to local GPU VRAM over PCIe/NVLink via cudaMemcpyDefault",
		}, nil
	case ExpertRefillTierGPUDirectRDMA:
		return ExpertRefillTierSpec{
			Tier:                tier,
			Transport:           "GPUDirect-RDMA",
			SupportsAsyncStream: true,
			RequiresPinnedHost:  false,
			Notes:               "Remote host/NVMe over 400GbE/InfiniBand directly into GPU BAR/VRAM",
		}, nil
	case ExpertRefillTierGPUDirectStorage:
		return ExpertRefillTierSpec{
			Tier:                tier,
			Transport:           "cuFile",
			SupportsAsyncStream: true,
			RequiresPinnedHost:  false,
			Notes:               "Direct NVMe-to-VRAM DMA via GPUDirect Storage cuFileReadAsync",
		}, nil
	default:
		return ExpertRefillTierSpec{}, fmt.Errorf("expert_refill_source: unknown refill tier %q", tier)
	}
}

// ExpertRefillStream identifies which CUDA/compute stream executes a refill.
type ExpertRefillStream uint8

const (
	// ExpertStreamCompute is the synchronous/compute stream executing layer L.
	ExpertStreamCompute ExpertRefillStream = 0
	// ExpertStreamPrefetch is the async overlap stream prefetching layer L+1.
	ExpertStreamPrefetch ExpertRefillStream = 1
)

// String returns the human-readable stream name.
func (s ExpertRefillStream) String() string {
	switch s {
	case ExpertStreamCompute:
		return "compute"
	case ExpertStreamPrefetch:
		return "prefetch"
	default:
		return fmt.Sprintf("stream(%d)", uint8(s))
	}
}

// ExpertRefillSource is the pluggable transport contract for refilling a
// resident VRAM expert slot from UVA/H2D, PCIe P2P, GPUDirect RDMA, or
// GPUDirect Storage (cuFile).
type ExpertRefillSource interface {
	Tier() ExpertRefillTier
	Name() string
	RefillSlotAsync(layer int, dst, src ExpertSlotAddr, nbytes int, stream ExpertRefillStream) error
	SyncStream(stream ExpertRefillStream) error
}

// HALExpertRefillSource adapts an ExpertPtrHAL into an ExpertRefillSource.
type HALExpertRefillSource struct {
	hal  ExpertPtrHAL
	tier ExpertRefillTier
}

// NewHALExpertRefillSource wraps hal as an ExpertRefillSource for tier.
// If tier is empty, it defaults to ExpertRefillTierUVAH2D (cudaMemcpyDefault).
func NewHALExpertRefillSource(hal ExpertPtrHAL, tier ExpertRefillTier) (*HALExpertRefillSource, error) {
	if hal == nil {
		return nil, fmt.Errorf("expert_refill_source: nil ExpertPtrHAL")
	}
	if tier == "" {
		tier = ExpertRefillTierUVAH2D
	}
	if !tier.Valid() {
		return nil, fmt.Errorf("expert_refill_source: invalid tier %q", tier)
	}
	return &HALExpertRefillSource{
		hal:  hal,
		tier: tier,
	}, nil
}

// Tier returns the configured ExpertRefillTier.
func (s *HALExpertRefillSource) Tier() ExpertRefillTier {
	return s.tier
}

// Name returns a stable identifier combining the HAL backend and refill tier.
func (s *HALExpertRefillSource) Name() string {
	return fmt.Sprintf("%s:%s", s.hal.ExpertPtrCaps().Backend, s.tier)
}

// RefillSlotAsync copies nbytes from src into dst via the underlying ExpertPtrHAL.
func (s *HALExpertRefillSource) RefillSlotAsync(_ int, dst, src ExpertSlotAddr, nbytes int, _ ExpertRefillStream) error {
	return s.hal.CopyExpertSlotAsync(dst, src, nbytes)
}

// SyncStream waits for refills issued on stream to complete.
func (s *HALExpertRefillSource) SyncStream(_ ExpertRefillStream) error {
	return s.hal.SyncExpertStream()
}

// ErrSlotPinnedInFlight is returned when an L+1 prefetch or eviction attempts
// to overwrite a VRAM slot that still has an active in-flight pin ref-count.
var ErrSlotPinnedInFlight = errors.New("expert_refill_source: slot is pinned by in-flight stream")

// ExpertSlotPinTable enforces the 2-stream L+1 slot-pinning/ref-count contract:
// any slot pinned by layer L on ExpertStreamCompute (or by an active prefetch
// on ExpertStreamPrefetch) has ref-count > 0 and cannot be evicted until unpinned.
type ExpertSlotPinTable struct {
	mu           sync.Mutex
	numSlots     int
	computePins  []int
	prefetchPins []int
}

// NewExpertSlotPinTable creates a slot pin table for numSlots resident VRAM slots.
func NewExpertSlotPinTable(numSlots int) *ExpertSlotPinTable {
	if numSlots < 0 {
		numSlots = 0
	}
	return &ExpertSlotPinTable{
		numSlots:     numSlots,
		computePins:  make([]int, numSlots),
		prefetchPins: make([]int, numSlots),
	}
}

// NumSlots returns the number of slots tracked by this table.
func (t *ExpertSlotPinTable) NumSlots() int {
	if t == nil {
		return 0
	}
	return t.numSlots
}

// Pin increments the ref-count for slot on stream and returns the new total ref-count.
func (t *ExpertSlotPinTable) Pin(slot int, stream ExpertRefillStream) (int, error) {
	if t == nil {
		return 0, fmt.Errorf("expert_refill_source: nil pin table")
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	if err := t.checkSlotLocked(slot); err != nil {
		return 0, err
	}
	switch stream {
	case ExpertStreamCompute:
		t.computePins[slot]++
	case ExpertStreamPrefetch:
		t.prefetchPins[slot]++
	default:
		return 0, fmt.Errorf("expert_refill_source: unknown stream %v", stream)
	}
	return t.computePins[slot] + t.prefetchPins[slot], nil
}

// Unpin decrements the ref-count for slot on stream and returns the new total ref-count.
func (t *ExpertSlotPinTable) Unpin(slot int, stream ExpertRefillStream) (int, error) {
	if t == nil {
		return 0, fmt.Errorf("expert_refill_source: nil pin table")
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	if err := t.checkSlotLocked(slot); err != nil {
		return 0, err
	}
	switch stream {
	case ExpertStreamCompute:
		if t.computePins[slot] == 0 {
			return 0, fmt.Errorf("expert_refill_source: slot %d has no compute pin to release", slot)
		}
		t.computePins[slot]--
	case ExpertStreamPrefetch:
		if t.prefetchPins[slot] == 0 {
			return 0, fmt.Errorf("expert_refill_source: slot %d has no prefetch pin to release", slot)
		}
		t.prefetchPins[slot]--
	default:
		return 0, fmt.Errorf("expert_refill_source: unknown stream %v", stream)
	}
	return t.computePins[slot] + t.prefetchPins[slot], nil
}

// TryPinForPrefetch atomically checks that slot has zero active pins on either
// stream and pins it for ExpertStreamPrefetch. If slot is currently pinned by
// an in-flight L compute or prefetch operation, it returns ErrSlotPinnedInFlight.
func (t *ExpertSlotPinTable) TryPinForPrefetch(slot int) error {
	if t == nil {
		return fmt.Errorf("expert_refill_source: nil pin table")
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	if err := t.checkSlotLocked(slot); err != nil {
		return err
	}
	total := t.computePins[slot] + t.prefetchPins[slot]
	if total > 0 {
		return fmt.Errorf("%w: slot %d (compute=%d, prefetch=%d)",
			ErrSlotPinnedInFlight, slot, t.computePins[slot], t.prefetchPins[slot])
	}
	t.prefetchPins[slot]++
	return nil
}

// RefCount returns the total active pin count (compute + prefetch) for slot.
func (t *ExpertSlotPinTable) RefCount(slot int) int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if slot < 0 || slot >= t.numSlots {
		return 0
	}
	return t.computePins[slot] + t.prefetchPins[slot]
}

// StreamRefCount returns the active pin count for slot on the given stream.
func (t *ExpertSlotPinTable) StreamRefCount(slot int, stream ExpertRefillStream) int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if slot < 0 || slot >= t.numSlots {
		return 0
	}
	switch stream {
	case ExpertStreamCompute:
		return t.computePins[slot]
	case ExpertStreamPrefetch:
		return t.prefetchPins[slot]
	default:
		return 0
	}
}

// IsPinned reports whether slot has a non-zero ref-count.
func (t *ExpertSlotPinTable) IsPinned(slot int) bool {
	return t.RefCount(slot) > 0
}

// CanEvict reports whether slot is in range and has ref-count == 0.
func (t *ExpertSlotPinTable) CanEvict(slot int) bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if slot < 0 || slot >= t.numSlots {
		return false
	}
	return t.computePins[slot]+t.prefetchPins[slot] == 0
}

// SelectEvictableSlot returns the first candidate slot with ref-count == 0.
func (t *ExpertSlotPinTable) SelectEvictableSlot(candidates []int) (int, bool) {
	if t == nil {
		return -1, false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	for _, slot := range candidates {
		if slot >= 0 && slot < t.numSlots && t.computePins[slot]+t.prefetchPins[slot] == 0 {
			return slot, true
		}
	}
	return -1, false
}

// Snapshot returns a copy of total ref-counts across all slots.
func (t *ExpertSlotPinTable) Snapshot() []int {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	out := make([]int, t.numSlots)
	for i := 0; i < t.numSlots; i++ {
		out[i] = t.computePins[i] + t.prefetchPins[i]
	}
	return out
}

func (t *ExpertSlotPinTable) checkSlotLocked(slot int) error {
	if slot < 0 || slot >= t.numSlots {
		return fmt.Errorf("expert_refill_source: slot %d out of range [0,%d)", slot, t.numSlots)
	}
	return nil
}
