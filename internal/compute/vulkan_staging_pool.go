package compute

import (
	"errors"
	"fmt"
	"sync"
)

type VulkanQueueFamily struct {
	Index      int  `json:"index"`
	QueueCount int  `json:"queue_count"`
	Compute    bool `json:"compute"`
	Transfer   bool `json:"transfer"`
	Graphics   bool `json:"graphics"`
}

type VulkanTransferQueuePlan struct {
	GFX            string `json:"gfx"`
	ComputeFamily  int    `json:"compute_family"`
	TransferFamily int    `json:"transfer_family"`
	Selected       bool   `json:"selected"`
	Dedicated      bool   `json:"dedicated"`
	FallbackReason string `json:"fallback_reason,omitempty"`
	validation     vulkanTransferQueueValidation
}

type vulkanTransferQueueValidation struct {
	gfx            string
	computeFamily  int
	transferFamily int
	selected       bool
	dedicated      bool
}

func validateTransferQueuePlan(plan VulkanTransferQueuePlan) VulkanTransferQueuePlan {
	plan.validation = vulkanTransferQueueValidation{
		gfx:            plan.GFX,
		computeFamily:  plan.ComputeFamily,
		transferFamily: plan.TransferFamily,
		selected:       plan.Selected,
		dedicated:      plan.Dedicated,
	}
	return plan
}

func (v vulkanTransferQueueValidation) matches(plan VulkanTransferQueuePlan) bool {
	return v == (vulkanTransferQueueValidation{
		gfx:            plan.GFX,
		computeFamily:  plan.ComputeFamily,
		transferFamily: plan.TransferFamily,
		selected:       plan.Selected,
		dedicated:      plan.Dedicated,
	})
}

const (
	vulkanTransferFallbackNoQueueFamilies      = "no_queue_families"
	vulkanTransferFallbackInvalidComputeFamily = "invalid_compute_family"
	vulkanTransferFallbackInvalidQueueFamily   = "invalid_queue_family"
	vulkanTransferFallbackDuplicateQueueFamily = "duplicate_queue_family"
	vulkanTransferFallbackNoDistinctFamily     = "no_distinct_transfer_family"
	vulkanTransferFallbackUnknownArch          = "unknown_arch"
	vulkanTransferFallbackInvalidPlan          = "invalid_transfer_queue_plan"
	vulkanTransferFallbackRebindBusy           = "transfer_queue_rebind_busy"
	vulkanTransferFallbackUnifiedQueue         = "unified_queue"
)

func SelectTransferQueueFamily(gfx string, computeFamily int, families []VulkanQueueFamily) VulkanTransferQueuePlan {
	plan := VulkanTransferQueuePlan{GFX: gfx, ComputeFamily: computeFamily, TransferFamily: -1}
	if computeFamily < 0 {
		plan.FallbackReason = vulkanTransferFallbackInvalidComputeFamily
		return plan
	}
	if len(families) == 0 {
		plan.FallbackReason = vulkanTransferFallbackNoQueueFamilies
		return plan
	}
	seen := make(map[int]struct{}, len(families))
	computeAvailable := false
	for _, f := range families {
		if f.Index < 0 {
			plan.FallbackReason = vulkanTransferFallbackInvalidQueueFamily
			return plan
		}
		if _, ok := seen[f.Index]; ok {
			plan.FallbackReason = vulkanTransferFallbackDuplicateQueueFamily
			return plan
		}
		seen[f.Index] = struct{}{}
		if f.Index == computeFamily && f.QueueCount > 0 && f.Compute {
			computeAvailable = true
		}
	}
	if !computeAvailable {
		plan.FallbackReason = vulkanTransferFallbackInvalidComputeFamily
		return plan
	}
	for _, f := range families {
		if f.QueueCount > 0 && f.Index != computeFamily && f.Transfer && !f.Compute && !f.Graphics {
			plan.TransferFamily = f.Index
			plan.Selected = true
			plan.Dedicated = true
			return validateTransferQueuePlan(plan)
		}
	}
	for _, f := range families {
		if f.QueueCount > 0 && f.Transfer && f.Index != computeFamily {
			plan.TransferFamily = f.Index
			plan.Selected = true
			return validateTransferQueuePlan(plan)
		}
	}
	plan.FallbackReason = vulkanTransferFallbackNoDistinctFamily
	return plan
}

func PlanTransferQueueForArch(gfx string, computeFamily int, families []VulkanQueueFamily) VulkanTransferQueuePlan {
	if _, ok := LookupRowtileArch(gfx); !ok {
		return VulkanTransferQueuePlan{GFX: gfx, ComputeFamily: computeFamily, TransferFamily: -1, FallbackReason: vulkanTransferFallbackUnknownArch}
	}
	return SelectTransferQueueFamily(gfx, computeFamily, families)
}

type StagingSlotState string

const (
	StagingSlotFree         StagingSlotState = "free"
	StagingSlotTransferring StagingSlotState = "transferring"
	StagingSlotReady        StagingSlotState = "ready"
	StagingSlotComputing    StagingSlotState = "computing"
)

type VulkanStagingSlot struct {
	ID          int              `json:"id"`
	State       StagingSlotState `json:"state"`
	Capacity    int64            `json:"capacity"`
	UsedBytes   int64            `json:"used_bytes"`
	Layer       int              `json:"layer"`
	TimelineVal uint64           `json:"timeline_val"`
}

type VulkanStagingPool struct {
	mu          sync.Mutex
	cond        *sync.Cond
	numSlots    int
	slotSize    int64
	align       int64
	slots       []VulkanStagingSlot
	closed      bool
	deviceLost  bool
	totalStaged int64
	transfers   uint64

	transferPlan    VulkanTransferQueuePlan
	hasTransferPlan bool
	lastTimeline    uint64
}

func NewVulkanStagingPool(numSlots int, slotCapacity int64, align int64) (*VulkanStagingPool, error) {
	if numSlots < 2 {
		return nil, fmt.Errorf("%w: staging pool requires at least 2 slots for overlap, got %d", ErrVulkanInvalidGeometry, numSlots)
	}
	if slotCapacity <= 0 {
		return nil, fmt.Errorf("%w: invalid slot capacity %d", ErrVulkanInvalidGeometry, slotCapacity)
	}
	if align < 1 {
		align = 1
	}

	p := &VulkanStagingPool{
		numSlots:     numSlots,
		slotSize:     slotCapacity,
		align:        align,
		slots:        make([]VulkanStagingSlot, numSlots),
		transferPlan: VulkanTransferQueuePlan{TransferFamily: -1},
	}
	p.cond = sync.NewCond(&p.mu)

	for i := 0; i < numSlots; i++ {
		p.slots[i] = VulkanStagingSlot{
			ID:       i,
			State:    StagingSlotFree,
			Capacity: slotCapacity,
			Layer:    -1,
		}
	}
	return p, nil
}

func (p *VulkanStagingPool) NumSlots() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.numSlots
}

func (p *VulkanStagingPool) SlotCapacity() int64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.slotSize
}

func (p *VulkanStagingPool) BindTransferQueue(plan VulkanTransferQueuePlan) VulkanTransferQueuePlan {
	p.mu.Lock()
	defer p.mu.Unlock()
	if plan.Selected && (!plan.validation.matches(plan) || plan.ComputeFamily < 0 || plan.TransferFamily < 0 || plan.TransferFamily == plan.ComputeFamily || plan.FallbackReason != "") {
		return p.rejectedTransferQueuePlanLocked(plan, vulkanTransferFallbackInvalidPlan)
	}

	if plan.Selected && p.hasTransferPlan && sameTransferQueueBinding(p.transferPlan, plan) {
		return p.transferPlan
	}
	if !plan.Selected && !p.hasTransferPlan {
		return normalizeUnselectedTransferQueuePlan(plan)
	}
	if p.hasActiveStagingSlotLocked() {
		return p.rejectedTransferQueuePlanLocked(plan, vulkanTransferFallbackRebindBusy)
	}
	if !plan.Selected {
		plan = normalizeUnselectedTransferQueuePlan(plan)
		p.transferPlan = VulkanTransferQueuePlan{TransferFamily: -1}
		p.hasTransferPlan = false
		p.lastTimeline = 0
		return plan
	}
	p.transferPlan = plan
	p.hasTransferPlan = true
	p.lastTimeline = 0
	return plan
}

func normalizeUnselectedTransferQueuePlan(plan VulkanTransferQueuePlan) VulkanTransferQueuePlan {
	if plan.FallbackReason == "" {
		plan.FallbackReason = vulkanTransferFallbackUnifiedQueue
	}
	plan.TransferFamily = -1
	plan.Selected = false
	plan.Dedicated = false
	return plan
}

func (p *VulkanStagingPool) rejectedTransferQueuePlanLocked(plan VulkanTransferQueuePlan, reason string) VulkanTransferQueuePlan {
	if p.hasTransferPlan {
		retained := p.transferPlan
		retained.FallbackReason = reason
		return retained
	}
	plan.FallbackReason = reason
	return normalizeUnselectedTransferQueuePlan(plan)
}

func sameTransferQueueBinding(a, b VulkanTransferQueuePlan) bool {
	return a.GFX == b.GFX && a.ComputeFamily == b.ComputeFamily && a.TransferFamily == b.TransferFamily && a.Dedicated == b.Dedicated
}

func (p *VulkanStagingPool) hasActiveStagingSlotLocked() bool {
	for i := range p.slots {
		if p.slots[i].State != StagingSlotFree {
			return true
		}
	}
	return false
}

func (p *VulkanStagingPool) TransferQueuePlan() (VulkanTransferQueuePlan, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.transferPlan, p.hasTransferPlan
}

func (p *VulkanStagingPool) TransferOverlapped() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.hasTransferPlan && p.transferPlan.Selected && p.transferPlan.TransferFamily >= 0 && p.transferPlan.TransferFamily != p.transferPlan.ComputeFamily
}

func (p *VulkanStagingPool) AcquireSlot(layer int, bytes int64) (*VulkanStagingSlot, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.deviceLost {
		return nil, ErrVulkanDeviceLost
	}
	if p.closed {
		return nil, errors.New("compute: staging pool is closed")
	}
	if bytes <= 0 {
		return nil, fmt.Errorf("%w: transfer size must be positive (%d)", ErrVulkanInvalidGeometry, bytes)
	}
	if bytes > p.slotSize {
		return nil, fmt.Errorf("%w: requested %d bytes exceeds slot capacity %d", ErrVulkanResourceExhausted, bytes, p.slotSize)
	}

	for {
		if p.deviceLost {
			return nil, ErrVulkanDeviceLost
		}
		if p.closed {
			return nil, errors.New("compute: staging pool closed while waiting")
		}

		for i := 0; i < p.numSlots; i++ {
			if p.slots[i].State == StagingSlotFree {
				p.slots[i].State = StagingSlotTransferring
				p.slots[i].Layer = layer
				p.slots[i].UsedBytes = bytes
				p.totalStaged += bytes
				p.transfers++
				slotCopy := p.slots[i]
				return &slotCopy, nil
			}
		}

		p.cond.Wait()
	}
}

func (p *VulkanStagingPool) TryAcquireSlot(layer int, bytes int64) (*VulkanStagingSlot, bool, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.deviceLost {
		return nil, false, ErrVulkanDeviceLost
	}
	if p.closed {
		return nil, false, errors.New("compute: staging pool is closed")
	}
	if bytes <= 0 {
		return nil, false, fmt.Errorf("%w: transfer size must be positive (%d)", ErrVulkanInvalidGeometry, bytes)
	}
	if bytes > p.slotSize {
		return nil, false, fmt.Errorf("%w: requested %d bytes exceeds slot capacity %d", ErrVulkanResourceExhausted, bytes, p.slotSize)
	}

	for i := 0; i < p.numSlots; i++ {
		if p.slots[i].State == StagingSlotFree {
			p.slots[i].State = StagingSlotTransferring
			p.slots[i].Layer = layer
			p.slots[i].UsedBytes = bytes
			p.totalStaged += bytes
			p.transfers++
			slotCopy := p.slots[i]
			return &slotCopy, true, nil
		}
	}
	return nil, false, nil
}

func (p *VulkanStagingPool) MarkTransferComplete(slotID int, timeline uint64) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.deviceLost {
		return ErrVulkanDeviceLost
	}
	if slotID < 0 || slotID >= p.numSlots {
		return fmt.Errorf("%w: invalid slot id %d", ErrVulkanInvalidGeometry, slotID)
	}
	slot := &p.slots[slotID]
	if slot.State != StagingSlotTransferring {
		return fmt.Errorf("compute: slot %d in state %s cannot transition to ready", slotID, slot.State)
	}

	if p.hasTransferPlan && timeline <= p.lastTimeline {
		return fmt.Errorf("%w: transfer timeline %d not strictly greater than last %d", ErrVulkanInvalidGeometry, timeline, p.lastTimeline)
	}

	slot.State = StagingSlotReady
	slot.TimelineVal = timeline
	if p.hasTransferPlan {
		p.lastTimeline = timeline
	}
	return nil
}

func (p *VulkanStagingPool) AcquireForCompute(slotID int) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.deviceLost {
		return ErrVulkanDeviceLost
	}
	if slotID < 0 || slotID >= p.numSlots {
		return fmt.Errorf("%w: invalid slot id %d", ErrVulkanInvalidGeometry, slotID)
	}
	slot := &p.slots[slotID]
	if slot.State != StagingSlotReady {
		return fmt.Errorf("compute: slot %d in state %s cannot transition to computing", slotID, slot.State)
	}

	slot.State = StagingSlotComputing
	return nil
}

func (p *VulkanStagingPool) ReleaseCompute(slotID int) error {
	p.mu.Lock()
	defer p.mu.Unlock()

	if p.deviceLost {
		return ErrVulkanDeviceLost
	}
	if slotID < 0 || slotID >= p.numSlots {
		return fmt.Errorf("%w: invalid slot id %d", ErrVulkanInvalidGeometry, slotID)
	}
	slot := &p.slots[slotID]
	if slot.State != StagingSlotComputing {
		return fmt.Errorf("compute: slot %d in state %s cannot be released", slotID, slot.State)
	}

	slot.State = StagingSlotFree
	slot.UsedBytes = 0
	slot.Layer = -1
	p.cond.Signal()
	return nil
}

func (p *VulkanStagingPool) ActiveCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	count := 0
	for _, s := range p.slots {
		if s.State != StagingSlotFree {
			count++
		}
	}
	return count
}

func (p *VulkanStagingPool) TotalStaged() int64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.totalStaged
}

func (p *VulkanStagingPool) Transfers() uint64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.transfers
}

func (p *VulkanStagingPool) Slot(slotID int) (VulkanStagingSlot, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if slotID < 0 || slotID >= p.numSlots {
		return VulkanStagingSlot{}, fmt.Errorf("%w: invalid slot id %d", ErrVulkanInvalidGeometry, slotID)
	}
	return p.slots[slotID], nil
}

func (p *VulkanStagingPool) Close() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.closed = true
	for i := range p.slots {
		p.slots[i].State = StagingSlotFree
		p.slots[i].UsedBytes = 0
		p.slots[i].Layer = -1
	}
	p.cond.Broadcast()
}

func (p *VulkanStagingPool) OnDeviceLost() error {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.deviceLost = true
	p.closed = true
	for i := range p.slots {
		p.slots[i].State = StagingSlotFree
	}
	p.cond.Broadcast()
	return ErrVulkanDeviceLost
}

func (p *VulkanStagingPool) OverlapSchedule(stages []OverlapStage) OverlapResult {
	return AsyncOverlap(stages)
}
