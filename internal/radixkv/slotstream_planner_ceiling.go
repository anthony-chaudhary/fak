package radixkv

const (
	slotstreamWorkingSetReserve = 2 << 30
	slotstreamMinRAMReserve     = 3 << 29 // 1.5 GiB
	slotstreamUsefulCeilingKnee = 33 << 30
)

// UnifiedCeilingInput describes unified-memory host limits for admission planning.
type UnifiedCeilingInput struct {
	TotalRAMBytes          uint64
	RecommendedWorkingSet  uint64
	SharePercent           uint64 // defaults to 70 when 0
	AvailabilitySlackBytes uint64
}

// UnifiedCeilingResult reports the computed admission ceiling and knee cap.
type UnifiedCeilingResult struct {
	HardCeilingBytes uint64
	ShareBudgetBytes uint64
	AdmittedBytes    uint64
	CappedByKnee     bool
}

// ComputeUnifiedPlannerCeiling computes min(workingSet - 2 GiB, RAM - max(1.5 GiB, 5% RAM)),
// applies the RAM share (default 70%) and availability slack, and caps at the 33 GiB knee.
func ComputeUnifiedPlannerCeiling(in UnifiedCeilingInput) UnifiedCeilingResult {
	var wsCap uint64
	if in.RecommendedWorkingSet > slotstreamWorkingSetReserve {
		wsCap = in.RecommendedWorkingSet - slotstreamWorkingSetReserve
	}

	fivePct := in.TotalRAMBytes / 20
	ramReserve := max(uint64(slotstreamMinRAMReserve), fivePct)
	var ramCap uint64
	if in.TotalRAMBytes > ramReserve {
		ramCap = in.TotalRAMBytes - ramReserve
	}

	hard := min(wsCap, ramCap)
	sharePct := in.SharePercent
	if sharePct == 0 {
		sharePct = 70
	}
	shareBudget := (in.TotalRAMBytes * sharePct) / 100
	admitted := min(hard, shareBudget)
	if admitted > in.AvailabilitySlackBytes {
		admitted -= in.AvailabilitySlackBytes
	} else {
		admitted = 0
	}

	capped := false
	if admitted > slotstreamUsefulCeilingKnee {
		admitted = slotstreamUsefulCeilingKnee
		capped = true
	}
	return UnifiedCeilingResult{
		HardCeilingBytes: hard,
		ShareBudgetBytes: shareBudget,
		AdmittedBytes:    admitted,
		CappedByKnee:     capped,
	}
}
