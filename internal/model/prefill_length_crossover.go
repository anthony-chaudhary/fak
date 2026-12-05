package model

import "github.com/anthony-chaudhary/fak/internal/cacheprice"

type PrefillPlacementInputs struct {
	PrefillTokens     int
	Batch             int
	HostPerToken      int
	DevicePerToken    int
	StagingOverhead   int
	InjectedCrossover int
}

type PrefillPlacementChoice struct {
	StageToDevice   bool
	CrossoverTokens int
	EverStages      bool
	FromInjected    bool
	TotalTokens     int
}

func ChoosePrefillPlacement(in PrefillPlacementInputs) PrefillPlacementChoice {
	batch := in.Batch
	if batch <= 0 {
		batch = 1
	}
	total := 0
	if in.PrefillTokens > 0 {
		total = in.PrefillTokens * batch
	}

	crossover, everStages, fromInjected := resolvePrefillCrossover(in)

	choice := PrefillPlacementChoice{
		CrossoverTokens: crossover,
		EverStages:      everStages,
		FromInjected:    fromInjected,
		TotalTokens:     total,
	}
	// Fail closed: nothing to prefill, or no length ever favors the device -> host-hybrid.
	if total <= 0 || !everStages {
		choice.StageToDevice = false
		return choice
	}
	// At or above the crossover stages to the device; below stays host-hybrid.
	choice.StageToDevice = total >= crossover
	return choice
}

func resolvePrefillCrossover(in PrefillPlacementInputs) (crossover int, everStages, fromInjected bool) {
	if in.InjectedCrossover > 0 {
		return in.InjectedCrossover, true, true
	}
	breakEven, ok := cacheprice.TransferBreakEvenLength(in.StagingOverhead, in.HostPerToken, in.DevicePerToken)
	if !ok {
		return 0, false, false
	}
	return breakEven, true, false
}
