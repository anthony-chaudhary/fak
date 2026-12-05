package model

import (
	"fmt"
	"math"
	"slices"
)

// MoEMissCandidate represents an activated expert that missed the device ring cache.
type MoEMissCandidate struct {
	// ExpertID is the model's global or layer-local expert ordinal.
	ExpertID int
	Recency  int64
}

// MoEBandwidthProfile defines the measured hardware transfer and execution rates.
type MoEBandwidthProfile struct {
	// PCIeBandwidthBytesPerSec is the measured DMA transfer throughput over PCIe (e.g. 24e9 for 24 GB/s).
	PCIeBandwidthBytesPerSec float64
	// CPUBandwidthBytesPerSec is the effective host memory bandwidth or CPU GEMV throughput (e.g. 60e9 for 60 GB/s).
	CPUBandwidthBytesPerSec float64
	// ExpertSizeBytes is the size in bytes of one routed expert's weights.
	ExpertSizeBytes int64
	// GPUComputeLatencySecPerExpert is the execution latency on GPU once weights arrive (default 0).
	GPUComputeLatencySecPerExpert float64
	HostCPUEnabled                bool
}

// Validate checks that profile parameters are sane and non-negative.
func (p MoEBandwidthProfile) Validate() error {
	if p.PCIeBandwidthBytesPerSec < 0 {
		return fmt.Errorf("model: PCIeBandwidthBytesPerSec = %g, want >= 0", p.PCIeBandwidthBytesPerSec)
	}
	if p.CPUBandwidthBytesPerSec < 0 {
		return fmt.Errorf("model: CPUBandwidthBytesPerSec = %g, want >= 0", p.CPUBandwidthBytesPerSec)
	}
	if p.ExpertSizeBytes < 0 {
		return fmt.Errorf("model: ExpertSizeBytes = %d, want >= 0", p.ExpertSizeBytes)
	}
	if p.GPUComputeLatencySecPerExpert < 0 {
		return fmt.Errorf("model: GPUComputeLatencySecPerExpert = %g, want >= 0", p.GPUComputeLatencySecPerExpert)
	}
	return nil
}

// MoEPartitionSplit represents the optimal integer division of missing experts.
type MoEPartitionSplit struct {
	// PCIeExperts are the experts assigned to PCIe streaming to device.
	PCIeExperts []MoEMissCandidate
	// CPUExperts are the experts assigned to concurrent host CPU execution.
	CPUExperts []MoEMissCandidate
	// EstimatedPCIeTimeSec is the estimated duration for PCIe transfer + compute.
	EstimatedPCIeTimeSec float64
	// EstimatedCPUTimeSec is the estimated duration for host CPU compute.
	EstimatedCPUTimeSec float64
	// CompletionTimeSec is max(EstimatedPCIeTimeSec, EstimatedCPUTimeSec).
	CompletionTimeSec float64
	// SkewSec is |EstimatedPCIeTimeSec - EstimatedCPUTimeSec|.
	SkewSec float64
	// QStar is the continuous optimal PCIe fraction: PCIe_BW / (PCIe_BW + CPU_BW).
	QStar float64
}

func OptimalMissPartitionRatio(pcieBW, cpuBW float64) float64 {
	if pcieBW <= 0 && cpuBW <= 0 {
		return 1.0 // fallback to PCIe
	}
	if pcieBW <= 0 {
		return 0.0 // PCIe unavailable, route to CPU
	}
	if cpuBW <= 0 {
		return 1.0 // CPU unavailable, route to PCIe
	}
	return pcieBW / (pcieBW + cpuBW)
}

// EstimateChannelTimes computes the execution times for a given partition of counts.
func (p MoEBandwidthProfile) EstimateChannelTimes(pcieCount, cpuCount int) (pcieTime, cpuTime float64) {
	if pcieCount > 0 && p.PCIeBandwidthBytesPerSec > 0 && p.ExpertSizeBytes > 0 {
		transfer := (float64(pcieCount) * float64(p.ExpertSizeBytes)) / p.PCIeBandwidthBytesPerSec
		compute := float64(pcieCount) * p.GPUComputeLatencySecPerExpert
		pcieTime = transfer + compute
	} else if pcieCount > 0 {
		pcieTime = math.Inf(1)
	}

	if cpuCount > 0 && p.CPUBandwidthBytesPerSec > 0 && p.ExpertSizeBytes > 0 {
		cpuTime = (float64(cpuCount) * float64(p.ExpertSizeBytes)) / p.CPUBandwidthBytesPerSec
	} else if cpuCount > 0 {
		cpuTime = math.Inf(1)
	}

	return pcieTime, cpuTime
}

func SolveBandwidthPartition(profile MoEBandwidthProfile, misses []MoEMissCandidate) (MoEPartitionSplit, error) {
	if err := profile.Validate(); err != nil {
		return MoEPartitionSplit{}, err
	}

	n := len(misses)
	if n == 0 {
		return MoEPartitionSplit{
			PCIeExperts: []MoEMissCandidate{},
			CPUExperts:  []MoEMissCandidate{},
			QStar:       OptimalMissPartitionRatio(profile.PCIeBandwidthBytesPerSec, profile.CPUBandwidthBytesPerSec),
		}, nil
	}

	// Deterministically sort misses by Recency descending; tie-break on ExpertID ascending.
	sortedMisses := make([]MoEMissCandidate, n)
	copy(sortedMisses, misses)
	slices.SortFunc(sortedMisses, func(a, b MoEMissCandidate) int {
		if a.Recency != b.Recency {
			if a.Recency > b.Recency {
				return -1
			}
			return 1
		}
		if a.ExpertID < b.ExpertID {
			return -1
		} else if a.ExpertID > b.ExpertID {
			return 1
		}
		return 0
	})

	qStar := OptimalMissPartitionRatio(profile.PCIeBandwidthBytesPerSec, profile.CPUBandwidthBytesPerSec)

	if !profile.HostCPUEnabled || profile.CPUBandwidthBytesPerSec <= 0 {
		pTime, cTime := profile.EstimateChannelTimes(n, 0)
		return MoEPartitionSplit{
			PCIeExperts:          sortedMisses,
			CPUExperts:           []MoEMissCandidate{},
			EstimatedPCIeTimeSec: pTime,
			EstimatedCPUTimeSec:  cTime,
			CompletionTimeSec:    pTime,
			SkewSec:              pTime,
			QStar:                qStar,
		}, nil
	}

	// If PCIe bandwidth is 0 or unavailable, all misses go to CPU.
	if profile.PCIeBandwidthBytesPerSec <= 0 {
		pTime, cTime := profile.EstimateChannelTimes(0, n)
		return MoEPartitionSplit{
			PCIeExperts:          []MoEMissCandidate{},
			CPUExperts:           sortedMisses,
			EstimatedPCIeTimeSec: pTime,
			EstimatedCPUTimeSec:  cTime,
			CompletionTimeSec:    cTime,
			SkewSec:              cTime,
			QStar:                qStar,
		}, nil
	}

	// Evaluate all integer partitions m in [0, n] to find the minimum max(T_pcie, T_cpu).
	bestM := 0
	bestMaxTime := math.Inf(1)
	bestSkew := math.Inf(1)
	bestPTime := 0.0
	bestCTime := 0.0

	for m := 0; m <= n; m++ {
		pTime, cTime := profile.EstimateChannelTimes(m, n-m)
		maxTime := math.Max(pTime, cTime)
		skew := math.Abs(pTime - cTime)

		if maxTime < bestMaxTime || (math.Abs(maxTime-bestMaxTime) < 1e-12 && skew < bestSkew) {
			bestM = m
			bestMaxTime = maxTime
			bestSkew = skew
			bestPTime = pTime
			bestCTime = cTime
		}
	}

	return MoEPartitionSplit{
		PCIeExperts:          sortedMisses[:bestM],
		CPUExperts:           sortedMisses[bestM:],
		EstimatedPCIeTimeSec: bestPTime,
		EstimatedCPUTimeSec:  bestCTime,
		CompletionTimeSec:    bestMaxTime,
		SkewSec:              bestSkew,
		QStar:                qStar,
	}, nil
}
