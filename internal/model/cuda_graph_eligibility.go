package model

import "github.com/anthony-chaudhary/fak/internal/compute"

const (
	CUDAGraphEligible         = "eligible"
	CUDAGraphNoCaptureBackend = "backend-has-no-graph-capture"
)

func cudaGraphCaptureEligible(cfg Config, be compute.Backend) (bool, string) {
	if _, ok := be.(graphBackend); !ok {
		return false, CUDAGraphNoCaptureBackend
	}
	if cfg.IsQwen35Hybrid() {
		return qwen35HybridGraphEligible(cfg, be)
	}
	return true, CUDAGraphEligible
}

func (s *Session) cudaGraphCaptureReady(isSplit bool) bool {
	if s == nil || s.M == nil || s.halClosed || s.halFailure != nil || s.captureTargetHidden || isSplit {
		return false
	}
	if ok, _ := cudaGraphCaptureEligible(s.M.Cfg, s.Backend); !ok {
		return false
	}
	if s.halKV == nil {
		return false
	}
	if fixed, ok := s.halKV.(interface{ GraphCaptureReady() bool }); ok && !fixed.GraphCaptureReady() {
		return false
	}
	if cfg := s.M.Cfg; cfg.IsQwen35Hybrid() {
		if cfg.HasQSASparseAttn() && s.halKV.Len()+1 >= compute.QSADynamicGatingThreshold {
			return false
		}
		return s.qwen35HAL.graphCaptureReady(cfg)
	}
	return true
}

type CUDAGraphKVSizing struct {
	Eligible bool
	Reason   string
	KVRows   int
	Prealloc compute.GraphKVPrealloc
}

func CUDAGraphKVSizingFor(cfg Config, be compute.Backend, graphOn bool, positions int, free int64) CUDAGraphKVSizing {
	eligible, reason := cudaGraphCaptureEligible(cfg, be)
	kc := halKVConfig(cfg)
	kc.GraphCapture = eligible
	return CUDAGraphKVSizing{
		Eligible: eligible,
		Reason:   reason,
		KVRows:   kc.NumLayers,
		Prealloc: compute.GraphKVPreallocFor(graphOn, kc, positions, free),
	}
}
