package model

import (
	"fmt"
	"math/rand"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type V41ExpertCacheShape struct {
	Layers     int
	Experts    int
	TopK       int
	MoeInter   int
	HiddenSize int
}

func V41ExpertCacheShapeDefault() V41ExpertCacheShape {
	return V41ExpertCacheShape{
		Layers:     40, // DeepSeekV41AttentionGeometry.NumLayers, asserted by V4.1 admission
		Experts:    V41RouterExperts,
		TopK:       V41RouterTopK,
		MoeInter:   V41RouterMoEWidth,
		HiddenSize: 5120, // DeepSeekV41AttentionGeometry.HiddenSize, asserted by V4.1 admission
	}
}

type ExpertCacheTraceOptions struct {
	// Shape is the routed geometry the trace is drawn at; the zero value takes V41ExpertCacheShapeDefault().
	Shape V41ExpertCacheShape
	// Seed is the PRNG seed; the same seed reproduces the same trace.
	Seed int64
	// Tokens is the number of decode steps simulated; each contributes Shape.Layers * Shape.TopK events.
	Tokens       int
	HotSetSize   int
	ZipfExponent float64
	ExpertBytes  int64
}

type ExpertCacheTraceEvent struct {
	Layer       int
	Expert      int
	WeightBytes int64
}

type ExpertCacheTrace struct {
	Shape  V41ExpertCacheShape
	Seed   int64
	Tokens int
	Events []ExpertCacheTraceEvent
}

func GenerateV41ExpertCacheTrace(opts ExpertCacheTraceOptions) (ExpertCacheTrace, error) {
	if opts.Shape == (V41ExpertCacheShape{}) {
		opts.Shape = V41ExpertCacheShapeDefault()
	}
	shape := opts.Shape
	if shape.Layers <= 0 || shape.Experts <= 0 || shape.TopK <= 0 {
		return ExpertCacheTrace{}, fmt.Errorf("expert cache trace: non-positive shape %+v", shape)
	}
	if shape.TopK > shape.Experts {
		return ExpertCacheTrace{}, fmt.Errorf("expert cache trace: top_k %d exceeds experts %d", shape.TopK, shape.Experts)
	}
	if opts.Tokens <= 0 {
		return ExpertCacheTrace{}, fmt.Errorf("expert cache trace: tokens must be positive, got %d", opts.Tokens)
	}
	if opts.ExpertBytes <= 0 {
		return ExpertCacheTrace{}, fmt.Errorf("expert cache trace: expert bytes must be positive, got %d", opts.ExpertBytes)
	}

	hotSet := opts.HotSetSize
	if hotSet <= 0 || hotSet > shape.Experts {
		hotSet = shape.Experts
	}
	rng := rand.New(rand.NewSource(opts.Seed))
	var zipf *rand.Zipf
	if opts.ZipfExponent > 0 && hotSet < shape.Experts {
		zipf = rand.NewZipf(rng, opts.ZipfExponent, 1, uint64(hotSet-1))
	}
	// Shares rng so the seed governs the uniform case too, keeping the draw branch single-sourced.
	uniform := rng

	events := make([]ExpertCacheTraceEvent, 0, opts.Tokens*shape.Layers*shape.TopK)
	dedupRange := shape.Experts
	if zipf != nil {
		dedupRange = hotSet
		if dedupRange < shape.TopK {
			dedupRange = shape.TopK
		}
	}
	for token := 0; token < opts.Tokens; token++ {
		for layer := 0; layer < shape.Layers; layer++ {
			seen := make(map[int]bool, shape.TopK)
			for pick := 0; pick < shape.TopK; pick++ {
				var expert int
				if zipf != nil {
					expert = int(zipf.Uint64())
				} else {
					expert = uniform.Intn(shape.Experts)
				}
				for seen[expert] {
					expert = (expert + 1) % dedupRange
				}
				seen[expert] = true
				events = append(events, ExpertCacheTraceEvent{
					Layer:       layer,
					Expert:      expert,
					WeightBytes: opts.ExpertBytes,
				})
			}
		}
	}
	return ExpertCacheTrace{Shape: shape, Seed: opts.Seed, Tokens: opts.Tokens, Events: events}, nil
}

type ExpertCacheReplayResult struct {
	// RingByteCap is the budget the replay ran under.
	RingByteCap int64
	// HitCount is r.hit  -  touches served from the resident tier.
	HitCount int64
	// MissCount is r.pageIn  -  touches that admitted a cold weight.
	MissCount int64
	// Evictions is r.evict  -  LRU page-outs made to stay within budget.
	Evictions int64
	// Refusals is r.refused  -  touches the budget could not admit at all.
	Refusals int64
	// Lookups is r.lookups; HitCount+MissCount+Refusals == Lookups.
	Lookups       int64
	BytesReadDRAM int64
	// BytesReadNVMe is the streamed-tier bytes a miss moved: r.pageInBytes, the ring's own upload-byte tally.
	BytesReadNVMe     int64
	BytesRefused      int64
	PeakResidentBytes int64
}

func ReplayExpertCacheTrace(trace ExpertCacheTrace, ringByteCap int64) (ExpertCacheReplayResult, error) {
	if ringByteCap <= 0 {
		return ExpertCacheReplayResult{}, fmt.Errorf("expert cache replay: ring byte cap must be positive, got %d", ringByteCap)
	}
	if len(trace.Events) == 0 {
		return ExpertCacheReplayResult{}, fmt.Errorf("expert cache replay: empty trace")
	}
	ring := newPagedRing(nil, ringByteCap)
	var dramBytes, nvmeBytes, refusedBytes, totalBytes int64
	var hits, misses, refusals int64
	for _, ev := range trace.Events {
		if ev.WeightBytes <= 0 {
			return ExpertCacheReplayResult{}, fmt.Errorf("expert cache replay: event weight bytes must be positive, got %d", ev.WeightBytes)
		}
		totalBytes += ev.WeightBytes
		name := expertName(ev.Layer, ev.Expert, "gate_proj.weight")
		beforeHit, beforePageIn, beforeRefused := ring.hit, ring.pageIn, ring.refused
		ring.stage(name, func() compute.Tensor {
			return compute.NewF32(compute.Default(), []int{1, 1}, []float32{1})
		}, compute.F32, ev.WeightBytes, false)
		switch {
		case ring.hit > beforeHit:
			hits++
			dramBytes += ev.WeightBytes
		case ring.pageIn > beforePageIn:
			misses++
			nvmeBytes += ev.WeightBytes
		case ring.refused > beforeRefused:
			refusals++
			refusedBytes += ev.WeightBytes
		default:
			return ExpertCacheReplayResult{}, fmt.Errorf("expert cache replay: event for layer %d expert %d changed no ring counter", ev.Layer, ev.Expert)
		}
	}
	if int64(ring.hit) != hits || int64(ring.pageIn) != misses || int64(ring.refused) != refusals {
		return ExpertCacheReplayResult{}, fmt.Errorf("expert cache replay: ring counters (%d hits, %d page-ins, %d refused) diverged from per-event tally (%d/%d/%d)", ring.hit, ring.pageIn, ring.refused, hits, misses, refusals)
	}
	if got, want := dramBytes+nvmeBytes+refusedBytes, totalBytes; got != want {
		// Every event is booked to exactly one tier, so this holds for ANY per-event sizes.
		return ExpertCacheReplayResult{}, fmt.Errorf("expert cache replay: tier bytes %d+%d+%d=%d != trace total %d", dramBytes, nvmeBytes, refusedBytes, got, want)
	}
	if nvmeBytes != ring.pageInBytes {
		return ExpertCacheReplayResult{}, fmt.Errorf("expert cache replay: streamed bytes %d != ring pageInBytes %d", nvmeBytes, ring.pageInBytes)
	}

	return ExpertCacheReplayResult{
		RingByteCap:       ringByteCap,
		HitCount:          hits,
		MissCount:         misses,
		Evictions:         int64(ring.evict),
		Refusals:          refusals,
		Lookups:           int64(ring.lookups),
		BytesReadDRAM:     dramBytes,
		BytesReadNVMe:     nvmeBytes,
		BytesRefused:      refusedBytes,
		PeakResidentBytes: ring.peakUsed(),
	}, nil
}

func BuildExpertCacheReceipt(shape V41ExpertCacheShape, res ExpertCacheReplayResult) ExpertCacheReceipt {
	rate, known := ExpertCacheHitRate(res.HitCount, res.MissCount)
	return ExpertCacheReceipt{
		Schema:            ExpertCacheReceiptSchema,
		Measurement:       ExpertCacheMeasurementSimulated,
		ModelID:           DeepSeekV41FlashModelID,
		Arch:              "deepseek_v41_text",
		Precision:         "fp4",
		Quant:             "native-fp4",
		Layers:            shape.Layers,
		Experts:           shape.Experts,
		TopK:              shape.TopK,
		MoeInter:          shape.MoeInter,
		RingByteCap:       res.RingByteCap,
		HitCount:          res.HitCount,
		MissCount:         res.MissCount,
		HitRate:           rate,
		HitRateKnown:      known,
		BytesReadDRAM:     res.BytesReadDRAM,
		BytesReadNVMe:     res.BytesReadNVMe,
		BytesRefused:      res.BytesRefused,
		PrefillToksPerSec: 0, // unmeasured: no clock, no GEMM (see doc above)
		DecodeToksPerSec:  0, // unmeasured
		TTFTMillis:        0, // unmeasured
		PeakMemoryBytes:   res.PeakResidentBytes,
	}
}
