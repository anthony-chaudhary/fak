package model

import (
	"sync"
	"time"
)

func (t *q8Tensor) bytes() int64 {
	if t == nil {
		return 0
	}
	return int64(len(t.q)) + 4*int64(len(t.d))
}

func (m *Model) q8DecodeStreamBytes() int64 {
	var n int64
	if m.q8layers != nil {
		for l := range m.q8layers {
			ql := &m.q8layers[l]
			n += ql.qProj.bytes() + ql.kProj.bytes() + ql.vProj.bytes() + ql.oProj.bytes()
			n += ql.gateProj.bytes() + ql.upProj.bytes() + ql.downProj.bytes()
		}
	}
	if m.q8head != nil {
		n += m.q8head.bytes()
	}
	return n
}

type DecodeRoofline struct {
	StreamBytes  int64   `json:"stream_bytes"`              // Q8 weight bytes per decode token
	PerTokenMS   float64 `json:"per_token_ms"`              // measured (best-of-reps) decode latency
	TokPerSec    float64 `json:"tok_per_sec"`               // 1000 / PerTokenMS
	AchievedGBps float64 `json:"achieved_gbps"`             // StreamBytes / (PerTokenMS/1000)
	CeilingGBps  float64 `json:"stream_ceiling_gbps"`       // MeasureMemBandwidthGBps
	BWUtilPct    float64 `json:"bandwidth_utilization_pct"` // 100 * Achieved / Ceiling
}

func (m *Model) DecodeRooflineFor(perTokenMS float64) DecodeRoofline {
	bytes := m.q8DecodeStreamBytes()
	r := DecodeRoofline{StreamBytes: bytes, PerTokenMS: perTokenMS}
	if perTokenMS > 0 {
		r.TokPerSec = 1000.0 / perTokenMS
		r.AchievedGBps = float64(bytes) / (perTokenMS / 1e3) / 1e9
	}
	r.CeilingGBps = measureAggregateStreamGBps(int(bytes), currentWorkerCount())
	if r.CeilingGBps > 0 {
		r.BWUtilPct = 100 * r.AchievedGBps / r.CeilingGBps
	}
	return r
}

func measureAggregateStreamGBps(modelBytes, workers int) float64 {
	if workers < 1 {
		workers = 1
	}
	nPer := modelBytes / 4 / 3 / workers // three f32 buffers per worker ~ one model's traffic
	if nPer < 1<<18 {
		nPer = 1 << 18
	}
	a := make([][]float32, workers)
	b := make([][]float32, workers)
	c := make([][]float32, workers)
	for k := 0; k < workers; k++ {
		a[k] = make([]float32, nPer)
		b[k] = make([]float32, nPer)
		c[k] = make([]float32, nPer)
		for i := 0; i < nPer; i++ {
			b[k][i] = float32(i % 7)
			c[k][i] = float32(i % 5)
		}
	}
	const scalar = 3.0
	run := func() {
		var wg sync.WaitGroup
		for k := 0; k < workers; k++ {
			wg.Add(1)
			go func(ak, bk, ck []float32) {
				defer wg.Done()
				for i := range ak {
					ak[i] = bk[i] + scalar*ck[i]
				}
			}(a[k], b[k], c[k])
		}
		wg.Wait()
	}
	run() // warm
	best := 0.0
	for rep := 0; rep < 5; rep++ {
		t := time.Now()
		run()
		secs := time.Since(t).Seconds()
		if secs <= 0 {
			continue
		}
		gbps := float64(12*nPer*workers) / secs / 1e9 // triad touches 12 bytes/elem
		if gbps > best {
			best = gbps
		}
	}
	return best
}
