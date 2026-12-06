package agent

import (
	"fmt"
	"os"
	"strconv"
	"time"
)

// batchStepHealthEnv tunes the batched->serial degradation margin, in
// thousandths (1250 = a batched step may cost up to 1.25x the per-token floor
// before it counts as a violation). 0 disables the policy; unset keeps the
// default margin.
const batchStepHealthEnv = "FAK_INKERNEL_BATCH_HEALTH_MARGIN"

// batchStepProbeEvery is the batched-step cadence at which the cohort runs one
// serial probe step to refresh the per-token floor. Without probes, a floor
// seeded by a backlog-inflated first step would never be corrected (the
// inflated budget would let a collapsing batched path run forever).
const batchStepProbeEvery = 8

// batchStepSeedSamples is the floor calibration window: while it is open the
// floor folds as the MAX of the samples, and the MIN ratchet takes over after.
// A single seed sample is unreliable in both directions: a serve warmup can
// produce a micro-forward (measured on the q2kxl H200 route: a 337us 1-lane
// serial step seeding a garbage-low floor that would force every cell to
// serial forever, because the MIN ratchet cannot move the floor up), and the
// first step of a busy episode can queue behind the shared stream's backlog
// (measured 2.84s wall for 8 lanes - a garbage-high seed that probes must
// correct). The calibration MAX bounds the low side; the MIN ratchet bounds
// the high side. Eight samples instead of three: the typed witness on the
// q2kxl re-run showed the 3-sample window closing on warmup-class
// micro-forwards (seeds 6.1us/17.9us observed) before real decode work
// arrived, forcing false degradation; eight samples span the probe cadence
// so real serial evidence folds in before the window arms the violation
// budget. While the window is open, batched violations are suppressed
// (observeBatched) - a violation against an uncalibrated floor is noise, not
// evidence.
const batchStepSeedSamples = 8

// batchHealthDiagEnabled gates the typed policy-transition lines
// (fak_batch_health ...) used by the q2kxl concurrency-collapse investigation.
// Off by default; FAK_BATCH_DIAG=1 turns it on. Pure observation: no behavior change.
var batchHealthDiagEnabled = os.Getenv("FAK_BATCH_DIAG") == "1"

// batchStepHealth guards the cohort decode loop against a batched forward that
// underperforms the per-token decode-step floor. Measured on h200-test-node
// (q2kxl rank-1): a fresh serve batches well at C<=4 (aggregate 35-41 tok/s)
// while C=8 inflates the batched step ~5x and an aged pool collapses every
// cell (aggregate decode 25.3 -> 0.9 tok/s from C=1 to C=16). The policy keeps
// a planner-level per-token floor - a ratcheting MIN over timed serial steps
// AND healthy batched steps, both folded as wall/lanes - and degrades the
// episode to serial steps after two consecutive batched steps whose per-token
// cost exceeds floor x margin. Serial probes alone would ratchet the floor
// HIGH: in a mixed prefill+decode stream every probe queues behind the shared
// CUDA stream's backlog (measured 2.84s wall for 8 lanes), so healthy low-lane
// batched steps co-feed the floor and the MIN rejects the polluted samples.
// Degradation is correctness-neutral: the serial driver is bit-for-bit
// identical per lane (the same contract StepBatchActive pins), so only the
// wall time changes - a collapsing batched path becomes the proven serial
// floor instead of a collapse.
type batchStepHealth struct {
	p          *InKernelPlanner
	marginNum  int
	violations int
	degraded   bool
	sinceProbe int
}

func newBatchStepHealth(p *InKernelPlanner) *batchStepHealth {
	h := &batchStepHealth{p: p, marginNum: 1250}
	if raw := os.Getenv(batchStepHealthEnv); raw != "" {
		if v, err := strconv.Atoi(raw); err == nil {
			switch {
			case v == 0:
				h.marginNum = 0 // explicit disable
			case v >= 100:
				h.marginNum = v
			}
		}
	}
	return h
}

// enabled reports whether the policy is armed at all: a non-zero margin
// against a live planner. A disabled policy keeps the historical all-batched
// step loop exactly - no calibration step, no probes, no degradation.
func (h *batchStepHealth) enabled() bool {
	return h != nil && h.marginNum > 0 && h.p != nil
}

// calibrated reports whether the planner already carries a per-token floor
// from an earlier episode or probe.
func (h *batchStepHealth) calibrated() bool {
	return h != nil && h.marginNum > 0 && h.p != nil && h.p.batchSerialPerLaneNS.Load() > 0
}

// floor returns the planner-level per-token decode-step floor, or 0 when unknown.
func (h *batchStepHealth) floor() time.Duration {
	if h == nil || h.p == nil {
		return 0
	}
	if ns := h.p.batchSerialPerLaneNS.Load(); ns > 0 {
		return time.Duration(ns)
	}
	return 0
}

// foldFloor folds one per-token sample into the planner floor. The
// calibration window opens on the first fold into an UNKNOWN floor and covers
// batchStepSeedSamples samples, folding as MAX (a warmup micro-forward or a
// backlog drain must not alone define the floor); a floor that was never
// unknown (operator/test preset) skips the window and ratchets MIN from the
// first sample. After the window closes the fold is the ratcheting MIN (the
// floor only moves down, so a slow regime cannot inflate the budget that
// guards the batched path). It reports the value the sample replaced, so
// callers can witness a seed versus a lowering.
type floorTransition uint8

const (
	floorTransitionNone floorTransition = iota
	floorTransitionSeed
	floorTransitionUpdate
)

func (h *batchStepHealth) foldFloor(per int64) (old int64, transition floorTransition) {
	for {
		cur := h.p.batchSerialPerLaneNS.Load()
		if cur == 0 {
			h.p.batchSeedCalibrating.Store(true)
			h.p.batchSeedSamples.Store(1)
			if h.p.batchSerialPerLaneNS.CompareAndSwap(cur, per) {
				if batchStepSeedSamples <= 1 {
					return cur, floorTransitionSeed
				}
				return cur, floorTransitionNone
			}
			continue
		}
		if h.p.batchSeedCalibrating.Load() && h.p.batchSeedSamples.Load() < batchStepSeedSamples {
			n := h.p.batchSeedSamples.Add(1)
			tr := floorTransitionNone
			if n == batchStepSeedSamples {
				tr = floorTransitionSeed
			}
			if per <= cur {
				return cur, tr
			}
			if h.p.batchSerialPerLaneNS.CompareAndSwap(cur, per) {
				return cur, tr
			}
			continue
		}
		if cur <= per {
			return cur, floorTransitionNone
		}
		if h.p.batchSerialPerLaneNS.CompareAndSwap(cur, per) {
			return cur, floorTransitionUpdate
		}
	}
}

// observeSerial folds one timed serial step of lanes lanes into the floor as a
// ratcheting MIN per-token sample (wall/lanes). During a degraded episode the
// serial driver keeps feeding the floor silently; only a non-degraded serial
// step is a probe and gets the floor_update witness line.
func (h *batchStepHealth) observeSerial(d time.Duration, lanes int) {
	if h == nil || h.marginNum == 0 || h.p == nil || d <= 0 || lanes <= 0 {
		return
	}
	per := (d / time.Duration(lanes)).Nanoseconds()
	if per <= 0 {
		return
	}
	old, transition := h.foldFloor(per)
	h.witnessFloor(per, old, transition, lanes, "serial")
}

// witnessFloor emits the typed policy lines: one floor_seed when the
// calibration window closes (the MAX of its samples becomes the armed floor),
// and floor_update when a post-calibration sample lowers the floor. Pure
// observation under FAK_BATCH_DIAG=1.
func (h *batchStepHealth) witnessFloor(per, old int64, transition floorTransition, lanes int, source string) {
	if h == nil || !batchHealthDiagEnabled || transition == floorTransitionNone {
		return
	}
	switch transition {
	case floorTransitionSeed:
		fmt.Fprintf(os.Stderr, "fak_batch_health floor_seed_ns=%d source=calibration-max samples=%d last_sample=%s lanes=%d\n",
			h.p.batchSerialPerLaneNS.Load(), batchStepSeedSamples, source, lanes)
	case floorTransitionUpdate:
		if !h.degraded {
			fmt.Fprintf(os.Stderr, "fak_batch_health floor_update_ns=%d old_ns=%d source=%s lanes=%d\n", per, old, source, lanes)
		}
	}
}

// useSerial reports whether this episode has degraded to serial steps.
func (h *batchStepHealth) useSerial() bool { return h != nil && h.degraded }

// calibrationWindowOpen reports whether the planner-level floor is still being
// calibrated: the window opened on the first fold into an unknown floor and
// stays open until batchStepSeedSamples samples have folded. While it is open
// the floor may still be a warmup-class seed, so batched violations against
// it are noise rather than degradation evidence.
func (h *batchStepHealth) calibrationWindowOpen() bool {
	return h != nil && h.p != nil && h.p.batchSeedCalibrating.Load() &&
		h.p.batchSeedSamples.Load() < batchStepSeedSamples
}

// observeBatched records one batched step of d for lanes lanes. It flips the
// episode to serial on the second consecutive per-token violation of the floor
// budget and asks for a serial probe step on the probe cadence (reported via
// probeDue). A non-violating step resets the violation streak and feeds the
// floor: a healthy batched step is evidence the path can run at that per-token
// cost, and the ratcheting MIN rejects the backlog-inflated samples that
// pollute serial probes in a mixed prefill+decode stream. While the
// calibration window is open, violations are suppressed: degrading against an
// uncalibrated (warmup-seeded) floor was the typed false-degradation defect on
// the q2kxl re-run, and the window's own samples keep folding until it closes.
func (h *batchStepHealth) observeBatched(d time.Duration, lanes int) {
	if h == nil || h.marginNum == 0 || h.degraded || lanes <= 0 {
		return
	}
	h.sinceProbe++
	floor := h.floor()
	per := d / time.Duration(lanes)
	if floor <= 0 {
		// No floor yet: a batched step cannot violate, and its per-token cost
		// joins the calibration window like any serial sample.
		if per.Nanoseconds() <= 0 {
			return
		}
		old, transition := h.foldFloor(per.Nanoseconds())
		h.witnessFloor(per.Nanoseconds(), old, transition, lanes, "batched")
		return
	}
	if per > floor*time.Duration(h.marginNum)/1000 {
		if h.calibrationWindowOpen() {
			if batchHealthDiagEnabled {
				fmt.Fprintf(os.Stderr, "fak_batch_health violation_suppressed step_ns=%d floor_ns=%d lanes=%d samples=%d\n",
					int64(d), int64(floor), lanes, h.p.batchSeedSamples.Load())
			}
			return
		}
		h.violations++
		if h.violations >= 2 {
			h.degraded = true
			if batchHealthDiagEnabled {
				fmt.Fprintf(os.Stderr, "fak_batch_health degraded floor_ns=%d step_ns=%d lanes=%d violations=2\n",
					int64(floor), int64(d), lanes)
			}
		}
		return
	}
	h.violations = 0
	if per.Nanoseconds() <= 0 {
		return
	}
	old, transition := h.foldFloor(per.Nanoseconds())
	h.witnessFloor(per.Nanoseconds(), old, transition, lanes, "batched")
}

// probeDue reports whether the next step should be a serial probe (floor
// refresh) instead of a batched step.
func (h *batchStepHealth) probeDue() bool {
	return h != nil && h.marginNum > 0 && !h.degraded && h.calibrated() &&
		h.sinceProbe >= batchStepProbeEvery
}
