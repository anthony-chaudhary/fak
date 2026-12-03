package ggufload

import (
	"fmt"
	"strings"
	"sync"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// inkling2LockstepStage counts cohort shape decisions (the planner may probe several
// per admitted cohort) whose prompts would run one position per lockstep step because
// f16 caches have no cohort prefill; inkling2ExpertUngroupedStage counts
// prefill expert calls whose dtype has no grouped kernel.
const (
	inkling2LockstepStage        = "inkling2_cohort_prefill_lockstep"
	inkling2ExpertUngroupedStage = "inkling2_prefill_expert_ungrouped"
)

// Reasons an off cohort prefill carries. kv_dtype is a silent fallback and is counted;
// knob_off is the operator's own choice and is logged only.
const (
	inkling2RouteKVDtype = "kv_dtype"
	inkling2RouteKnobOff = "knob_off"
)

func init() {
	compute.DeclareHostFallbackStage(inkling2LockstepStage)
	compute.DeclareHostFallbackStage(inkling2ExpertUngroupedStage)
}

// inkling2PrefillRoute records a cohort's prefill decision. reason is set only when the
// prefill is off without an error.
type inkling2PrefillRoute struct {
	on     bool
	reason string
}

// inkling2CohortPrefillRoute wraps inkling2CohortPrefillKV so an off decision says why.
// The reason is derived from the returned state and the knobs, never from the default,
// so it stays right whichever way the f16 default is set.
func inkling2CohortPrefillRoute(be any, kvHalf bool, lookup func(string) (string, bool)) (inkling2PrefillRoute, compute.Inkling2PrefillHalfKV, error) {
	on, half, err := inkling2CohortPrefillKV(be, kvHalf, lookup)
	if err != nil || on {
		return inkling2PrefillRoute{on: on}, half, err
	}
	if !inkling2CohortPrefill(lookup) || inkling2KVOptedOut(lookup) {
		logFastPathFallbackOnce(inkling2LockstepStage, inkling2RouteKnobOff,
			"operator turned cohort prefill off, so prompts run one position per lockstep step; "+
				"FAK_INKLING2_COHORT_PREFILL_KV=f16 with FAK_INKLING2_COHORT_PREFILL unset turns it on")
		return inkling2PrefillRoute{reason: inkling2RouteKnobOff}, nil, nil
	}
	compute.CountHostFallback(inkling2LockstepStage)
	logFastPathFallbackOnce(inkling2LockstepStage, inkling2RouteKVDtype,
		"f16 batch KV runs prompts one position per lockstep step (much slower); "+
			"FAK_INKLING2_COHORT_PREFILL_KV=f16 turns the f16 cohort prefill on")
	return inkling2PrefillRoute{reason: inkling2RouteKVDtype}, nil, nil
}

// inkling2KVOptedOut reports an explicit FAK_INKLING2_COHORT_PREFILL_KV=off, which is
// the operator's choice rather than a missing opt-in.
func inkling2KVOptedOut(lookup func(string) (string, bool)) bool {
	v, _ := lookup("FAK_INKLING2_COHORT_PREFILL_KV")
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "off", "0":
		return true
	}
	return false
}

// noteExpertUngrouped counts a prefill expert call the grouped kernel declined and logs
// once which dtype forced the sorted GEMV.
func noteExpertUngrouped(dt compute.Dtype) {
	compute.CountHostFallback(inkling2ExpertUngroupedStage)
	logFastPathFallbackOnce(inkling2ExpertUngroupedStage, "unlisted_dtype",
		fmt.Sprintf("expert dtype %v has no grouped kernel, so the sorted expert GEMV runs instead; "+
			"the grouped GEMM covers only the dtypes the device lists", dt))
}

// fastPathLogged is the set of stage and reason pairs already logged in this process.
var fastPathLogged sync.Map

// logFastPathFallbackOnce writes one grep-able line per stage and reason per process.
func logFastPathFallbackOnce(stage, reason, what string) {
	if _, dup := fastPathLogged.LoadOrStore(stage+" "+reason, true); dup {
		return
	}
	fmt.Fprintf(inkling2RAMLog, "fak: fast-path fallback stage=%s reason=%s: %s\n", stage, reason, what)
}
