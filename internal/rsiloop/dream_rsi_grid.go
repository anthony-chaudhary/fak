package rsiloop

// EpisodeManifest summarizes a completed prior episode for pre-episode planning.
type EpisodeManifest struct {
	WidthUsed int
	DepthUsed int
	BestScore float64
}

// GridCaps bounds width and depth for a planned episode.
type GridCaps struct {
	MaxWidth int
	MaxDepth int
}

// GridPlan is the pre-episode width/depth allocation with its rationale.
type GridPlan struct {
	Width  int
	Depth  int
	Reason string
}

// PlanGrid computes a bounded (Width, Depth) plan solely from prior episode
// manifests, falling back to a conservative bootstrap when history is thin.
func PlanGrid(manifests []EpisodeManifest, caps GridCaps) GridPlan {
	if caps.MaxWidth <= 0 {
		caps.MaxWidth = 4
	}
	if caps.MaxDepth <= 0 {
		caps.MaxDepth = 4
	}
	if len(manifests) < 2 {
		w := minInt(2, caps.MaxWidth)
		d := minInt(2, caps.MaxDepth)
		return GridPlan{Width: w, Depth: d, Reason: "conservative_bootstrap_thin_history"}
	}

	best := manifests[0]
	for _, m := range manifests[1:] {
		if m.BestScore > best.BestScore {
			best = m
		}
	}
	w := clampInt(best.WidthUsed, 1, caps.MaxWidth)
	d := clampInt(best.DepthUsed, 1, caps.MaxDepth)
	return GridPlan{Width: w, Depth: d, Reason: "prior_best_manifest"}
}

// StepBeta updates the cost-penalty knob beta in [0, 1] by a clamped 0.1..0.2
// step only when both live trend and offline sweep agree on direction.
func StepBeta(current, liveTrend, offlineDelta float64) float64 {
	if liveTrend == 0 || offlineDelta == 0 {
		return current
	}
	if (liveTrend > 0) != (offlineDelta > 0) {
		return current
	}
	step := 0.15
	if liveTrend < 0 {
		step = -0.15
	}
	next := current + step
	if next < 0 {
		return 0
	}
	if next > 1 {
		return 1
	}
	return next
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func clampInt(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
