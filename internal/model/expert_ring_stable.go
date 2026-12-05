package model

// stableAdmit reports whether a cold admit of weightBytes joins the stable set.
func (r *pagedRing) stableAdmit(weightBytes int64) bool {
	return r.stableCap > 0 && weightBytes > 0 && r.stableBytes+weightBytes <= r.stableCap
}

// noteStableAdmit books an admitted stable-set weight.
func (r *pagedRing) noteStableAdmit(stable bool, weightBytes int64) {
	if stable {
		r.stableBytes += weightBytes
	}
}
