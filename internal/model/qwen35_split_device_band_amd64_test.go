//go:build amd64

package model

import "testing"

// pinQwen35SplitBandGEMMForTest removes the runner-tier dependence from the split-band parity
// tests. On an AVX2-only host (no AVX-512) the default tile prefill GEMM (lanes=8) and the
// per-block decode GEMV reduce in different orders, and over the 8-layer split fixture that
// drift reaches K≈4e-3 at layer 7 on the plain non-split batched prefill too, so it is not a
// split-route defect (ci-fast run 46686922315 drew such a runner). The legacy per-element GEMM
// is bit-identical to decode on AVX2, so the strict tolerance keeps testing the routing.
// AVX-512 already shares the decode reduction order and keeps the default kernel.
func pinQwen35SplitBandGEMMForTest(t *testing.T) {
	t.Helper()
	if qtier != tierAVX2 {
		return
	}
	prev := qgemmMode
	qgemmMode = qgemmModeLegacy
	t.Cleanup(func() { qgemmMode = prev })
}
