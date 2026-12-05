//go:build amd64

package model

import "testing"

func pinQwen35SplitBandGEMMForTest(t *testing.T) {
	t.Helper()
	if qtier != tierAVX2 {
		return
	}
	prev := qgemmMode
	qgemmMode = qgemmModeLegacy
	t.Cleanup(func() { qgemmMode = prev })
}
