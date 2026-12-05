//go:build amd64

package model

func prefillQ4KKTol() float64 {
	if qtier == tierAVX2 {
		return 2e-5
	}
	return 1e-5
}

func prefillQ4KVTol() float64 { return 2e-4 }
