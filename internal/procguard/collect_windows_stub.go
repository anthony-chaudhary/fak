//go:build !windows

package procguard

func collectWindowsCPUNative() ([]Proc, map[int]float64, bool, string) {
	return nil, nil, false, ""
}

func collectWindowsRelationsNative() ([]Proc, bool, string) {
	return nil, false, ""
}

func killTreeWindowsNative(int) (bool, string, bool) {
	return false, "", false
}
