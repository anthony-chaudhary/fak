//go:build !windows && !darwin

package procguard

func groupSignalEPERMExited(int) bool {
	return false
}
