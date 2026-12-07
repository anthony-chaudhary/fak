//go:build !(cuda && cgo)

package compute

func CUDADeviceCount() (int, error) {
	return 0, nil
}

func CUDAPeerAccess(src, dst int) (bool, error) {
	return false, nil
}
