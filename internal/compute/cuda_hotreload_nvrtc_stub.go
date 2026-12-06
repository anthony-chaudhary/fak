//go:build !(cuda && cgo)

package compute

func compilePTXViaNVRTC(src []byte, arch string) ([]byte, error) {
	return nil, errNVRTCUnavailable
}
